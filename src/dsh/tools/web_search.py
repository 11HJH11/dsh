"""web_search 工具：并发查询多个搜索源，合并去重后返回。"""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import (
    ThreadPoolExecutor,
    as_completed,
)
from concurrent.futures import (
    TimeoutError as FuturesTimeoutError,
)
from typing import Any
from urllib.parse import urlsplit

from ..config import Config
from ..search import build_providers
from .base import FunctionTool, ToolResult

_WORD_RE = re.compile(r"[a-z0-9]+")
_CJK_RE = re.compile(r"[一-鿿]")
# 单条摘要最长保留字符，避免一条长摘要挤占 top N 的位置。
_SNIPPET_LIMIT = 180


def _tokenize(text: str) -> list[str]:
    """轻量分词：英文/数字按词，中文按相邻二字（bigram），避免单字过泛。"""
    text = (text or "").lower()
    tokens = _WORD_RE.findall(text)
    zh = _CJK_RE.findall(text)
    tokens += [zh[i] + zh[i + 1] for i in range(len(zh) - 1)]
    return tokens


def _relevance(query: str, title: str, snippet: str) -> float:
    """查询与标题/摘要的吻合度；标题命中权重高于摘要。纯通用词面匹配，不含任何题面词表。"""
    q = set(_tokenize(query))
    if not q:
        return 0.0
    title_terms = set(_tokenize(title))
    snippet_terms = set(_tokenize(snippet))
    hit = 2 * len(q & title_terms) + len(q & snippet_terms)
    return hit / (3 * len(q))


# 图片聚合页 / 浏览器翻译提示等没有正文信息的摘要模板。
_BOILERPLATE_RE = re.compile(
    r"查看全部\s*\d+\s*张图片|查看更多图片|查看图片|点击查看大图|下载图片|"
    r"查看此网页的中文翻译[^。]*|翻译此页|百度图片|360\s*图片|"
    r"view all\s*\d+\s*images?|see all images?",
    re.IGNORECASE,
)
_WORD_CHAR_RE = re.compile(r"[一-鿿a-zA-Z]")


def _is_boilerplate_snippet(snippet: str) -> bool:
    """识别「查看全部 N 张图片」「翻译此页」这类无正文摘要；含实质描述的保留。"""
    text = snippet or ""
    if not text.strip() or not _BOILERPLATE_RE.search(text):
        return False
    cleaned = _BOILERPLATE_RE.sub(" ", text)
    # 不计孤立数字：图片计数页常散落一串无上下文的数字。
    return len(_WORD_CHAR_RE.findall(cleaned)) < 8


def domain_limit() -> int:
    """同一域名在合并结果中的最大条数；0 表示不做域名配额。"""
    raw = (os.environ.get("DSH_SEARCH_PER_DOMAIN") or "").strip()
    if not raw:
        return 2
    try:
        value = int(raw)
    except ValueError:
        return 2
    return max(0, min(value, 10))


def _domain(url: str) -> str:
    host = (urlsplit(url).hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return host


def _diversify_domain(items: list[dict[str, Any]], per_domain: int) -> list[dict[str, Any]]:
    """按既有相关性/交错顺序保留每个域名前 N 条，避免单一站点占满结果。"""
    if per_domain <= 0:
        return list(items)
    counts: dict[str, int] = {}
    kept: list[dict[str, Any]] = []
    for item in items:
        domain = _domain(str(item.get("url", "")))
        if domain and counts.get(domain, 0) >= per_domain:
            continue
        if domain:
            counts[domain] = counts.get(domain, 0) + 1
        kept.append(item)
    return kept


def _is_weak_match(query: str, items: list[dict[str, Any]]) -> bool:
    """查询关键词在结果标题/摘要中的覆盖率过低时，疑似被搜索引擎削词或命中泛词页。

    只看是否“有任意一个词面命中”挡不住只命中个别泛词的情况（例如查
    "Armitage Field China Lake 1975 ..." 却只返回同名软件 armitage），
    所以按查询词覆盖比例判断：覆盖率低于阈值就提示模型不要把结果当证据。
    """
    q = set(_tokenize(query))
    if not query or not items or not q:
        return False
    hay = " ".join(
        f"{it.get('title', '')} {it.get('snippet', '')}" for it in items
    )
    hay_terms = set(_tokenize(hay))
    coverage = len(q & hay_terms) / len(q)
    return coverage < 0.3


_WEAK_MATCH_WARNING = (
    "本批结果的标题和摘要几乎没有覆盖查询中的关键词，可能是搜索引擎改写、削词或"
    "命中了同名泛化页面，并不代表答案不存在。可把专有名词加引号整词搜索、用 "
    "site:域名 限定范围、缩短为核心实体词，或更换关键词/搜索源后再试；"
    "不要直接据此回答“无法核实”。"
)


class WebSearchTool(FunctionTool):
    name = "web_search"
    description = (
        "在互联网上搜索信息，返回若干条标题、链接和摘要。"
        "适合查询实时新闻、事实、人物、产品等不确定的信息；"
        "拿到结果后可以用 web_fetch 打开链接阅读全文。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索关键词，尽量具体，例如「2026 年诺贝尔物理学奖」",
            },
            "max_results": {
                "type": "integer",
                "description": "返回结果数量，1-10，默认 5",
                "minimum": 1,
                "maximum": 10,
            },
        },
        "required": ["query"],
        "additionalProperties": False,
    }

    def __init__(self, config: Config) -> None:
        self._providers = build_providers(
            config.search_backend, config.searxng_url, config.search_timeout
        )
        self._search_timeout = config.search_timeout

    def run(self, query: str, max_results: int = 5, **_: Any) -> ToolResult:
        query = str(query).strip()
        if not query:
            return ToolResult(False, "错误：query 不能为空。", "参数无效")
        try:
            limit = int(max_results)
        except (TypeError, ValueError):
            limit = 5
        limit = max(1, min(limit, 10))

        if not self._providers:
            return ToolResult(False, "错误：没有可用的搜索源。", "搜索失败")

        errors: list[str] = []
        per_source: list[str] = []
        groups: dict[str, list[dict[str, Any]]] = {}
        seen: set[str] = set()
        overall_timeout = self._search_timeout + 5

        executor = ThreadPoolExecutor(max_workers=len(self._providers))
        futures = {
            executor.submit(provider.search, query, limit): provider
            for provider in self._providers
        }
        try:
            for future in as_completed(futures, timeout=overall_timeout):
                provider = futures[future]
                try:
                    results = future.result()
                except Exception as exc:  # 单源失败不影响其他源
                    errors.append(f"- {provider.name}：{exc}")
                    continue
                if not results:
                    errors.append(f"- {provider.name}：没有找到结果")
                    continue
                per_source.append(f"{provider.name} {len(results)} 条")
                group = groups.setdefault(provider.name, [])
                for item in results:
                    if _is_boilerplate_snippet(item.snippet):
                        continue
                    if not item.url.startswith(("http://", "https://")):
                        continue
                    key = item.url.rstrip("/")
                    if key in seen:
                        continue
                    seen.add(key)
                    group.append(
                        {
                            "source": provider.name,
                            "title": item.title,
                            "url": item.url,
                            "snippet": item.snippet,
                        }
                    )
        except FuturesTimeoutError:
            for future, provider in futures.items():
                if not future.done():
                    errors.append(f"- {provider.name}：等待超时")
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        if not groups:
            detail = "\n".join(errors) if errors else "- 没有可用的搜索源"
            return ToolResult(
                False,
                "搜索失败，所有搜索源均不可用：\n"
                f"{detail}\n"
                "可以稍后重试，或直接把已知 URL 交给我用 web_fetch 抓取。",
                "搜索失败",
            )

        # 每个来源内部先按查询吻合度排序，再做 round-robin 交错：
        # 既保留跨源多样性，又让各源最相关的结果先出。
        for g in groups.values():
            g.sort(
                key=lambda it: _relevance(query, it["title"], it["snippet"]),
                reverse=True,
            )

        # 各源 round-robin 交错，避免单一低相关源（如 Bing 字典/官网）占满 top N，
        # 把中文时事源（头条等）的相关结果挤到截断线之外。
        order = [p.name for p in self._providers]
        ordered = [(name, groups[name]) for name in order if name in groups]
        ordered += [(name, g) for name, g in groups.items() if name not in order]
        merged: list[dict[str, Any]] = []
        slot = 0
        while True:
            progressed = False
            for _name, g in ordered:
                if slot < len(g):
                    merged.append(g[slot])
                    progressed = True
            if not progressed:
                break
            slot += 1

        # 域名配额先于截断，避免同一站点占满 top N。
        merged = _diversify_domain(merged, domain_limit())

        # 先按查询词面相关度排序，再截断 top N（不能让 round-robin 的先后决定名额：
        # 高质量源的结果可能排在低质量源噪声之后被截掉）。同分时 Firecrawl 优先。
        merged.sort(
            key=lambda it: (
                -_relevance(query, it["title"], it["snippet"]),
                0 if it.get("source") == "Firecrawl" else 1,
            )
        )
        merged = merged[:limit]

        # 摘要统一截断，防止单条过长挤占结果位。
        for it in merged:
            if len(it["snippet"]) > _SNIPPET_LIMIT:
                it["snippet"] = it["snippet"][:_SNIPPET_LIMIT] + "…"

        weak_match = _is_weak_match(query, merged)
        payload: dict[str, Any] = {
            "query": query,
            "sources": per_source,
            "results": merged,
        }
        if weak_match:
            payload["warning"] = _WEAK_MATCH_WARNING
        summary = f"共 {len(merged)} 条结果（{', '.join(per_source)}）"
        if weak_match:
            summary += "；相关性弱，疑似被削词"
        return ToolResult(
            True, json.dumps(payload, ensure_ascii=False, indent=2), summary
        )
