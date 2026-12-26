"""web_fetch 工具：抓取网页并提取可读正文。"""

from __future__ import annotations

import codecs
import io
import json
import os
import re
import time
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import httpx

from ..config import Config
from ..htmltext import extract_text
from ..images import extract_image_links, format_image_links
from ..listextract import format_list_summary
from ..net import UnsafeURLError, assert_public_url, build_client, normalize_url
from ..pagelinks import extract_page_links, format_page_links
from .base import FunctionTool, ToolResult
from .firecrawl import RESCUE_REASONS, FirecrawlClient, firecrawl_mode

_MAX_REDIRECTS = 5
_META_CHARSET_RE = re.compile(rb"<meta[^>]*charset\s*=\s*[\"']?([\w-]+)", re.IGNORECASE)
# 可做一次短退避重试的状态码：多为 WAF 抖动 / 网关临时不可用；401/404/410 不重试。
_RETRYABLE_STATUS = {403, 429, 500, 502, 503, 504}
_RETRYABLE_EXC = (
    httpx.ConnectTimeout,
    httpx.ConnectError,
    httpx.PoolTimeout,
)
_RETRY_BACKOFF = 1.5
# 长文档关键词定位：每个命中窗口的目标字符数与窗口合并间距。
_WINDOW_CHARS = 1400
_WINDOW_MERGE_GAP = 400
# 同一主机连续发生通道级失败（连接异常、反爬/网关状态码、JS 空壳）达到该次数后，
# 快速熔断静态抓取，引导模型改走 browser_fetch 或其他来源；一次成功响应即重置。
# 404/400/410 等单个 URL 不存在或参数错误不计入，避免坏链接误杀整个域名。
_DEFAULT_HOST_BLOCK_LIMIT = 2
# 可通过浏览器登录态/渲染或换出口恢复的状态码（在可退避状态基础上加入 401）。
_CHANNEL_FAIL_STATUS = _RETRYABLE_STATUS | {401}
# 模型可请求到 50000 字符，但超大结果会在后续每轮全量重放、显著烧 token；
# 服务端再设一道硬顶（PDF/关键词窗口仍有各自的最小额度）。
_DEFAULT_HARD_CHARS = 12_000
# 单页提取正文超过该长度则不进入全文缓存（避免超大 PDF/页面长期占用内存）；
# 0 表示关闭“换 query 复用全文”缓存。缓存只在单题进程内有效。
_DEFAULT_CACHE_CHARS = 200_000
_CACHE_MAX_PAGES = 8


def fetch_hard_chars() -> int:
    raw = (os.environ.get("DSH_FETCH_HARD_CHARS") or "").strip()
    try:
        value = int(raw) if raw else _DEFAULT_HARD_CHARS
    except ValueError:
        value = _DEFAULT_HARD_CHARS
    return max(500, min(value, 50_000))


def fetch_cache_chars() -> int:
    raw = (os.environ.get("DSH_FETCH_CACHE_CHARS") or "").strip()
    if not raw:
        return _DEFAULT_CACHE_CHARS
    try:
        value = int(raw)
    except ValueError:
        return _DEFAULT_CACHE_CHARS
    return max(0, min(value, 2_000_000))


def host_block_limit() -> int:
    raw = (os.environ.get("DSH_HOST_BLOCK_LIMIT") or "").strip()
    try:
        value = int(raw) if raw else _DEFAULT_HOST_BLOCK_LIMIT
    except ValueError:
        value = _DEFAULT_HOST_BLOCK_LIMIT
    return max(1, min(value, 10))


class FetchError(RuntimeError):
    pass


@dataclass
class FetchedPage:
    status_code: int
    headers: httpx.Headers
    url: httpx.URL
    content: bytes
    download_truncated: bool


@dataclass
class CachedContent:
    """首次成功抓取并提取后的可重放正文；换 query/长度时无需重新请求或解析 PDF。"""

    final_url: str
    status_code: int
    content_type: str
    download_truncated: bool
    title: str
    text: str
    link_block: str
    image_block: str
    is_pdf: bool
    channel: str = ""
    list_block: str = ""


class WebFetchTool(FunctionTool):
    name = "web_fetch"
    description = (
        "抓取一个网页并提取其中的可读正文，返回标题、最终 URL 和纯文本内容。"
        "通常先用 web_search 找到链接，再用本工具阅读全文。支持文本、HTML、JSON 接口和 PDF；"
        "JSON 接口返回的字段（如成员计数）可直接读取。抓取很长的公告、报告或 PDF 且只关心"
        "某个科目/字段时，传入 query 关键词，工具会定位并返回包含该词的片段而非只返回开头。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "要抓取的 http/https URL"},
            "max_chars": {
                "type": "integer",
                "description": "返回正文的最大字符数，默认 12000，范围 500-50000",
                "minimum": 500,
                "maximum": 50000,
            },
            "query": {
                "type": "string",
                "description": (
                    "可选。要在长正文/PDF 中定位的关键词或字段名，"
                    "例如具体科目、编号、人名或日期；多个词用空格分隔。"
                ),
            },
        },
        "required": ["url"],
        "additionalProperties": False,
    }

    def __init__(
        self,
        config: Config,
        client: httpx.Client | None = None,
        proxy_url: str | None = None,
        proxy_client: httpx.Client | None = None,
        firecrawl: FirecrawlClient | None = None,
    ) -> None:
        self._config = config
        self._client = client or build_client(config.fetch_timeout)
        # 仅在直连发生网络层失败时才启用的备用通道（如本地代理），不做全局代理。
        self._proxy_client = proxy_client
        if self._proxy_client is None and proxy_url:
            self._proxy_client = build_client(config.fetch_timeout, proxy=proxy_url)
        self._host_fail_streak: dict[str, int] = {}
        self._host_last_error: dict[str, str] = {}
        # 已成功抓取的 (URL, query, limit)，避免模型用完全相同参数重复拉取、
        # 重复灌入大段正文；换 query 或更大 limit 不受影响。
        self._fetched_keys: set[tuple[str, str, int]] = set()
        # 按目标 URL 缓存首次提取的完整正文，供同 URL 换 query/长度时本地重新定位。
        self._content_cache: dict[str, CachedContent] = {}
        # Firecrawl 云端渲染兜底：按 URL 最多自动尝试一次，避免换 query 重复消耗额度。
        self._firecrawl = firecrawl
        self._firecrawl_attempted: set[str] = set()

    def close(self) -> None:
        self._client.close()
        if self._proxy_client is not None:
            self._proxy_client.close()

    def _host_key(self, url: str) -> str:
        return (urlsplit(url).hostname or "").lower()

    def _host_blocked(self, host: str) -> bool:
        return bool(host) and self._host_fail_streak.get(host, 0) >= host_block_limit()

    def _record_host(
        self, host: str, ok: bool, reason: str = "", *, channel: bool = True
    ) -> None:
        if not host:
            return
        if ok:
            self._host_fail_streak.pop(host, None)
            self._host_last_error.pop(host, None)
        elif channel:
            self._host_fail_streak[host] = self._host_fail_streak.get(host, 0) + 1
            if reason:
                self._host_last_error[host] = reason

    def run(
        self,
        url: str,
        max_chars: int | None = None,
        query: str | None = None,
        **_: object,
    ) -> ToolResult:
        try:
            target = normalize_url(url)
        except (ValueError, UnsafeURLError) as exc:
            return ToolResult(False, f"错误：{exc}", "URL 无效")

        if max_chars is None:
            limit = self._config.max_fetch_chars
        else:
            try:
                limit = int(max_chars)
            except (TypeError, ValueError):
                limit = self._config.max_fetch_chars
            limit = max(500, min(limit, 50000))
        limit = min(limit, fetch_hard_chars())

        query_key = (query or "").strip()
        fetch_key = (target, query_key, limit)
        if fetch_key in self._fetched_keys:
            return ToolResult(
                True,
                "该 URL 已用相同关键词和长度抓取过，结果已在本工具此前的返回中，"
                "不要原样重复抓取。若片段不足，请更换 query 关键词、调整 max_chars，"
                "或改用 browser_fetch/其他来源。",
                "重复抓取已跳过",
            )

        cached = self._content_cache.get(target)
        if cached is not None:
            # 不发网络请求、不参与主机熔断计数，直接用首次正文按新参数重新定位。
            return self._build_success(
                cached, query, limit, fetch_key, from_cache=True
            )

        host = self._host_key(target)
        if self._host_blocked(host):
            block_limit = host_block_limit()
            reason = self._host_last_error.get(host, "连续网络或反爬错误")
            blocked = ToolResult(
                False,
                f"错误：{host} 的静态抓取通道已连续 {block_limit} 次失败（最近：{reason}），"
                "本进程内不再用 web_fetch 请求该域名。不要换关键词或路径反复静态重试："
                "若页面需要登录、JS 渲染，或属于榜单、个人主页、按热度排序的内容，"
                "改用 browser_fetch（复用本机登录态）打开；浏览器仍被拦截就换其他来源，"
                "或明确说明该字段未获取，不要编造。",
                "站点静态通道熔断",
            )
            return self._or_firecrawl(
                target, query, limit, fetch_key, blocked, "blocked"
            )

        try:
            page = self._fetch_with_retry(target)
        except UnsafeURLError as exc:
            return ToolResult(False, f"错误：{exc}", "已拦截不安全地址")
        except FetchError as exc:
            self._record_host(host, False, f"抓取异常：{exc}")
            failed = ToolResult(False, f"错误：{exc}", "抓取失败")
            return self._or_firecrawl(
                target, query, limit, fetch_key, failed, "fetch_error"
            )
        except httpx.HTTPError as exc:
            self._record_host(host, False, type(exc).__name__)
            failed = ToolResult(
                False,
                f"错误：网络请求失败（{type(exc).__name__}: {exc}）。",
                "请求失败",
            )
            return self._or_firecrawl(
                target, query, limit, fetch_key, failed, "network"
            )

        if page.status_code >= 400:
            channel_failure = page.status_code in _CHANNEL_FAIL_STATUS
            self._record_host(
                host,
                False,
                f"HTTP {page.status_code}",
                channel=channel_failure,
            )
            failed = ToolResult(
                False,
                f"错误：目标网页返回 HTTP {page.status_code}。",
                f"HTTP {page.status_code}",
            )
            if channel_failure:
                return self._or_firecrawl(
                    target, query, limit, fetch_key, failed, "http_channel"
                )
            return failed

        content_type_header = page.headers.get("content-type", "")
        content_type = content_type_header.split(";")[0].strip().lower()
        if not _is_supported_type(content_type):
            return ToolResult(
                False,
                f"错误：不支持的内容类型 {content_type or '未知'}，本工具只读取文本/HTML/JSON。",
                "内容类型不支持",
            )

        is_json = content_type == "application/json" or content_type.endswith("+json")
        is_pdf = content_type == "application/pdf" or page.content[:5] == b"%PDF-"
        if is_pdf:
            text = _extract_pdf(page.content)
        else:
            text = _decode_body(page.content, content_type_header)
            if is_json:
                try:
                    text = json.dumps(json.loads(text), ensure_ascii=False, indent=2)
                except json.JSONDecodeError:
                    pass

        title = ""
        image_block = ""
        link_block = ""
        list_block = ""
        if not is_json and not is_pdf and _is_html(content_type, text):
            html = text
            title, text = extract_text(html)
            final_url = str(page.url)
            link_block = format_page_links(extract_page_links(html, final_url))
            list_block = format_list_summary(html, final_url)
            image_block = format_image_links(
                extract_image_links(html, final_url)
            )

        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if not text:
            self._record_host(host, False, "正文为空（可能是 JS 壳或验证页）")
            empty = ToolResult(
                False, "错误：网页没有可提取的文本内容。", "正文为空"
            )
            return self._or_firecrawl(
                target, query, limit, fetch_key, empty, "empty"
            )

        cached = CachedContent(
            final_url=str(page.url),
            status_code=page.status_code,
            content_type=content_type,
            download_truncated=page.download_truncated,
            title=title,
            text=text,
            link_block=link_block,
            image_block=image_block,
            list_block=list_block,
            is_pdf=is_pdf,
        )
        self._store_content(target, cached)
        self._record_host(host, True)
        return self._build_success(
            cached, query, limit, fetch_key, from_cache=False
        )

    def _store_content(self, url: str, cached: CachedContent) -> None:
        """按容量缓存成功提取的全文；超长页不缓存，超页数淘汰最早条目。"""
        max_chars = fetch_cache_chars()
        if max_chars <= 0 or len(cached.text) > max_chars:
            return
        if url in self._content_cache:
            self._content_cache.pop(url)
        self._content_cache[url] = cached
        while len(self._content_cache) > _CACHE_MAX_PAGES:
            oldest = next(iter(self._content_cache))
            self._content_cache.pop(oldest, None)

    def _firecrawl_fallback(
        self,
        target: str,
        query: str | None,
        limit: int,
        fetch_key: tuple[str, str, int],
        kind: str,
    ) -> ToolResult | None:
        """静态通道被反爬/JS/网络挡住时，用 Firecrawl 云端渲染兜底。

        rescue 模式只在反爬/网关、主机熔断、JS 空壳等云端更可能解决的场景
        触发；同一 URL 在单题进程内最多自动尝试一次；成功正文进入全文缓存，
        之后换 query/长度不再重复请求 Firecrawl。
        """
        fc = self._firecrawl
        if fc is None or target in self._firecrawl_attempted:
            return None
        if firecrawl_mode() == "rescue" and kind not in RESCUE_REASONS:
            return None
        self._firecrawl_attempted.add(target)
        try:
            page = fc.scrape(target)
        except Exception:
            return None

        text = re.sub(r"\n{3,}", "\n\n", getattr(page, "markdown", "") or "").strip()
        if not text:
            return None

        cached = CachedContent(
            final_url=getattr(page, "final_url", target) or target,
            status_code=200,
            content_type="text/markdown; charset=utf-8",
            download_truncated=False,
            title=getattr(page, "title", "") or "",
            text=text,
            link_block="",
            image_block="",
            is_pdf=False,
            channel="Firecrawl 云端渲染（本地静态抓取被拦截后的兜底结果）",
        )
        self._store_content(target, cached)
        return self._build_success(
            cached, query, limit, fetch_key, from_cache=False
        )

    def _or_firecrawl(
        self,
        target: str,
        query: str | None,
        limit: int,
        fetch_key: tuple[str, str, int],
        original: ToolResult,
        kind: str,
    ) -> ToolResult:
        fallback = self._firecrawl_fallback(
            target, query, limit, fetch_key, kind
        )
        return fallback if fallback is not None else original

    def _build_success(
        self,
        page: CachedContent,
        query: str | None,
        limit: int,
        fetch_key: tuple[str, str, int],
        *,
        from_cache: bool,
    ) -> ToolResult:
        """从（首次抓取或缓存的）全文按本次 query/长度渲染返回。"""
        if page.is_pdf:
            # 财报/公告的损益表位于中后部，默认上限容易把关键数字截断。
            limit = max(limit, 6000)

        text = page.text
        total = len(text)
        truncated = total > limit
        located = False
        query_text = (query or "").strip()
        if truncated:
            windows = locate_windows(text, query_text, limit) if query_text else None
            if windows:
                located = True
                text = windows + (
                    f"\n\n[长文共 {total} 字符，已按关键词「{query_text[:40]}」"
                    f"定位到上述片段；如需其他位置可调整 query 或 max_chars 重新抓取]"
                )
            else:
                text = (
                    text[:limit].rstrip()
                    + f"\n\n[内容已截断：共 {total} 字符，仅显示前 {limit} 字符]"
                )

        header = (
            f"标题：{page.title or '（无）'}\n"
            f"URL：{page.final_url}\n"
            f"HTTP：{page.status_code}\n"
            f"内容类型：{page.content_type or '未知'}\n"
        )
        if page.download_truncated:
            header += (
                f"下载：已截断，仅读取前 {self._config.max_download_bytes} 字节\n"
            )
        if from_cache:
            header += "缓存：复用首次抓取正文，未重复发起网络请求，按本次参数重新定位\n"
        if page.channel:
            header += f"渲染通道：{page.channel}\n"
        header += "\n"

        final_host = urlsplit(page.final_url).hostname or ""
        summary = f"HTTP {page.status_code} · {total} 字符 · {final_host}"
        if located:
            summary += "（关键词定位）"
        elif truncated:
            summary += "（已截断）"
        if from_cache:
            summary += "（正文缓存）"
        self._fetched_keys.add(fetch_key)
        return ToolResult(
            True,
            header + text + page.link_block + page.list_block + page.image_block,
            summary,
        )

    def _fetch_with_retry(self, url: str) -> FetchedPage:
        """直连优先；网络层失败时换代理通道，WAF 状态码则同通道退避重试一次。"""
        try:
            page = self._get_with_redirects(url, self._client)
        except _RETRYABLE_EXC:
            if self._proxy_client is not None:
                # 直连连接级失败（常见于被墙、握手超时）：换本地代理出口试一次。
                return self._get_with_redirects(url, self._proxy_client)
            time.sleep(_RETRY_BACKOFF)
            return self._get_with_redirects(url, self._client)
        except httpx.ReadTimeout:
            # 能建连但读取被限速/掐断：有代理时换出口试一次；无代理不重复耗时长等待。
            if self._proxy_client is not None:
                return self._get_with_redirects(url, self._proxy_client)
            raise

        if page.status_code in _RETRYABLE_STATUS:
            time.sleep(_RETRY_BACKOFF)
            try:
                return self._get_with_redirects(url, self._client)
            except _RETRYABLE_EXC:
                return page
        return page

    def _get_with_redirects(self, url: str, client: httpx.Client) -> FetchedPage:
        current = url
        for _ in range(_MAX_REDIRECTS + 1):
            if not self._config.allow_private_network:
                assert_public_url(current)
            with client.stream("GET", current) as response:
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("location")
                    if not location:
                        raise FetchError(
                            f"HTTP {response.status_code} 重定向缺少 Location 头"
                        )
                    current = urljoin(str(response.url), location)
                    continue
                content, truncated = _read_limited(
                    response, self._config.max_download_bytes
                )
                return FetchedPage(
                    status_code=response.status_code,
                    headers=response.headers,
                    url=response.url,
                    content=content,
                    download_truncated=truncated,
                )
        raise FetchError(f"重定向次数超过 {_MAX_REDIRECTS} 次，已停止")


def _read_limited(response: httpx.Response, limit: int) -> tuple[bytes, bool]:
    chunks: list[bytes] = []
    total = 0
    for chunk in response.iter_bytes():
        if total + len(chunk) > limit:
            chunks.append(chunk[: limit - total])
            return b"".join(chunks), True
        chunks.append(chunk)
        total += len(chunk)
    return b"".join(chunks), False


def _is_supported_type(content_type: str) -> bool:
    if not content_type:
        return True
    return (
        content_type.startswith("text/")
        or content_type
        in {"application/xhtml+xml", "application/xml", "application/json", "application/pdf"}
        or content_type.endswith(("+json", "+xml"))
    )


def _extract_pdf(content: bytes) -> str:
    """提取 PDF 纯文本；解析失败返回空串。"""
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception:
        return ""


def _is_html(content_type: str, text: str) -> bool:
    if content_type in {"text/html", "application/xhtml+xml"}:
        return True
    head = text[:500].lower()
    return "<!doctype html" in head or "<html" in head


def _query_terms(query: str) -> list[str]:
    """把定位 query 拆成英文/数字词与中文片段，长中文句补 4 字滑窗。"""
    terms: list[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        term = term.strip()
        key = term.lower()
        if len(term) >= 2 and key not in seen:
            seen.add(key)
            terms.append(term)

    for match in re.findall(r"[A-Za-z0-9][A-Za-z0-9\.\-,%]{1,}", query):
        add(match)
    for segment in re.findall(r"[\u4e00-\u9fff]{2,}", query):
        add(segment)
        if len(segment) > 8:
            for i in range(0, len(segment) - 3, 2):
                add(segment[i : i + 4])
    # 更具体的长词权重更高，排序后优先参与命中。
    terms.sort(key=len, reverse=True)
    return terms


def locate_windows(text: str, query: str, limit: int) -> str | None:
    """在长文本中按关键词命中位置截取若干上下文窗口；无任何命中时返回 None。"""
    if not text or not query or limit <= 200:
        return None

    intervals: list[list[int]] = []
    half = _WINDOW_CHARS // 2
    locate_terms = _query_terms(query)
    for term in locate_terms:
        weight = min(len(term), 12)
        for match in re.finditer(re.escape(term), text, flags=re.IGNORECASE):
            center = (match.start() + match.end()) // 2
            intervals.append(
                [max(0, center - half), min(len(text), center + half), weight]
            )

    if not intervals:
        return None

    intervals.sort(key=lambda item: item[0])
    merged: list[list[int]] = []
    for start, end, weight in intervals:
        if merged and start <= merged[-1][1] + _WINDOW_MERGE_GAP:
            merged[-1][1] = max(merged[-1][1], end)
            merged[-1][2] += weight
        else:
            merged.append([start, end, weight])

    # 命中权重高的片段优先分配字符预算，最终按原文顺序拼接。
    merged.sort(key=lambda item: item[2], reverse=True)
    chosen: list[tuple[int, int]] = []
    budget = limit
    for start, end, _weight in merged:
        if budget <= 200:
            break
        length = min(end - start, budget)
        chosen.append((start, start + length))
        budget -= length

    chosen.sort()
    parts = [text[start:end].strip() for start, end in chosen]
    joined = "\n……[省略]……\n".join(part for part in parts if part)
    return joined[:limit].strip() or None


def _decode_body(body: bytes, content_type_header: str) -> str:
    declared = _declared_charset(content_type_header, body)
    if declared:
        try:
            return body.decode(declared, errors="replace")
        except LookupError:
            pass
    for encoding in ("utf-8", "gb18030"):
        try:
            return body.decode(encoding)
        except UnicodeDecodeError:
            continue
    return body.decode("utf-8", errors="replace")


def _declared_charset(content_type_header: str, body: bytes) -> str | None:
    match = re.search(r"charset\s*=\s*[\"']?([\w.:-]+)", content_type_header, re.IGNORECASE)
    if match:
        return match.group(1)
    match = _META_CHARSET_RE.search(body[:4096])
    if match:
        return match.group(1).decode("ascii", "ignore")
    if body.startswith(codecs.BOM_UTF8):
        return "utf-8-sig"
    if body.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    return None
