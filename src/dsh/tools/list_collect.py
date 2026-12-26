"""跨分页列表采集工具：在一次工具调用内连续翻页并按日期窗计数。

针对“统计某栏目一段时间内通知/文章条数”这类深分页题：Agent 用 web_fetch
逐页抓取会耗尽个位数抓取预算，且容易按错误文件名猜页码。本工具沿页面真实
“下一页”链接连续抓取，复用 listextract 的日期/标题解析，在越过时间窗下界、
到达末页或触及页数/时间/失败预算时停止，并明确区分“已覆盖完整时间窗”和
“仅翻了一部分（incomplete）”，避免把部分计数当成最终答案。

通用设计：不绑定任何学校、栏目、题号、URL 规律或标准答案；不做登录/JS 点击，
第一页就拿不到成组条目时提示改走 browser_fetch。
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from types import SimpleNamespace
from urllib.parse import urldefrag

import httpx

from ..listextract import extract_list_items, find_next_page
from ..net import (
    UnsafeURLError,
    assert_public_url,
    build_client,
    normalize_url,
)
from .base import FunctionTool, ToolResult
from .web_fetch import _decode_body

# 倒序列表中，至少识别到这么多条目才允许用“整页最新日期都早于下界”停止，
# 避免稀疏页/少量解析漏失导致提前结束。
_MIN_PAGE_ITEMS_FOR_DATE_STOP = 3
_DEFAULT_MAX_PAGES = 50
_DEFAULT_HARD_PAGES = 120
_ABS_HARD_PAGES = 200
_DEFAULT_BUDGET_SECONDS = 50.0
_MAX_BUDGET_SECONDS = 120.0
_DEFAULT_LIST_ITEMS = 60
_DATE_RE = re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$")
_KEYWORD_SPLIT_RE = re.compile(r"[,，、;；\s]+")

# 停止原因 -> 是否属于“时间窗/栏目已自然覆盖完整”。
_COMPLETE_REASONS = {"before_window", "end"}
_REASON_TEXT = {
    "before_window": "已翻到整体早于起始日期的列表页",
    "end": "已到达最后一页（无下一页链接）",
    "max_pages": "达到单次最大翻页数",
    "time_budget": "达到采集时间预算",
    "fetch_error": "后续页面连续抓取失败",
    "cycle": "分页链接出现循环",
    "empty": "列表页未解析到条目（可能是 JS 动态加载或需要登录）",
    "start_error": "起始页抓取失败",
}


class ListCollectError(RuntimeError):
    """单页抓取失败（HTTP/网络/解码）。"""


@dataclass(frozen=True)
class CollectedItem:
    date: str
    title: str
    url: str
    page: int


@dataclass
class PageRecord:
    page: int
    url: str
    count: int
    min_date: str | None
    max_date: str | None


def _env_int(name: str, default: int, low: int, high: int) -> int:
    raw = (os.environ.get(name) or "").strip()
    try:
        value = int(raw) if raw else default
    except ValueError:
        value = default
    return max(low, min(value, high))


def _env_float(name: str, default: float, low: float, high: float) -> float:
    raw = (os.environ.get(name) or "").strip()
    try:
        value = float(raw) if raw else default
    except ValueError:
        value = default
    return max(low, min(value, high))


def parse_window_date(raw: str | None) -> str | None:
    """把 YYYY-MM-DD / YYYY/M/D 统一为 ISO；空值返回 None，非法抛 ValueError。"""
    if raw is None or not str(raw).strip():
        return None
    text = str(raw).strip()
    match = _DATE_RE.match(text)
    if not match:
        raise ValueError(f"日期格式应为 YYYY-MM-DD：{text}")
    year, month, day = (int(g) for g in match.groups())
    return date(year, month, day).isoformat()


def parse_keywords(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip().lower() for part in _KEYWORD_SPLIT_RE.split(str(raw)) if part.strip()]


def _same_item_key(date_text: str, title: str, url: str) -> tuple[str, str]:
    if url:
        return ("url", url)
    return ("dt", f"{date_text}|{title}")


FetchResult = tuple[str, str, int]  # final_url, html, status_code
Fetcher = Callable[[str], FetchResult]


def _open_client(timeout: float, proxy: str | None = None) -> httpx.Client:
    client = build_client(timeout, proxy=proxy)
    try:
        client.follow_redirects = True
    except Exception:  # noqa: BLE001 - 旧版 httpx 行为差异时保持默认
        pass
    return client


def build_http_fetcher(config: object, proxy_url: str | None):
    """静态抓取器：直连优先，仅传输层失败时换备用代理（与 web_fetch 一致）。

    返回 (clients, fetch)；HTTP 4xx/5xx 属于已到达服务器的响应，不触发换代理。
    代理一旦成功，后续页粘性走代理，避免每页都先等直连超时。
    """
    timeout = min(float(getattr(config, "fetch_timeout", 12.0) or 12.0), 12.0)
    direct = _open_client(timeout)
    proxied = _open_client(timeout, proxy_url) if proxy_url else None
    clients = [direct] + ([proxied] if proxied is not None else [])
    use_proxy = False

    def read_once(client: httpx.Client, url: str) -> FetchResult:
        response = client.get(url)
        if response.status_code >= 400:
            raise ListCollectError(f"HTTP {response.status_code}")
        content_type = response.headers.get("content-type", "")
        html = _decode_body(response.content, content_type)
        return str(response.url), html, response.status_code

    def fetch(url: str) -> FetchResult:
        nonlocal use_proxy
        primary = proxied if (use_proxy and proxied is not None) else direct
        fallback = direct if primary is proxied else proxied
        try:
            return read_once(primary, url)
        except ListCollectError:
            raise
        except httpx.TransportError as exc:
            if fallback is None:
                raise ListCollectError(f"{type(exc).__name__}: {exc}") from exc
            try:
                result = read_once(fallback, url)
            except ListCollectError:
                raise
            except httpx.TransportError as exc2:
                raise ListCollectError(
                    f"直连与备用通道均失败：{type(exc2).__name__}: {exc2}"
                ) from exc2
            use_proxy = fallback is proxied
            return result

    return clients, fetch


class CollectListTool(FunctionTool):
    name = "collect_list"
    description = (
        "自动沿“下一页”连续翻页采集通知/文章/记录列表，并按日期区间统计条数，"
        "一次调用内部完成多页抓取与去重。适用于“统计某栏目在指定年月内发布了多少条”"
        "“列出某时间窗内全部条目”等需要翻很多页的计数题；返回确定性的窗口计数、"
        "标题清单、覆盖日期范围以及是否翻完整。普通单页阅读、文章详情、JSON 接口、"
        "需要登录或 JS 点击排序的页面仍用 web_fetch/browser_fetch。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "列表栏目第一页（或续翻时工具给出的下一页 URL）。",
            },
            "date_from": {
                "type": "string",
                "description": (
                    "可选，起始日期（含），YYYY-MM-DD；"
                    "列表按时间倒序时用于提前停止翻页。"
                ),
            },
            "date_to": {
                "type": "string",
                "description": "可选，结束日期（含），YYYY-MM-DD。",
            },
            "title_include": {
                "type": "string",
                "description": (
                    "可选，标题保留关键词，多个用逗号/顿号分隔，命中任一才计入"
                    "命中条目；不传则不按标题保留词过滤。"
                ),
            },
            "title_exclude": {
                "type": "string",
                "description": (
                    "可选，标题排除关键词，多个用逗号/顿号分隔，命中任一即从"
                    "命中条目中剔除（如题目明确要求排除转发/其他类型时由你传入）；"
                    "不内置任何站点过滤规则。"
                ),
            },
            "max_pages": {
                "type": "integer",
                "description": (
                    "可选，单批页数保护，默认 50。给定 date_from 时，工具会在时间预算与"
                    "硬页数上限内自动连续翻到日期下界，通常不需要主动传小值；仅在没有明确"
                    "日期窗、或需要分段采集时才用它限制本次页数。"
                ),
                "minimum": 1,
                "maximum": 200,
            },
        },
        "required": ["url"],
        "additionalProperties": False,
    }

    def __init__(
        self,
        config: object | None = None,
        proxy_url: str | None = None,
        fetcher: Fetcher | None = None,
        max_pages: int | None = None,
        hard_pages: int | None = None,
        budget_seconds: float | None = None,
        list_items_limit: int | None = None,
    ) -> None:
        self._config = config or SimpleNamespace(
            allow_private_network=False, fetch_timeout=12.0
        )
        self._clients: list[httpx.Client] = []
        if fetcher is not None:
            self._fetcher = fetcher
        else:
            self._clients, self._fetcher = build_http_fetcher(
                self._config, proxy_url
            )
        self._max_pages = max_pages or _env_int(
            "DSH_LIST_CRAWL_MAX_PAGES",
            _DEFAULT_MAX_PAGES,
            1,
            _ABS_HARD_PAGES,
        )
        env_hard_pages = _env_int(
            "DSH_LIST_CRAWL_HARD_PAGES",
            _DEFAULT_HARD_PAGES,
            1,
            _ABS_HARD_PAGES,
        )
        self._hard_pages = max(
            self._max_pages,
            hard_pages if hard_pages is not None else env_hard_pages,
        )
        self._budget = (
            budget_seconds
            if budget_seconds is not None
            else _env_float(
                "DSH_LIST_CRAWL_BUDGET_SECONDS",
                _DEFAULT_BUDGET_SECONDS,
                5.0,
                _MAX_BUDGET_SECONDS,
            )
        )
        self._list_items_limit = list_items_limit or _env_int(
            "DSH_LIST_CRAWL_LIST_ITEMS", _DEFAULT_LIST_ITEMS, 10, 200
        )

    def close(self) -> None:
        for client in self._clients:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                pass

    def _public_or_error(self, url: str) -> str | None:
        try:
            target = normalize_url(url)
        except (ValueError, UnsafeURLError) as exc:
            return f"错误：{exc}"
        if not getattr(self._config, "allow_private_network", False):
            try:
                assert_public_url(target)
            except UnsafeURLError as exc:
                return f"错误：{exc}"
        return None

    def run(
        self,
        url: str,
        date_from: str | None = None,
        date_to: str | None = None,
        title_include: str | None = None,
        title_exclude: str | None = None,
        max_pages: int | None = None,
        **_: object,
    ) -> ToolResult:
        security_error = self._public_or_error(url)
        if security_error:
            return ToolResult(False, security_error, "URL 无效")

        try:
            start_date = parse_window_date(date_from)
            end_date = parse_window_date(date_to)
        except ValueError as exc:
            return ToolResult(False, f"错误：{exc}", "日期参数无效")
        if start_date and end_date and start_date > end_date:
            return ToolResult(False, "错误：date_from 不能晚于 date_to。", "日期区间无效")

        keywords = parse_keywords(title_include)
        exclude_keywords = parse_keywords(title_exclude)
        try:
            requested_pages = (
                int(max_pages) if max_pages is not None else self._max_pages
            )
        except (TypeError, ValueError):
            requested_pages = self._max_pages
        soft_limit = max(1, min(requested_pages, self._hard_pages))
        hard_limit = self._hard_pages

        deadline = time.monotonic() + self._budget
        current = url
        visited: set[str] = set()
        items: list[CollectedItem] = []
        seen_keys: set[tuple[str, str]] = set()
        records: list[PageRecord] = []
        requests_made = 0
        reason = "max_pages"
        next_url: str | None = None
        effective_limit = soft_limit
        page_index = 0

        while page_index < effective_limit:
            page_index += 1
            if time.monotonic() >= deadline:
                reason = "time_budget"
                break

            current_key, _frag = urldefrag(current)
            if current_key in visited:
                reason = "cycle"
                break
            visited.add(current_key)

            try:
                final_url, html, _status = self._fetcher(current)
                requests_made += 1
            except Exception as exc:  # noqa: BLE001 - 工具层不中断 Agent
                if page_index == 1:
                    return ToolResult(
                        False,
                        f"错误：列表抓取失败（{type(exc).__name__}: {exc}）。"
                        "可改用 browser_fetch 打开该列表页。",
                        "采集失败",
                    )
                # 已采集到部分页后中断：保留结果并标记不完整。
                reason = "fetch_error"
                break

            final_key, _frag = urldefrag(final_url)
            visited.add(final_key)
            page_items_raw = extract_list_items(html or "", final_url)
            next_url = find_next_page(html or "", final_url)

            page_dates = [it.date for it in page_items_raw]
            records.append(
                PageRecord(
                    page=page_index,
                    url=final_url,
                    count=len(page_items_raw),
                    min_date=min(page_dates) if page_dates else None,
                    max_date=max(page_dates) if page_dates else None,
                )
            )

            if page_index == 1 and not page_items_raw and next_url:
                return ToolResult(
                    False,
                    "collect_list 未能在首屏解析到成组的日期条目，但检测到分页入口，"
                    "该列表很可能由 JavaScript 动态加载或需要登录。请改用 browser_fetch "
                    f"打开并沿分页查看：{final_url}（下一页：{next_url}）。",
                    "动态列表需浏览器渲染",
                )

            for raw in page_items_raw:
                key = _same_item_key(raw.date, raw.title, raw.url)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                items.append(
                    CollectedItem(
                        date=raw.date, title=raw.title, url=raw.url, page=page_index
                    )
                )

            # 倒序列表整页越过起始日期：窗口不会再出现在更旧的页。
            if (
                start_date
                and len(page_items_raw) >= _MIN_PAGE_ITEMS_FOR_DATE_STOP
                and page_dates
                and max(page_dates) < start_date
            ):
                reason = "before_window"
                next_url = None
                break

            if not next_url:
                reason = "end"
                break

            next_key, _frag = urldefrag(next_url)
            if next_key in visited:
                reason = "cycle"
                break

            # 到达软页数时，若给了明确起始日期窗且硬熔断更高，自动放宽到硬顶，
            # 在同一调用内翻到日期下界；时间盒与上面的日期/循环/失败判断仍是主停止条件。
            # 没有日期下界的超长列表不自动延长，尊重调用方的页数限制并返回续翻链接。
            if page_index >= effective_limit:
                if start_date and effective_limit < hard_limit:
                    effective_limit = hard_limit
                else:
                    reason = "max_pages"
                    break

            current = next_url

        return self._format_result(
            url=url,
            items=items,
            records=records,
            reason=reason,
            next_url=next_url,
            requests_made=requests_made,
            elapsed=self._budget - max(0.0, deadline - time.monotonic()),
            start_date=start_date,
            end_date=end_date,
            keywords=keywords,
            exclude_keywords=exclude_keywords,
            incomplete_url=current if reason not in _COMPLETE_REASONS else None,
        )

    def _format_result(
        self,
        *,
        url: str,
        items: list[CollectedItem],
        records: list[PageRecord],
        reason: str,
        next_url: str | None,
        requests_made: int,
        elapsed: float,
        start_date: str | None,
        end_date: str | None,
        keywords: list[str],
        exclude_keywords: list[str],
        incomplete_url: str | None,
    ) -> ToolResult:
        complete = reason in _COMPLETE_REASONS and bool(records)
        window = [
            it
            for it in items
            if (not start_date or it.date >= start_date)
            and (not end_date or it.date <= end_date)
        ]

        def title_kept(title: str) -> bool:
            low = title.lower()
            if keywords and not any(kw in low for kw in keywords):
                return False
            if exclude_keywords and any(kw in low for kw in exclude_keywords):
                return False
            return True

        filtering = bool(keywords or exclude_keywords)
        matched = [it for it in window if title_kept(it.title)]

        all_dates = [it.date for it in items]
        coverage = (
            f"{min(all_dates)} 至 {max(all_dates)}" if all_dates else "未识别到日期"
        )
        window_label = f"{start_date or '最早'} ~ {end_date or '最新'}"
        status_word = "完整" if complete else "不完整（仅已翻页部分，不能当作最终总数）"

        lines = [
            "列表自动翻页采集结果",
            f"时间窗：{window_label}；翻页 {len(records)} 页 / "
            f"请求 {requests_made} 次 / 耗时约 {elapsed:.1f}s",
            f"已翻页日期覆盖：{coverage}",
            f"停止原因：{_REASON_TEXT.get(reason, reason)}；覆盖状态：{status_word}",
        ]

        if filtering:
            conditions = []
            if keywords:
                conditions.append(f"保留「{', '.join(keywords)}」")
            if exclude_keywords:
                conditions.append(f"排除「{', '.join(exclude_keywords)}」")
            lines.append(
                f"窗口内条目总数：{len(window)}；按标题条件"
                f"（{'；'.join(conditions)}）命中：{len(matched)} 条"
            )
        else:
            lines.append(f"窗口内条目数：{len(window)} 条")

        if not complete:
            resume = next_url or incomplete_url
            lines.append(
                "⚠ 未覆盖完整时间窗，上述计数只是已采集页的部分结果，"
                "不要直接作为题目最终答案；可缩小时间范围、用站内搜索/页码参数，"
                "或用本工具的 url 参数从下面的续翻链接继续采集："
                f"{resume or '（未获得下一页链接，可改用 browser_fetch 或更精确的栏目/页码 URL）'}"
            )

        shown = matched[: self._list_items_limit]
        if shown:
            lines.append("")
            lines.append("命中条目（按页面顺序，日期 + 标题 + 链接）：")
            for it in shown:
                title = it.title or "（无标题）"
                suffix = f" — {it.url}" if it.url else ""
                lines.append(f"- {it.date} {title}{suffix}")
            if len(matched) > len(shown):
                lines.append(f"……其余 {len(matched) - len(shown)} 条未展开，以工具计数为准")
        elif complete:
            lines.append("时间窗内未识别到符合条件的条目；请核对栏目、子类型与日期口径。")

        if records:
            tail = records[-3:]
            lines.append("")
            lines.append(
                "末几页日期范围："
                + "；".join(
                    f"P{r.page}[{r.count}条 {r.min_date or '?'}~{r.max_date or '?'}]"
                    for r in tail
                )
            )

        if complete:
            lines.append("")
            lines.append(
                "✅ 时间窗已完整覆盖：若题目只要求该列表在本时间窗内的条数，"
                "上面的计数与清单就是逐页核实后的最终枚举，可直接按题面口径作答并结束，"
                "不要再用 web_fetch 重复打开这些分页；只有还需读取某一条详情正文里的"
                "确切日期、作者、数值等字段时，才抓取对应条目链接。若题目另有明确的"
                "子栏目或标题类型限定，按限定在清单上筛选，或带 title_include/"
                "title_exclude 重新统计，不要自行猜测分页文件名。"
            )

        summary = (
            f"{'完整' if complete else '部分'}采集 {len(records)} 页 · "
            f"窗口 {len(window)} 条"
            + (f" · 标题命中 {len(matched)}" if filtering else "")
        )
        return ToolResult(True, "\n".join(lines), summary)
