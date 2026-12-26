"""列表页结构化摘要：把“标题链接 + 邻近日期”和“下一页”从 HTML 中对应起来。

静态抓取得到的列表页常把通知条目放在 JavaScript 接口里，纯文本只剩导航；
模型看不到日期与真实分页链接时，会按文件名规律猜页码、把抓取预算耗在空壳上。
本模块只用标准库线性扫描可见文本与链接区间，通用识别成组日期条目和明确的
“下一页”入口：

- 不绑定任何学校、站点、栏目、题号或答案；
- 只做页面结构解析，是否落入题目时间窗仍由 Agent 结合题面判断；
- 识别不到成组条目时返回空串，避免污染普通文章、PDF 或 JSON 结果。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from datetime import date
from html.parser import HTMLParser
from urllib.parse import urldefrag, urljoin, urlsplit

# 2024-08-21 / 2024/8/21 / 2024.8.21 / 2024年8月21日；前后加数字边界，
# 避免从长数字、URL 片段中截出“日期”。
_DATE_RE = re.compile(
    r"(?<!\d)(20\d{2})\s*[-/.年]\s*(\d{1,2})\s*[-/.月]\s*(\d{1,2})\s*日?(?!\d)"
)
_WS_RE = re.compile(r"\s+")
_SKIP_HREF_RE = re.compile(r"^(javascript:|mailto:|tel:|data:|#)", re.IGNORECASE)
_BLOCK_TAGS = {
    "li", "tr", "dd", "dt", "p", "div", "br", "td", "th", "article",
    "section", "header", "footer", "h1", "h2", "h3", "h4", "h5", "h6",
}
# 日期与标题链接在可见文本中的最大间隔（字符）；列表项内通常紧邻。
_DATE_LINK_GAP = 80
_NEXT_TEXT_RE = re.compile(
    r"下一页|下一頁|后一页|後一頁|next\s*page|^(next|older|»|›|>)$",
    re.IGNORECASE,
)
_PREV_TEXT_RE = re.compile(r"上一|上頁|上一页|prev", re.IGNORECASE)
# 日期只出现在链接路径、可见文本无日期时的兜底识别，例如：
# /2024/0930/123.htm、/2024/09/30/123.htm、/2024-09-30/、/20240930123.htm。
# 只解析 path、不解析 query，避免把 ?date= 之类的查询参数误当成条目日期。
_URL_DATE_PATTERNS = (
    re.compile(r"/(20\d{2})/(\d{2})(\d{2})(?=/|[-_.]|\.|$)"),
    re.compile(r"/(20\d{2})[-_/](\d{1,2})[-_/](\d{1,2})(?=/|\.|$)"),
    re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)"),
)
# URL 日期反查时，标题像分页/导航/纯页码的链接不是文章条目。
_NAV_TITLE_RE = re.compile(
    r"^(?:下一页|下一頁|上一页|上一頁|更多|更多>>?|more|next|prev|older|newer|"
    r"首页|首頁|尾页|尾頁|\d+|[»›>…\-_]+)$",
    re.IGNORECASE,
)
_MIN_URL_TITLE_LEN = 4


@dataclass(frozen=True)
class ListItem:
    date: str
    title: str
    url: str


class _ListParser(HTMLParser):
    """按文档顺序收集可见文本片段，并记录每个 <a> 覆盖的文本区间与 href。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.links: list[tuple[int, int, str, str]] = []
        self._length = 0
        self._anchor_stack: list[tuple[str, str, int]] = []

    def _append(self, text: str) -> None:
        if text:
            self.parts.append(text)
            self._length += len(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in _BLOCK_TAGS:
            self._append(" ")
        if tag != "a":
            return
        href = ""
        rel = ""
        for key, value in attrs:
            if key.lower() == "href":
                href = (value or "").strip()
            elif key.lower() == "rel":
                rel = (value or "").lower()
        self._anchor_stack.append((href, rel, self._length))

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _BLOCK_TAGS:
            self._append(" ")
        if tag == "a" and self._anchor_stack:
            href, rel, start = self._anchor_stack.pop()
            self.links.append((start, self._length, href, rel))

    def handle_data(self, data: str) -> None:
        self._append(data)


def _clean(text: str) -> str:
    return _WS_RE.sub(" ", text or "").strip()


def _absolute_http(base_url: str, href: str) -> str | None:
    if not href or _SKIP_HREF_RE.search(href):
        return None
    absolute, _frag = urldefrag(urljoin(base_url, href))
    parts = urlsplit(absolute)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        return None
    return absolute


def _valid_iso(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        # 非法日历日期（如 13 月、2 月 31 日）不应被当成发布日期。
        return None


def _date_from_url(url: str) -> str | None:
    """从链接路径中解析合法发布日期；路径不含日期或日期非法时返回 None。"""
    try:
        path = urlsplit(url).path
    except ValueError:
        return None
    for pattern in _URL_DATE_PATTERNS:
        match = pattern.search(path or "")
        if match is None:
            continue
        iso = _valid_iso(
            int(match.group(1)), int(match.group(2)), int(match.group(3))
        )
        if iso is not None:
            return iso
    return None


def _nearest_link(
    ds: int,
    de: int,
    links: list[tuple[int, int, str, str]],
    full_text: str,
    base_url: str,
) -> tuple[str, str] | None:
    best: tuple[int, int, int, str] | None = None  # distance, start, end, url
    for start, end, href, _rel in links:
        url = _absolute_http(base_url, href)
        if url is None:
            continue
        if start <= ds and end >= de:
            distance = 0  # 日期本身位于链接文本内
        elif end <= ds:
            distance = ds - end
        elif start >= de:
            distance = start - de
        else:
            distance = 0
        if distance > _DATE_LINK_GAP:
            continue
        if best is None or distance < best[0]:
            best = (distance, start, end, url)
    if best is None:
        return None
    _dist, start, end, url = best
    title = _clean(full_text[start:end])[:80]
    return title, url


def extract_list_items(html: str, base_url: str) -> list[ListItem]:
    """提取“日期 + 最近标题链接”的列表条目，按页面出现顺序、按条目去重。"""
    if not html or not base_url:
        return []
    parser = _ListParser()
    try:
        parser.feed(html)
        parser.close()
    except Exception:  # noqa: BLE001 - 解析失败不应影响正文抓取
        return []

    full_text = "".join(parser.parts)
    # (文档位置, 日期, 标题, URL)：文本日期与 URL 日期两路合并后按出现顺序输出。
    found: list[tuple[int, str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()

    def add(position: int, iso: str, title: str, url: str) -> None:
        key = (iso, title, url)
        if key in seen:
            return
        seen.add(key)
        found.append((position, iso, title, url))

    for match in _DATE_RE.finditer(full_text):
        try:
            year, month, day = (int(match.group(i)) for i in range(1, 4))
        except ValueError:
            continue
        iso = _valid_iso(year, month, day)
        if iso is None:
            continue
        linked = _nearest_link(
            match.start(), match.end(), parser.links, full_text, base_url
        )
        if linked is None:
            continue
        title, url = linked
        add(match.start(), iso, title, url)

    # 可见文本没有日期时（日期只存在于 href 路径），用链接自身日期补条目。
    for start, end, href, _rel in parser.links:
        url = _absolute_http(base_url, href)
        if url is None:
            continue
        iso = _date_from_url(url)
        if iso is None:
            continue
        title = _clean(full_text[start:end])
        if len(title) < _MIN_URL_TITLE_LEN or _NAV_TITLE_RE.match(title):
            continue
        add(start, iso, title, url)

    found.sort(key=lambda row: row[0])
    return [ListItem(date=iso, title=title, url=url) for _pos, iso, title, url in found]


def find_next_page(html: str, base_url: str) -> str | None:
    """返回明确的“下一页”绝对链接；只有页码而无方向控件时不猜测。"""
    if not html or not base_url:
        return None
    parser = _ListParser()
    try:
        parser.feed(html)
        parser.close()
    except Exception:  # noqa: BLE001
        return None
    full_text = "".join(parser.parts)
    for start, end, href, rel in parser.links:
        url = _absolute_http(base_url, href)
        if url is None:
            continue
        text = _clean(full_text[start:end])
        rel_tokens = set((rel or "").split())
        is_next_rel = "next" in rel_tokens
        is_next_text = bool(_NEXT_TEXT_RE.search(text)) and not _PREV_TEXT_RE.search(text)
        if is_next_rel or is_next_text:
            return url
    return None


def max_summary_items() -> int:
    raw = (os.environ.get("DSH_LIST_SUMMARY_ITEMS") or "").strip()
    try:
        value = int(raw) if raw else 40
    except ValueError:
        value = 40
    return max(5, min(value, 100))


def format_list_summary(html: str, base_url: str) -> str:
    """生成附加在抓取正文后的列表摘要；非成组列表页返回空串。"""
    try:
        items = extract_list_items(html, base_url)
        next_url = find_next_page(html, base_url)
    except Exception:  # noqa: BLE001 - 摘要永远不能拖垮主工具
        return ""

    if len(items) >= 2:
        dates = sorted({item.date for item in items})
        cap = max_summary_items()
        lines = [
            "",
            f"列表结构化摘要：自动识别到 {len(items)} 条带完整年月日的条目（按页面顺序）。"
            "统计条数时以这些条目的标题与日期为准，勿把导航、页脚或正文中的其他日期计入：",
        ]
        for item in items[:cap]:
            title = item.title or "（无标题链接）"
            lines.append(f"- {item.date} {title}")
        if len(items) > cap:
            lines.append(f"……其余 {len(items) - cap} 条未展开")
        lines.append(f"本页日期范围：{dates[0]} 至 {dates[-1]}")
        if next_url:
            lines.append(f"下一页真实链接：{next_url}")
        return "\n".join(lines)

    # 有明确分页入口却没有成组日期：典型 JS 动态列表/登录后列表，提示换渲染通道，
    # 而不是让模型按 listN 文件名盲猜页码。
    if next_url:
        return (
            "\n列表结构化摘要：检测到“下一页”入口，但本页未识别到成组的标题+日期条目，"
            "列表很可能由 JavaScript 动态加载或需要登录。需要逐条翻页统计时，"
            f"优先改用 browser_fetch 渲染当前页（{base_url}），再沿真实分页链接继续；"
            f"下一页入口：{next_url}"
        )
    return ""
