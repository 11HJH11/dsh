"""从 HTML 中提取栏目/分页链接，帮助 Agent 进入子栏目和翻深页。

纯文本抽取会丢弃 href，导致模型只能猜列表文件名。这里通用地保留少量
同站导航、列表与分页链接（绝对 URL + 锚文本），按导航价值排序、去重限量；
不针对任何具体站点、题目或 URL 结构写死规则，分页/栏目识别仅为排序加权。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import urldefrag, urljoin, urlsplit

# 分页控件锚文本：不同语言/站点的常见“下一页/末页/更早”。
_PAGER_TEXT_RE = re.compile(
    r"(下一页|下一頁|后一页|後一頁|上一页|上一頁|尾页|末页|更多|"
    r"更早|更早的|加载更多|查看更多|next|older|previous|prev|more)",
    re.IGNORECASE,
)
# 分页 URL 特征：?page=2、/page/2、index_2.html、list_3.htm、p=4 等。
_PAGER_URL_RE = re.compile(
    r"([?&/](page|pageno|pn|p|pageindex|currentpage)=?\d+|"
    r"/page/\d+|(index|list|news|notice)_\d+\.(s?html?|jsp|php|aspx))",
    re.IGNORECASE,
)
# 栏目/列表锚文本通用词（仅用于排序，不作为硬过滤）。
_SECTION_TEXT_RE = re.compile(
    r"(通知|公告|新闻|动态|资讯|公示|列表|教务|教学|科研|学术|活动|"
    r"报告|讲座|培养|招生|就业|更多|notice|announcement|news|event|"
    r"academic|research|course|program)",
    re.IGNORECASE,
)
_SKIP_HREF_RE = re.compile(r"^(javascript:|mailto:|tel:|data:|#)", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class PageLink:
    url: str
    text: str
    score: int


class _LinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._stack: list[tuple[str, list[str]]] = []
        self.items: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        href = ""
        for key, value in attrs:
            if key.lower() == "href":
                href = (value or "").strip()
                break
        self._stack.append((href, []))

    def handle_data(self, data: str) -> None:
        if self._stack:
            self._stack[-1][1].append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() != "a" or not self._stack:
            return
        href, parts = self._stack.pop()
        text = _WS_RE.sub(" ", "".join(parts)).strip()
        if href:
            self.items.append((href, text))


def max_page_links(default: int = 12) -> int:
    raw = (os.environ.get("DSH_MAX_PAGE_LINKS") or "").strip()
    if not raw:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        return default


def _same_site(host_a: str, host_b: str) -> bool:
    a = (host_a or "").lower().removeprefix("www.")
    b = (host_b or "").lower().removeprefix("www.")
    if not a or not b:
        return False
    return a == b or a.endswith("." + b) or b.endswith("." + a)


def _score(url: str, text: str, internal: bool) -> int:
    score = 0
    if internal:
        score += 100
    if _PAGER_TEXT_RE.search(text) or _PAGER_URL_RE.search(url):
        score += 60
    if _SECTION_TEXT_RE.search(text):
        score += 20
    if text:
        score += 5
    return score


def extract_page_links(
    html: str, base_url: str, limit: int | None = None
) -> list[PageLink]:
    """返回去重、按导航价值排序的栏目/分页绝对链接；无可用链接时为空。"""
    if not html or not base_url:
        return []
    if limit is None:
        limit = max_page_links()
    if limit <= 0:
        return []

    parser = _LinkParser()
    try:
        parser.feed(html)
        parser.close()
    except Exception:
        pass

    base_host = urlsplit(base_url).hostname or ""
    merged: dict[str, PageLink] = {}
    order: list[str] = []

    for raw_href, text in parser.items:
        if _SKIP_HREF_RE.search(raw_href):
            continue
        absolute = urljoin(base_url, raw_href)
        absolute, _fragment = urldefrag(absolute)
        parts = urlsplit(absolute)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            continue

        text = text[:40]
        internal = _same_site(base_host, parts.hostname)
        score = _score(absolute, text, internal)

        if absolute in merged:
            # 同一 URL 保留锚文本更完整的一条，分数取较高值。
            old = merged[absolute]
            if len(text) > len(old.text):
                merged[absolute] = PageLink(absolute, text, max(old.score, score))
            else:
                merged[absolute] = PageLink(absolute, old.text, max(old.score, score))
            continue

        merged[absolute] = PageLink(absolute, text, score)
        order.append(absolute)

    links = [merged[url] for url in order]
    # 分数降序，同分保持页面出现顺序（稳定排序）。
    links.sort(key=lambda item: item.score, reverse=True)
    return links[:limit]


def format_page_links(links: list[PageLink]) -> str:
    """渲染成附加在正文后的栏目/分页链接清单；无链接时返回空串。"""
    if not links:
        return ""
    lines = [
        "",
        "页面栏目/分页链接（需要进入子栏目、翻页或查找通知/报告列表时，"
        "优先从中选择真实链接，不要按文件名规律猜测地址；注意“下一页/页码/更多”"
        "及对应栏目，结合题目时间窗与类型筛选）：",
    ]
    for index, link in enumerate(links, 1):
        label = link.text or urlsplit(link.url).path.rsplit("/", 1)[-1] or "链接"
        lines.append(f"[{index}] {label}：{link.url}")
    return "\n".join(lines)
