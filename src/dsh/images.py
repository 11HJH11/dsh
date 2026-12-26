"""从渲染后的 HTML 中提取可能承载答案的内容图片链接。

只做通用的链接发现（相对地址补全、懒加载属性、去图标/头像/占位图、去重限量），
不针对任何具体站点或题目；提取结果交给 image_qa 工具按需做视觉识别。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import urldefrag, urljoin, urlsplit

# 懒加载站点常把真实地址放在这些属性里。
_SRC_ATTRS = (
    "src",
    "data-src",
    "data-original",
    "data-lazy-src",
    "data-actualsrc",
    "data-echo",
)
# 图标、头像、二维码、统计像素等几乎不可能承载榜单/图表答案，按 URL 特征过滤。
_BAD_URL_HINT = re.compile(
    r"(icon|logo|avatar|sprite|emoji|loading|placeholder|spinner|blank|"
    r"/face/|headimg|qrcode|qr-code|/qrcode|1x1|pixel|tracker|stat\.|counter)",
    re.IGNORECASE,
)
_DIM_RE = re.compile(r"\d+")


@dataclass(frozen=True)
class ImageLink:
    url: str
    alt: str = ""


class _ImageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.items: list[tuple[str, str, str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "img":
            return
        attr = {k.lower(): (v or "") for k, v in attrs}
        url = ""
        for key in _SRC_ATTRS:
            if attr.get(key, "").strip():
                url = attr[key].strip()
                break
        if not url and attr.get("srcset"):
            # srcset 形如 "small.jpg 1x, large.jpg 2x"，取第一个候选。
            first = attr["srcset"].split(",")[0].strip().split(" ")[0]
            url = first
        if url:
            self.items.append(
                (
                    url,
                    attr.get("alt", ""),
                    attr.get("width", ""),
                    attr.get("height", ""),
                )
            )


def _tiny(width: str, height: str) -> bool:
    for value in (width, height):
        match = _DIM_RE.search(value or "")
        if match and int(match.group()) < 48:
            return True
    return False


def max_image_links(default: int = 5) -> int:
    raw = (os.environ.get("DSH_MAX_IMAGE_LINKS") or "").strip()
    if not raw:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        return default


def extract_image_links(html: str, base_url: str, limit: int | None = None) -> list[ImageLink]:
    """返回补全为绝对 http(s) 地址、去重并过滤装饰小图后的内容图片。"""
    if not html or not base_url:
        return []
    if limit is None:
        limit = max_image_links()
    if limit <= 0:
        return []

    parser = _ImageParser()
    try:
        parser.feed(html)
        parser.close()
    except Exception:
        pass

    links: list[ImageLink] = []
    seen: set[str] = set()
    for raw_url, alt, width, height in parser.items:
        if raw_url.startswith("data:"):
            continue
        if _BAD_URL_HINT.search(raw_url) or _tiny(width, height):
            continue
        absolute = urljoin(base_url, raw_url)
        absolute, _fragment = urldefrag(absolute)
        parts = urlsplit(absolute)
        if parts.scheme not in {"http", "https"} or not parts.hostname:
            continue
        if absolute in seen:
            continue
        seen.add(absolute)
        clean_alt = re.sub(r"\s+", " ", alt or "").strip()[:80]
        links.append(ImageLink(absolute, clean_alt))
        if len(links) >= limit:
            break
    return links


def format_image_links(links: list[ImageLink]) -> str:
    """渲染成附加在网页正文后的候选图片清单；无图片时返回空串。"""
    if not links:
        return ""
    lines = [
        "",
        "页面图片链接（若答案位于榜单截图、互动榜长图、折线/柱状图、表格扫描件等图片中，"
        "调用 image_qa 读取对应链接，并在 question 中写清要提取的字段；图标/头像/广告无需识别）：",
    ]
    for index, image in enumerate(links, 1):
        alt = f"（alt：{image.alt}）" if image.alt else ""
        lines.append(f"[{index}] {image.url}{alt}")
    return "\n".join(lines)
