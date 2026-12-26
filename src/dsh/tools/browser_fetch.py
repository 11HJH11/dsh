"""browser_fetch 工具：用无头浏览器渲染 JS 页面并复用登录态读取正文。"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import urlsplit

from ..browser_runtime import BrowserRenderer, BrowserRenderError
from ..config import Config
from ..htmltext import extract_text
from ..images import extract_image_links, format_image_links
from ..listextract import format_list_summary
from ..net import UnsafeURLError, assert_public_url, normalize_url
from ..pagelinks import extract_page_links, format_page_links
from .base import FunctionTool, ToolResult
from .web_fetch import fetch_hard_chars, locate_windows


class BrowserFetchTool(FunctionTool):
    name = "browser_fetch"
    description = (
        "用真实浏览器内核打开需要 JavaScript 渲染、无限滚动或登录后才可见的页面，"
        "提取渲染后的正文（自动复用本机已保存的登录状态）。适用于静态抓取拿不到的"
        "动态列表、互动/粉丝榜单、个人主页资料、视频排序等；普通文章、JSON 接口和 PDF "
        "仍优先用更快的 web_fetch。可传 query 定位长页面中的关键词片段。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "要打开的 http/https URL"},
            "query": {
                "type": "string",
                "description": "可选，长页面中要定位的关键词/字段名，多个词用空格分隔。",
            },
            "max_chars": {
                "type": "integer",
                "description": "返回正文最大字符数，范围 500-50000，默认 12000。",
                "minimum": 500,
                "maximum": 50000,
            },
            "scroll": {
                "type": "boolean",
                "description": "是否向下滚动触发懒加载，默认 true。",
            },
        },
        "required": ["url"],
        "additionalProperties": False,
    }

    def __init__(
        self,
        config: Config,
        renderer: Any | None = None,
        headless: bool | None = None,
    ) -> None:
        self._config = config
        self._renderer = renderer
        self._headless = headless
        # 浏览器一旦在本进程启动失败，后续调用快速降级，避免每题反复拉起超时。
        self._disabled_reason: str | None = None
        # 成功渲染过的 (URL, query, limit, scroll)，短路完全相同的重复调用。
        self._rendered_keys: set[tuple[str, str, int, bool]] = set()

    def _get_renderer(self) -> Any:
        if self._disabled_reason:
            raise BrowserRenderError(self._disabled_reason)
        if self._renderer is not None:
            return self._renderer
        renderer = BrowserRenderer(headless=self._headless)
        self._renderer = renderer
        return renderer

    def close(self) -> None:
        if self._renderer is not None and hasattr(self._renderer, "close"):
            try:
                self._renderer.close()
            except Exception:  # noqa: BLE001
                pass

    def run(
        self,
        url: str,
        query: str | None = None,
        max_chars: int | None = None,
        scroll: bool = True,
        **_: object,
    ) -> ToolResult:
        try:
            target = normalize_url(url)
        except (ValueError, UnsafeURLError) as exc:
            return ToolResult(False, f"错误：{exc}", "URL 无效")

        if not self._config.allow_private_network:
            try:
                assert_public_url(target)
            except UnsafeURLError as exc:
                return ToolResult(False, f"错误：{exc}", "已拦截不安全地址")

        try:
            limit = int(max_chars) if max_chars is not None else 12_000
        except (TypeError, ValueError):
            limit = 12_000
        limit = max(500, min(limit, 50_000))
        limit = min(limit, fetch_hard_chars())

        query_key = (query or "").strip()
        render_key = (target, query_key, limit, bool(scroll))
        if render_key in self._rendered_keys:
            return ToolResult(
                True,
                "该页面已用相同参数渲染读取过，结果已在本工具此前的返回中，"
                "不要原样重复打开。请更换 query、调整滚动/长度，或改用其他来源。",
                "重复渲染已跳过",
            )

        try:
            renderer = self._get_renderer()
            if not scroll and hasattr(renderer, "_scroll_rounds"):
                # 仅对内置渲染器生效；测试替身忽略。
                renderer._scroll_rounds = 0
            final_url, html = renderer.render(target)
        except BrowserRenderError as exc:
            # 启动级失败（缺依赖/浏览器）记录后快速失败；页面级失败不永久禁用。
            msg = str(exc)
            if "浏览器启动失败" in msg or "未安装 playwright" in msg:
                self._disabled_reason = msg
            return ToolResult(False, f"错误：{msg}", "浏览器渲染失败")
        except Exception as exc:  # noqa: BLE001 - 工具层兜底，不中断 Agent
            return ToolResult(
                False,
                f"错误：浏览器渲染异常（{type(exc).__name__}: {exc}）。",
                "渲染异常",
            )

        title, text = extract_text(html or "")
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if not text:
            return ToolResult(
                False,
                "错误：浏览器渲染后仍没有可提取的文本（可能需要登录、被验证页拦截或为纯媒体内容）。",
                "渲染正文为空",
            )

        total = len(text)
        located = False
        truncated = total > limit
        if truncated:
            windows = locate_windows(text, (query or "").strip(), limit) if query else None
            if windows:
                located = True
                text = windows + (
                    f"\n\n[长页共 {total} 字符，已按关键词「{query[:40]}」定位片段]"
                )
            else:
                text = text[:limit].rstrip() + (
                    f"\n\n[内容已截断：共 {total} 字符，仅显示前 {limit} 字符]"
                )

        host = urlsplit(final_url).hostname or urlsplit(target).hostname or ""
        headless_mode = getattr(renderer, "_headless", True)
        render_label = "无头浏览器" if headless_mode is not False else "有头浏览器"
        header = (
            f"标题：{title or '（无）'}\n"
            f"URL：{final_url}\n"
            f"渲染方式：{render_label}\n"
        )
        summary = f"浏览器渲染 · {total} 字符 · {host}"
        if located:
            summary += "（关键词定位）"
        elif truncated:
            summary += "（已截断）"
        link_block = format_page_links(extract_page_links(html or "", final_url))
        list_block = format_list_summary(html or "", final_url)
        image_block = format_image_links(extract_image_links(html or "", final_url))
        self._rendered_keys.add(render_key)
        return ToolResult(
            True,
            header + text + link_block + list_block + image_block,
            summary,
        )
