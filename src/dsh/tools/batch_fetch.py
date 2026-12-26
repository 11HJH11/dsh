"""批量抓取工具：并行读取多条已知链接的正文。

用于 collect_list 给出多条公告/条目链接后，逐条用 web_fetch 太慢、调用次数不够的
场景（例如按月、按条目散落在 30+ 个子页面的数据）。只做并行抓取与拼接，不改变
WebFetchTool 的抓取/反爬/云端兜底逻辑。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from .base import FunctionTool, ToolResult
from .web_fetch import WebFetchTool

_MAX_URLS = 12
_DEFAULT_CHARS_PER_PAGE = 700
_MAX_TOTAL_CHARS = 24_000


class BatchFetchTool(FunctionTool):
    name = "batch_fetch"
    description = (
        "并行抓取多个已知链接的正文（一次 2~12 个 URL），适合 collect_list 已给出多条"
        "公告/条目链接、需要逐页读表格或字段时使用。传 query 可在每页里定位关键词片段；"
        "max_chars 为每页最多返回的字符数（默认 700）。不要用它替代 web_search 找链接。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "urls": {
                "type": "array",
                "items": {"type": "string"},
                "description": "要抓取的 http/https 链接列表（最多 12 个，来自搜索结果或列表页）",
            },
            "query": {
                "type": "string",
                "description": "可选。每页内定位的关键词/字段名（如“旅客发送量”），多词空格分隔。",
            },
            "max_chars": {
                "type": "integer",
                "description": "每个页面最多返回的字符数，默认 700，范围 500-2000",
                "minimum": 500,
                "maximum": 2000,
            },
        },
        "required": ["urls"],
        "additionalProperties": False,
    }

    def __init__(self, fetch_tool: WebFetchTool, max_workers: int = 8) -> None:
        self._fetch = fetch_tool
        self._max_workers = max(1, max_workers)

    def run(
        self,
        urls: list[str] | None = None,
        query: str | None = None,
        max_chars: int | None = None,
        **_: object,
    ) -> ToolResult:
        if not isinstance(urls, list):
            return ToolResult(False, "错误：urls 必须是 URL 数组。", "参数不匹配")
        clean: list[str] = []
        for item in urls:
            url = str(item or "").strip()
            if url.startswith(("http://", "https://")) and url not in clean:
                clean.append(url)
        if not clean:
            return ToolResult(False, "错误：urls 里没有有效的 http/https 链接。", "无有效链接")
        truncated = len(clean) > _MAX_URLS
        clean = clean[:_MAX_URLS]
        per_page = _clamp_chars(max_chars)

        def _one(url: str) -> tuple[str, ToolResult]:
            try:
                res = self._fetch.run(url=url, max_chars=per_page, query=query)
            except Exception as exc:  # noqa: BLE001 - 单个链接失败不拖垮整批
                res = ToolResult(False, f"错误：{type(exc).__name__}: {exc}", "抓取失败")
            return url, res

        with ThreadPoolExecutor(max_workers=min(self._max_workers, len(clean))) as pool:
            pair_results = list(pool.map(_one, clean))

        blocks: list[str] = []
        ok_count = 0
        total_chars = 0
        for idx, (url, res) in enumerate(pair_results, 1):
            body = (res.content or "").strip()
            if res.ok and body:
                ok_count += 1
            header = f"### [{idx}] {url}"
            block = f"{header}\n{body}"
            if total_chars + len(block) > _MAX_TOTAL_CHARS:
                remain = max(0, _MAX_TOTAL_CHARS - total_chars)
                if remain <= 40:
                    break
                block = block[:remain] + "\n…（总长度达上限，后续条目略）"
            blocks.append(block)
            total_chars += len(block)

        note = f"（超过 {_MAX_URLS} 个，只抓前 {_MAX_URLS} 个）" if truncated else ""
        summary = f"批量抓取 {ok_count}/{len(clean)} 成功{note}"
        return ToolResult(ok_count > 0, "\n\n".join(blocks), summary)


def _clamp_chars(value: int | None) -> int:
    if value is None:
        return _DEFAULT_CHARS_PER_PAGE
    try:
        n = int(value)
    except (TypeError, ValueError):
        return _DEFAULT_CHARS_PER_PAGE
    return max(500, min(n, 2000))