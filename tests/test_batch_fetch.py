from dsh.tools.base import ToolResult
from dsh.tools.batch_fetch import BatchFetchTool


class _StubFetch:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int | None, str | None]] = []

    def run(
        self,
        url: str,
        max_chars: int | None = None,
        query: str | None = None,
        **_,
    ) -> ToolResult:
        self.calls.append((url, max_chars, query))
        if "bad" in url:
            return ToolResult(False, "错误：404", "抓取失败")
        return ToolResult(True, f"正文-{url}", "ok")


def test_batch_fetch_dedupes_and_keeps_going() -> None:
    stub = _StubFetch()
    tool = BatchFetchTool(stub, max_workers=2)
    res = tool.run(
        urls=["https://a.test/1", "https://a.test/1", "https://bad.test/2", "ftp://x"],
        query="字段",
        max_chars=99,
    )
    assert res.ok and "1/2" in res.summary
    assert "正文-https://a.test/1" in res.content
    assert len(stub.calls) == 2
    assert all(call[1] == 500 and call[2] == "字段" for call in stub.calls)


def test_batch_fetch_rejects_empty() -> None:
    res = BatchFetchTool(_StubFetch()).run(urls=["not-a-url"])
    assert not res.ok