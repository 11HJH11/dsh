from __future__ import annotations

import httpx
import pytest

from dsh.config import Config
from dsh.tools.firecrawl import (
    FirecrawlClient,
    FirecrawlError,
    FirecrawlPage,
)
from dsh.tools.web_fetch import WebFetchTool

URL = "https://example.com/blocked"


def make_config(**overrides) -> Config:
    values = {
        "api_key": "test-key",
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-chat",
        "max_steps": 4,
        "request_timeout": 5.0,
        "search_timeout": 5.0,
        "fetch_timeout": 5.0,
        "search_backend": "auto",
        "searxng_url": None,
        "allow_private_network": False,
        "max_fetch_chars": 2500,
        "max_download_bytes": 2_000_000,
        "max_tool_chars": 16_000,
    }
    values.update(overrides)
    return Config(**values)


class FakeFirecrawl:
    def __init__(self, page: FirecrawlPage | None = None, error: Exception | None = None):
        self.page = page or FirecrawlPage(
            url=URL,
            final_url=URL,
            title="云端标题",
            markdown="FIRECRAWL_RENDERED_BODY 云端渲染正文",
        )
        self.error = error
        self.calls: list[str] = []

    def scrape(self, url: str) -> FirecrawlPage:
        self.calls.append(url)
        if self.error is not None:
            raise self.error
        return self.page

    def close(self) -> None:
        pass


@pytest.fixture(autouse=True)
def no_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("dsh.tools.web_fetch._RETRY_BACKOFF", 0)


def make_tool(handler, firecrawl=None) -> tuple[WebFetchTool, FakeFirecrawl | None]:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    fc = firecrawl if firecrawl is not None else FakeFirecrawl()
    tool = WebFetchTool(make_config(), client=client, firecrawl=fc)
    return tool, fc


def test_firecrawl_recovers_from_403():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="forbidden")

    tool, fc = make_tool(handler)
    result = tool.run(URL)
    tool.close()

    assert result.ok
    assert "FIRECRAWL_RENDERED_BODY" in result.content
    assert "Firecrawl" in result.content
    assert fc.calls == [URL]


def test_firecrawl_recovers_empty_js_shell():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text="<html><body><script>window.__INITIAL__={}</script></body></html>",
        )

    tool, fc = make_tool(handler)
    result = tool.run(URL)
    tool.close()

    assert result.ok
    assert "云端渲染正文" in result.content
    assert len(fc.calls) == 1


def test_without_firecrawl_keeps_original_403():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="forbidden")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    tool = WebFetchTool(make_config(), client=client, firecrawl=None)
    result = tool.run(URL)
    tool.close()

    assert not result.ok
    assert "HTTP 403" in result.content


def test_firecrawl_error_falls_back_to_original_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limited")

    fc = FakeFirecrawl(error=FirecrawlError("boom"))
    tool, fc = make_tool(handler, firecrawl=fc)
    result = tool.run(URL)
    tool.close()

    assert not result.ok
    assert "HTTP 429" in result.content
    assert fc.calls == [URL]


def test_firecrawl_success_is_cached_when_query_changes():
    requests_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests_count
        requests_count += 1
        return httpx.Response(403, text="forbidden")

    tool, fc = make_tool(handler)
    first = tool.run(URL, query="第一个字段")
    second = tool.run(URL, query="第二个字段")
    tool.close()

    assert first.ok and second.ok
    assert "云端渲染正文" in second.content
    # 403 会在同通道退避重试一次；第二次换 query 直接命中正文缓存，不再请求源站。
    assert requests_count == 2
    assert fc.calls == [URL]


def test_firecrawl_only_attempted_once_per_url():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text="forbidden")

    fc = FakeFirecrawl(error=FirecrawlError("still blocked"))
    tool, fc = make_tool(handler, firecrawl=fc)
    first = tool.run(URL, query="甲")
    second = tool.run(URL, query="乙")
    tool.close()

    assert not first.ok and not second.ok
    assert fc.calls == [URL]


def test_rescue_mode_skips_plain_network_errors(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("DSH_FIRECRAWL_MODE", raising=False)

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("dns failure")

    tool, fc = make_tool(handler)
    result = tool.run(URL)
    tool.close()

    assert not result.ok
    assert fc.calls == []


def test_always_mode_tries_firecrawl_on_network_error(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("DSH_FIRECRAWL_MODE", "always")

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("dns failure")

    tool, fc = make_tool(handler)
    result = tool.run(URL)
    tool.close()

    assert result.ok
    assert "FIRECRAWL_RENDERED_BODY" in result.content
    assert fc.calls == [URL]


def test_404_does_not_trigger_firecrawl():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="not found")

    tool, fc = make_tool(handler)
    result = tool.run(URL)
    tool.close()

    assert not result.ok
    assert "HTTP 404" in result.content
    assert fc.calls == []


def test_firecrawl_client_parses_v2_markdown():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/scrape"
        assert request.headers["Authorization"] == "Bearer fc-test"
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": {
                    "markdown": "# 标题\n正文",
                    "metadata": {"title": "T", "sourceURL": URL},
                },
            },
        )

    client = FirecrawlClient(
        api_key="fc-test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    page = client.scrape(URL)
    client.close()

    assert page.markdown == "# 标题\n正文"
    assert page.title == "T"
    assert page.final_url == URL


def test_firecrawl_quota_error_disables_client_without_extra_request():
    requests_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal requests_count
        requests_count += 1
        return httpx.Response(402, json={"error": "insufficient credits"})

    client = FirecrawlClient(
        api_key="fc-test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    with pytest.raises(FirecrawlError) as first:
        client.scrape(URL)
    assert first.value.fatal
    assert client.disabled_reason

    with pytest.raises(FirecrawlError):
        client.scrape(URL)
    client.close()

    assert requests_count == 1
