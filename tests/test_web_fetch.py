from __future__ import annotations

from contextlib import contextmanager

import httpx

from dsh.config import Config
from dsh.tools.web_fetch import WebFetchTool, _is_supported_type, locate_windows


def make_config(**overrides) -> Config:
    values = {
        "api_key": "test-key",
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-chat",
        "max_steps": 4,
        "request_timeout": 5.0,
        "search_timeout": 12.0,
        "fetch_timeout": 15.0,
        "search_backend": "auto",
        "searxng_url": None,
        "allow_private_network": False,
        "max_fetch_chars": 2500,
        "max_download_bytes": 2_000_000,
        "max_tool_chars": 16_000,
    }
    values.update(overrides)
    return Config(**values)


@contextmanager
def make_tool(handler, **overrides):
    client = httpx.Client(
        transport=httpx.MockTransport(handler), follow_redirects=False
    )
    tool = WebFetchTool(make_config(**overrides), client=client)
    try:
        yield tool
    finally:
        tool.close()


def test_fetches_html_and_follows_redirect():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/start":
            return httpx.Response(302, headers={"location": "/final"})
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text=(
                "<html><head><title>最终页</title></head><body>"
                "<script>SHOULD_NOT_APPEAR()</script>"
                "<h1>你好</h1><p>正文内容。</p></body></html>"
            ),
        )

    with make_tool(handler) as tool:
        result = tool.run("https://example.com/start")

    assert result.ok
    assert "标题：最终页" in result.content
    assert "URL：https://example.com/final" in result.content
    assert "你好" in result.content
    assert "SHOULD_NOT_APPEAR" not in result.content


def test_blocks_private_addresses():
    tool = WebFetchTool(make_config())
    try:
        result = tool.run("http://127.0.0.1:8080/admin")
    finally:
        tool.close()
    assert not result.ok
    assert "禁止访问非公网地址" in result.content


def test_redirect_to_private_address_is_blocked():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "http://127.0.0.1/secret"})

    with make_tool(handler) as tool:
        result = tool.run("https://example.com/start")

    assert not result.ok
    assert "禁止访问非公网地址" in result.content


def test_rejects_non_http_scheme():
    tool = WebFetchTool(make_config())
    try:
        result = tool.run("ftp://example.com/file.txt")
    finally:
        tool.close()
    assert not result.ok
    assert "只支持 http/https" in result.content


def test_unsupported_content_type():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "image/png"}, content=b"png")

    with make_tool(handler) as tool:
        result = tool.run("https://example.com/image.png")

    assert not result.ok
    assert "不支持的内容类型" in result.content


def test_json_is_pretty_printed():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/json; charset=utf-8"},
            text='{"a":1,"cn":"中文"}',
        )

    with make_tool(handler) as tool:
        result = tool.run("https://example.com/data.json")

    assert result.ok
    assert '"a": 1' in result.content
    assert '"cn": "中文"' in result.content


def test_truncates_text_to_max_chars():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text=f"<html><body><p>{'长' * 2000}</p></body></html>",
        )

    with make_tool(handler) as tool:
        result = tool.run("https://example.com/long", max_chars=500)

    assert result.ok
    assert "仅显示前 500 字符" in result.content
    assert "已截断" in result.summary


def test_gbk_meta_charset():
    body = (
        "<html><head><meta charset='gbk'><title>中文页面</title></head>"
        "<body>你好，世界</body></html>"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/html"}, content=body.encode("gbk")
        )

    with make_tool(handler) as tool:
        result = tool.run("https://example.com/gbk")

    assert result.ok
    assert "标题：中文页面" in result.content
    assert "你好，世界" in result.content


def test_download_limit():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/plain; charset=utf-8"},
            text="A" * 1000,
        )

    with make_tool(handler, max_download_bytes=100) as tool:
        result = tool.run("https://example.com/large.txt")

    assert result.ok
    assert "下载：已截断" in result.content


def test_http_error_status():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="not found")

    with make_tool(handler) as tool:
        result = tool.run("https://example.com/missing")

    assert not result.ok
    assert "HTTP 404" in result.content


def test_pdf_content_type_is_supported():
    assert _is_supported_type("application/pdf")


def test_extracts_pdf_text(monkeypatch):
    monkeypatch.setattr("dsh.tools.web_fetch._extract_pdf", lambda _: "Listing expenses 5,733")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/pdf"},
            content=b"%PDF-1.4",
        )

    with make_tool(handler) as tool:
        result = tool.run("https://example.com/report.pdf")

    assert result.ok
    assert "5,733" in result.content
    assert "application/pdf" in result.content


def test_retries_once_after_403(monkeypatch):
    monkeypatch.setattr("dsh.tools.web_fetch._RETRY_BACKOFF", 0)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(403, text="blocked")
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text="<html><body><p>放行后的正文</p></body></html>",
        )

    with make_tool(handler) as tool:
        result = tool.run("https://example.com/protected")

    assert result.ok
    assert "放行后的正文" in result.content
    assert calls["n"] == 2


def test_gives_up_after_two_403(monkeypatch):
    monkeypatch.setattr("dsh.tools.web_fetch._RETRY_BACKOFF", 0)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(403, text="blocked")

    with make_tool(handler) as tool:
        result = tool.run("https://example.com/protected")

    assert not result.ok
    assert "HTTP 403" in result.content
    assert calls["n"] == 2


def test_locate_windows_finds_keyword_deep_in_long_text():
    text = "甲" * 5000 + "上市开支 5,733 千美元" + "乙" * 5000

    window = locate_windows(text, "上市开支 Listing expenses", 1000)

    assert window is not None
    assert "5,733" in window
    assert locate_windows(text, "不存在的关键词", 1000) is None
    assert locate_windows("短文本", "关键词", 1000) is None


def test_fetch_with_query_locates_instead_of_head():
    body = "HEADTOKEN" + "甲" * 5000 + "上市开支 573.3 万美元" + "乙" * 5000

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/plain; charset=utf-8"},
            text=body,
        )

    with make_tool(handler) as tool:
        result = tool.run("https://example.com/report.txt", max_chars=1000, query="上市开支")

    assert result.ok
    assert "573.3" in result.content
    assert "HEADTOKEN" not in result.content
    assert "关键词定位" in result.summary


def test_network_failure_falls_back_to_proxy_client():
    def direct_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("direct blocked")

    def proxy_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/plain; charset=utf-8"},
            text="代理通道拿到的正文",
        )

    direct = httpx.Client(transport=httpx.MockTransport(direct_handler))
    proxy = httpx.Client(transport=httpx.MockTransport(proxy_handler))
    tool = WebFetchTool(make_config(), client=direct, proxy_client=proxy)
    try:
        result = tool.run("https://blocked.example.com/doc")
    finally:
        tool.close()

    assert result.ok
    assert "代理通道拿到的正文" in result.content


def test_read_timeout_with_proxy_switches_channel():
    def direct_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow read")

    def proxy_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/plain; charset=utf-8"},
            text="代理读取成功",
        )

    direct = httpx.Client(transport=httpx.MockTransport(direct_handler))
    proxy = httpx.Client(transport=httpx.MockTransport(proxy_handler))
    tool = WebFetchTool(make_config(), client=direct, proxy_client=proxy)
    try:
        result = tool.run("https://slow.example.com/report.pdf")
    finally:
        tool.close()

    assert result.ok
    assert "代理读取成功" in result.content


def test_host_circuit_breaker_opens_after_channel_failures(monkeypatch):
    monkeypatch.setattr("dsh.tools.web_fetch._RETRY_BACKOFF", 0)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(502, text="bad gateway")

    with make_tool(handler) as tool:
        first = tool.run("https://flaky.example.com/a")
        second = tool.run("https://flaky.example.com/b")
        assert not first.ok and not second.ok
        # 阈值默认 2：第三次同域请求在本地熔断，不再真正发 HTTP。
        blocked = tool.run("https://flaky.example.com/c")

    assert not blocked.ok
    assert blocked.summary == "站点静态通道熔断"
    assert "browser_fetch" in blocked.content
    # 每次 502 内部退避重试一次：a、b 各 2 个请求，c 不再发请求。
    assert calls["n"] == 4


def test_missing_url_does_not_trip_host_circuit():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(404, text="missing")

    with make_tool(handler) as tool:
        for path in ("/a", "/b", "/c"):
            result = tool.run(f"https://flaky.example.com{path}")
            assert result.summary == "HTTP 404"
        again = tool.run("https://flaky.example.com/d")

    # 404 属于单个 URL 不存在，不熔断整个域名，每次都实际请求。
    assert again.summary == "HTTP 404"
    assert calls["n"] == 4


def test_successful_response_resets_host_failure_streak(monkeypatch):
    monkeypatch.setattr("dsh.tools.web_fetch._RETRY_BACKOFF", 0)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ok":
            return httpx.Response(
                200,
                headers={"content-type": "text/plain; charset=utf-8"},
                text="正常正文内容",
            )
        return httpx.Response(502, text="bad gateway")

    with make_tool(handler) as tool:
        tool.run("https://flaky.example.com/bad1")
        ok = tool.run("https://flaky.example.com/ok")
        assert ok.ok
        again = tool.run("https://flaky.example.com/bad2")

    # 成功已重置计数，重置后的第一次通道失败不会立即熔断。
    assert again.summary == "HTTP 502"


def test_host_block_limit_env_parsing(monkeypatch):
    from dsh.tools.web_fetch import host_block_limit

    monkeypatch.setenv("DSH_HOST_BLOCK_LIMIT", "1")
    assert host_block_limit() == 1
    monkeypatch.setenv("DSH_HOST_BLOCK_LIMIT", "99")
    assert host_block_limit() == 10
    monkeypatch.setenv("DSH_HOST_BLOCK_LIMIT", "not-a-number")
    assert host_block_limit() == 2


def test_hard_chars_caps_large_model_request(monkeypatch):
    monkeypatch.setenv("DSH_FETCH_HARD_CHARS", "1000")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text=f"<html><body><p>{'长' * 5000}</p></body></html>",
        )

    with make_tool(handler) as tool:
        result = tool.run("https://example.com/huge", max_chars=50000)

    assert result.ok
    assert "仅显示前 1000 字符" in result.content


def test_identical_fetch_is_served_by_dedup_short_circuit():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text="<html><body><p>相同的正文内容</p></body></html>",
        )

    with make_tool(handler) as tool:
        first = tool.run("https://example.com/page")
        second = tool.run("https://example.com/page")

    assert first.ok and second.ok
    assert second.summary == "重复抓取已跳过"
    assert calls["n"] == 1


def test_different_query_reuses_cached_fulltext_without_refetch():
    calls = {"n": 0}
    body = "<html><body><p>上市开支 573.3 万美元 " + "填充" * 2000 + "</p></body></html>"

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text=body,
        )

    with make_tool(handler) as tool:
        first = tool.run("https://example.com/report")
        second = tool.run("https://example.com/report", query="上市开支")
        # 完全相同参数仍走去重短路；换 query 不重复发 HTTP，而是复用全文本地定位。
        third = tool.run("https://example.com/report", query="上市开支")

    assert first.ok and second.ok and third.ok
    assert calls["n"] == 1
    assert "缓存" in second.content
    assert "573.3" in second.content
    assert third.summary == "重复抓取已跳过"


def test_cache_disabled_refetches_on_different_query(monkeypatch):
    monkeypatch.setenv("DSH_FETCH_CACHE_CHARS", "0")
    calls = {"n": 0}
    body = "<html><body><p>上市开支 573.3 万美元 " + "填充" * 2000 + "</p></body></html>"

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            200,
            headers={"content-type": "text/html; charset=utf-8"},
            text=body,
        )

    with make_tool(handler) as tool:
        tool.run("https://example.com/report")
        tool.run("https://example.com/report", query="上市开支")

    assert calls["n"] == 2
