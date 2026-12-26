from __future__ import annotations

from dsh.browser_runtime import BrowserRenderError
from dsh.config import Config
from dsh.tools.browser_fetch import BrowserFetchTool


def make_config(**overrides) -> Config:
    values = {
        "api_key": "test-key",
        "base_url": "https://example.com",
        "model": "m",
        "max_steps": 4,
        "request_timeout": 5.0,
        "search_timeout": 9.0,
        "fetch_timeout": 14.0,
        "search_backend": "auto",
        "searxng_url": None,
        "allow_private_network": False,
        "max_fetch_chars": 2500,
        "max_download_bytes": 2_000_000,
        "max_tool_chars": 16_000,
    }
    values.update(overrides)
    return Config(**values)


class FakeRenderer:
    def __init__(self, html: str = "", url: str = "https://example.com/page") -> None:
        self.html = html
        self.url = url
        self.calls = 0
        self.closed = False

    def render(self, url: str):
        self.calls += 1
        return self.url, self.html

    def close(self) -> None:
        self.closed = True


def test_browser_fetch_extracts_rendered_text():
    html = "<html><head><title>动态页</title></head><body><p>榜单第一名：张三</p></body></html>"
    tool = BrowserFetchTool(make_config(), renderer=FakeRenderer(html))

    result = tool.run("https://example.com/dynamic")

    assert result.ok
    assert "榜单第一名：张三" in result.content
    assert "动态页" in result.content
    assert "无头浏览器" in result.content
    tool.close()


def test_browser_fetch_locates_keyword_deep_in_long_page():
    body = "HEADTOKEN" + "甲" * 5000 + "粉丝互动榜第一名昵称：小明" + "乙" * 5000
    html = f"<html><body><p>{body}</p></body></html>"
    tool = BrowserFetchTool(make_config(), renderer=FakeRenderer(html))

    result = tool.run("https://example.com/long", query="互动榜 昵称", max_chars=900)

    assert result.ok
    assert "小明" in result.content
    assert "HEADTOKEN" not in result.content
    assert "关键词定位" in result.summary
    tool.close()


def test_browser_fetch_blocks_private_url_without_render():
    renderer = FakeRenderer("<p>x</p>")
    tool = BrowserFetchTool(make_config(), renderer=renderer)

    result = tool.run("http://127.0.0.1:9000/admin")

    assert not result.ok
    assert "非公网" in result.content or "本机" in result.content
    assert renderer.calls == 0
    tool.close()


def test_browser_fetch_empty_text():
    tool = BrowserFetchTool(
        make_config(), renderer=FakeRenderer("<html><body><script>x=1</script></body></html>")
    )

    result = tool.run("https://example.com/empty")

    assert not result.ok
    assert "没有可提取的文本" in result.content
    tool.close()


def test_browser_fetch_startup_failure_disables_further_attempts():
    class BrokenRenderer(FakeRenderer):
        def render(self, url: str):
            self.calls += 1
            raise BrowserRenderError("浏览器启动失败：boom")

    renderer = BrokenRenderer()
    tool = BrowserFetchTool(make_config(), renderer=renderer)

    first = tool.run("https://example.com/a")
    second = tool.run("https://example.com/b")

    assert not first.ok and not second.ok
    assert "浏览器启动失败" in first.content
    # 启动级失败被缓存，第二次不再重复拉起浏览器。
    assert renderer.calls == 1
    tool.close()


def test_identical_browser_render_is_deduped():
    html = "<html><body><p>榜单第一名：张三</p></body></html>"
    renderer = FakeRenderer(html)
    tool = BrowserFetchTool(make_config(), renderer=renderer)

    first = tool.run("https://example.com/dynamic")
    second = tool.run("https://example.com/dynamic")

    assert first.ok and second.ok
    assert second.summary == "重复渲染已跳过"
    assert renderer.calls == 1
    tool.close()
