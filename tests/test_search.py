from __future__ import annotations

import base64

from dsh.search import (
    parse_baidu_html,
    parse_bing_html,
    parse_ddg_html,
    parse_so360_html,
    parse_toutiao_html,
)

DDG_HTML = """
<html><body>
  <div class="result results_links results_links_deep web-result">
    <div class="result__body">
      <h2 class="result__title">
        <a rel="nofollow" class="result__a"
           href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa%3Fx%3D1%26y%3D2&amp;rut=abc">
          Example <b>A</b>
        </a>
      </h2>
      <a class="result__snippet" href="https://example.com/a">这是<b>摘要</b> A。</a>
    </div>
  </div>
  <div class="result results_links results_links_deep web-result">
    <div class="result__body">
      <h2 class="result__title">
        <a class="result__a" href="https://example.com/a?x=1&amp;y=2">重复结果</a>
      </h2>
      <div class="result__snippet">重复的摘要。</div>
    </div>
  </div>
  <div class="result results_links results_links_deep web-result">
    <div class="result__body">
      <h2 class="result__title">
        <a class="result__a" href="https://example.org/b">Example B</a>
      </h2>
      <a class="result__snippet" href="https://example.org/b">第二个摘要。</a>
    </div>
  </div>
</body></html>
"""


def test_parse_ddg_html():
    results = parse_ddg_html(DDG_HTML)
    assert len(results) == 2
    first, second = results
    assert first.title == "Example A"
    assert first.url == "https://example.com/a?x=1&y=2"
    assert "摘要" in first.snippet
    assert second.url == "https://example.org/b"


def test_parse_ddg_skips_bad_links():
    html = (
        '<div class="result results_links">'
        '<a class="result__a" href="javascript:alert(1)">X</a></div>'
    )
    assert parse_ddg_html(html) == []


def test_parse_bing_html():
    wrapped = base64.urlsafe_b64encode(b"https://example.org/bg").decode().rstrip("=")
    html = f"""
    <ol id="b_results">
      <li class="b_algo">
        <h2><a href="https://www.bing.com/ck/a?!&&p=1&u=a1{wrapped}&ntb=1">
          示例 <strong>标题</strong>
        </a></h2>
        <div class="b_caption"><p class="b_lineclamp2">这是 <b>Bing</b> 摘要。</p></div>
      </li>
      <li class="b_algo">
        <h2><a href="https://example.net/page">第二条</a></h2>
        <p>第二段摘要，内容也足够长。</p>
      </li>
    </ol>
    """
    results = parse_bing_html(html)
    assert len(results) == 2
    first, second = results
    assert first.title == "示例 标题"
    assert first.url == "https://example.org/bg"
    assert first.snippet == "这是 Bing 摘要。"
    assert second.url == "https://example.net/page"
    assert "第二段摘要" in second.snippet


H3_HTML = """
<div>
  <h3><a href="https://www.baidu.com/link?url=abc">标题 <b>甲</b></a></h3>
  <p>摘要甲内容，包含关键信息。</p>
</div>
<div>
  <h3><a href="https://www.so.com/link?m=xyz">标题乙</a></h3>
  <p>摘要乙内容，另一条结果。</p>
</div>
"""


def test_parse_baidu_html():
    results = parse_baidu_html(H3_HTML)
    assert len(results) == 2
    assert results[0].title == "标题 甲"
    assert results[0].url == "https://www.baidu.com/link?url=abc"
    assert "摘要甲" in results[0].snippet
    assert results[1].url == "https://www.so.com/link?m=xyz"


def test_parse_so360_html():
    results = parse_so360_html(H3_HTML)
    assert len(results) == 2
    assert results[1].title == "标题乙"
    assert "摘要乙" in results[1].snippet


TT_HTML = """
{"title":"甲新闻","abstract":"甲摘要内容","media_name":"媒体A","datetime":"2026-12-01 10:00:00","article_url":"https://toutiao.com/group/1/"}
{"title":"乙新闻","article_url":"https://toutiao.com/group/2/"}
"""


def test_parse_toutiao_html():
    results = parse_toutiao_html(TT_HTML)
    assert len(results) == 2
    assert results[0].title == "甲新闻"
    assert "甲摘要" in results[0].snippet
    assert "媒体A" in results[0].snippet
    assert results[0].url == "https://toutiao.com/group/1/"
    assert results[1].title == "乙新闻"
    assert results[1].url == "https://toutiao.com/group/2/"


def test_parse_empty_pages():
    assert parse_ddg_html("") == []
    assert parse_bing_html("") == []
    assert parse_baidu_html("") == []
    assert parse_so360_html("") == []
    assert parse_toutiao_html("") == []


def test_parse_firecrawl_search_web_items():
    from dsh.search import parse_firecrawl_search

    payload = {
        "success": True,
        "data": {
            "web": [
                {"url": "https://example.com/1", "title": "标题一", "description": "摘要一"},
                {"url": "javascript:void(0)", "title": "坏链接"},
                {
                    "url": "https://example.com/2",
                    "title": "标题二",
                    "description": "第一行\n第二行",
                },
            ]
        },
    }
    results = parse_firecrawl_search(payload)
    assert [r.url for r in results] == ["https://example.com/1", "https://example.com/2"]
    assert results[0].snippet == "摘要一"
    assert results[1].snippet == "第一行 第二行"


def test_build_providers_puts_firecrawl_first_when_key(monkeypatch):
    from dsh.search import build_providers

    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")
    monkeypatch.delenv("DSH_FIRECRAWL_SEARCH", raising=False)
    monkeypatch.delenv("DSH_FIRECRAWL_ENABLED", raising=False)
    names = [p.name for p in build_providers("auto", None, 9.0)]
    assert names[0] == "Firecrawl"


def test_build_providers_skips_firecrawl_without_key(monkeypatch):
    from dsh.search import build_providers

    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("DSH_FIRECRAWL_SEARCH", raising=False)
    names = [p.name for p in build_providers("auto", None, 9.0)]
    assert "Firecrawl" not in names


def test_build_providers_skips_firecrawl_when_switch_off(monkeypatch):
    from dsh.search import build_providers

    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test")
    monkeypatch.setenv("DSH_FIRECRAWL_SEARCH", "0")
    names = [p.name for p in build_providers("auto", None, 9.0)]
    assert "Firecrawl" not in names


class _FakeProvider:
    def __init__(self, name, results):
        self.name = name
        self._results = results

    def search(self, query, max_results):
        return list(self._results)


def _tool_with(providers):
    from dsh.tools.web_search import WebSearchTool

    tool = WebSearchTool.__new__(WebSearchTool)
    tool._providers = providers
    tool._search_timeout = 12.0
    return tool


def test_search_round_robin_interleaves_sources(monkeypatch):
    import json

    from dsh.search import SearchResult

    # 本用例只验证跨源交错，关闭“同域名最多 2 条”的配额干扰。
    monkeypatch.setenv("DSH_SEARCH_PER_DOMAIN", "0")

    a = _FakeProvider(
        "Toutiao",
        [SearchResult(f"A{i}", f"https://a/{i}") for i in range(3)],
    )
    b = _FakeProvider(
        "Bing",
        [SearchResult(f"B{i}", f"https://b/{i}") for i in range(2)],
    )
    tool = _tool_with([a, b])
    result = tool.run("测试")
    payload = json.loads(result.content)
    titles = [item["title"] for item in payload["results"]]
    assert titles == ["A0", "B0", "A1", "B1", "A2"]


def test_search_dedupes_shared_url():
    import json

    from dsh.search import SearchResult

    a = _FakeProvider("Toutiao", [SearchResult("A1", "https://x/1")])
    b = _FakeProvider("Bing", [SearchResult("重复", "https://x/1")])
    tool = _tool_with([a, b])
    payload = json.loads(tool.run("测试").content)
    assert len(payload["results"]) == 1
    assert payload["results"][0]["title"] == "A1"


def test_search_ranks_relevant_first():
    import json

    from dsh.search import SearchResult

    p = _FakeProvider(
        "Toutiao",
        [
            SearchResult("cooking recipe history", "https://a/1", "general background"),
            SearchResult("tomato market price this week", "https://a/2", "fresh report"),
        ],
    )
    tool = _tool_with([p])
    payload = json.loads(tool.run("tomato market price").content)
    titles = [item["title"] for item in payload["results"]]
    assert titles[0] == "tomato market price this week"


def test_search_zero_relevant_sinks_to_end():
    import json

    from dsh.search import SearchResult

    p = _FakeProvider(
        "Toutiao",
        [
            SearchResult("weather forecast tomorrow", "https://a/1", "unrelated"),
            SearchResult("tomato market price report", "https://a/2", "fresh market"),
        ],
    )
    tool = _tool_with([p])
    payload = json.loads(tool.run("tomato market price").content)
    titles = [item["title"] for item in payload["results"]]
    assert titles[0] == "tomato market price report"
    assert titles[-1] == "weather forecast tomorrow"


def test_search_snippet_is_truncated():
    import json

    from dsh.search import SearchResult

    long_snippet = "摘" * 400
    p = _FakeProvider(
        "Toutiao",
        [SearchResult("标题", "https://a/1", long_snippet)],
    )
    tool = _tool_with([p])
    payload = json.loads(tool.run("标题").content)
    snippet = payload["results"][0]["snippet"]
    assert len(snippet) <= 181
    assert snippet.endswith("…")


def test_boilerplate_image_snippets_are_filtered():
    import json

    from dsh.search import SearchResult
    from dsh.tools.web_search import _is_boilerplate_snippet

    assert _is_boilerplate_snippet("3 3 5 9 9 查看全部56张图片")
    assert _is_boilerplate_snippet("查看此网页的中文翻译，请点击 翻译此页")
    # 含真实描述的摘要不能误杀。
    assert not _is_boilerplate_snippet(
        "2024年7月27日，北京中轴线列入世界遗产名录，编号1714。"
    )
    assert not _is_boilerplate_snippet("")

    p = _FakeProvider(
        "Toutiao",
        [
            SearchResult("图片聚合页", "https://img/1", "1 2 3 查看全部88张图片"),
            SearchResult("真实新闻", "https://news/2", "该项目于2024年列入名录。"),
        ],
    )
    tool = _tool_with([p])
    payload = json.loads(tool.run("中轴线").content)
    urls = [item["url"] for item in payload["results"]]
    assert "https://img/1" not in urls
    assert "https://news/2" in urls

