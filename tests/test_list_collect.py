from datetime import date, timedelta
from types import SimpleNamespace

import pytest

from dsh.tools.list_collect import (
    CollectListTool,
    ListCollectError,
    parse_keywords,
    parse_window_date,
)

BASE = "https://example.edu.cn/cs/list.htm"


def _iso(k: int) -> str:
    return (date(2024, 9, 30) - timedelta(days=3 * k)).isoformat()


def _page_html(page: int, total_pages: int, *, pinned: bool = False) -> str:
    start = (page - 1) * 5
    items = []
    if pinned and page <= 2:
        items.append(
            '<li><a href="/cs/pinned.htm">置顶通知（两页重复）</a>'
            "<span>2024-09-30</span></li>"
        )
    for i in range(5):
        k = start + i
        title = f"通知 k{k}" + (" 本科生活动" if k % 2 == 0 else " 其他")
        items.append(
            f'<li><a href="/cs/n{k}.htm">{title}</a>'
            f"<span>{_iso(k)}</span></li>"
        )
    next_link = (
        f'<a href="list{page + 1}.htm">下一页</a>'
        if page < total_pages
        else ""
    )
    return f"<html><body><ul>{''.join(items)}</ul><nav>{next_link}</nav></body></html>"


def _page_num(url: str) -> int:
    name = url.rsplit("/", 1)[-1]
    if name in {"list.htm", ""}:
        return 1
    digits = "".join(ch for ch in name if ch.isdigit())
    return int(digits) if digits else 1


def _make_fetcher(total_pages: int, *, fail_after: int | None = None,
                  cycle: bool = False, empty_first: bool = False):
    requested: list[str] = []

    def fetch(url: str):
        requested.append(url)
        if fail_after is not None and len(requested) > fail_after:
            raise ListCollectError("HTTP 502")
        p = _page_num(url)
        if empty_first and p == 1:
            return url, '<html><div id="app"></div><a href="list2.htm">下一页</a>', 200
        if cycle:
            html = _page_html(1, total_pages)
            # 让所有页的下一页都指回第一页，制造循环。
            html = html.replace("list2.htm", BASE)
            return url, html, 200
        return url, _page_html(p, total_pages), 200

    return fetch, requested


def _tool(fetcher, **kw):
    config = SimpleNamespace(allow_private_network=True, fetch_timeout=2.0)
    kw.setdefault("budget_seconds", 10)
    return CollectListTool(config=config, fetcher=fetcher, **kw)


def test_date_window_stops_after_crossing_lower_bound():
    fetcher, requested = _make_fetcher(12)
    tool = _tool(fetcher)
    result = tool.run(BASE, date_from="2024-08-01", date_to="2024-09-30")
    assert result.ok
    # k=0..20 落在窗口（8-01 至 9-30），共 21 条；第 6 页整体早于下界后停止。
    assert "窗口内条目数：21 条" in result.content
    assert "完整" in result.content
    assert "早于起始日期" in result.content
    assert len(requested) == 6


def test_title_keyword_match_count():
    fetcher, _ = _make_fetcher(12)
    tool = _tool(fetcher)
    result = tool.run(
        BASE, date_from="2024-08-01", date_to="2024-09-30",
        title_include="本科生",
    )
    assert result.ok
    # k 偶数 0,2,...,20 共 11 条标题含“本科生”。
    assert "命中：11 条" in result.content
    assert "窗口内条目总数：21" in result.content


def test_title_exclude_filters_matches():
    fetcher, _ = _make_fetcher(12)
    tool = _tool(fetcher)
    result = tool.run(
        BASE, date_from="2024-08-01", date_to="2024-09-30",
        title_exclude="本科生",
    )
    assert result.ok
    # 21 条中排除 11 条含“本科生”的偶数项，剩 10 条。
    assert "命中：10 条" in result.content
    assert "排除「本科生」" in result.content


def test_complete_result_guides_immediate_answer():
    fetcher, _ = _make_fetcher(12)
    tool = _tool(fetcher)
    result = tool.run(
        BASE, date_from="2024-08-01", date_to="2024-09-30"
    )
    assert result.ok
    assert "时间窗已完整覆盖" in result.content
    assert "不要再用 web_fetch 重复打开这些分页" in result.content


def test_small_soft_limit_auto_extends_to_date_bound():
    fetcher, requested = _make_fetcher(12)
    tool = _tool(fetcher)
    result = tool.run(
        BASE, date_from="2024-08-01", date_to="2024-09-30", max_pages=2
    )
    assert result.ok
    # 软页数 2 在日期窗内被自动放宽，实际翻到越过下界的第 6 页并完整停止。
    assert "时间窗已完整覆盖" in result.content
    assert len(requested) == 6


def test_hard_page_cap_still_incomplete_with_resume_link():
    fetcher, requested = _make_fetcher(200)
    tool = _tool(fetcher, max_pages=2, hard_pages=3)
    result = tool.run(BASE, date_from="2000-01-01")
    assert result.ok
    assert "不完整" in result.content
    assert "最大翻页数" in result.content
    assert "list4.htm" in result.content
    assert len(requested) == 3


def test_max_pages_is_incomplete_with_resume_link():
    fetcher, requested = _make_fetcher(10)
    tool = _tool(fetcher, max_pages=2)
    result = tool.run(BASE)
    assert result.ok
    assert "不完整" in result.content
    assert "最大翻页数" in result.content
    assert "list3.htm" in result.content
    assert len(requested) == 2


def test_js_shell_first_page_suggests_browser():
    fetcher, _ = _make_fetcher(3, empty_first=True)
    tool = _tool(fetcher)
    result = tool.run(BASE)
    assert not result.ok
    assert "browser_fetch" in result.content


def test_pagination_cycle_stops_without_infinite_loop():
    fetcher, requested = _make_fetcher(5, cycle=True)
    tool = _tool(fetcher, max_pages=10)
    result = tool.run(BASE)
    assert result.ok
    assert "循环" in result.content
    assert len(requested) <= 3


def test_first_page_fetch_error_returns_failure():
    def boom(url):
        raise ListCollectError("connection refused")

    tool = _tool(boom)
    result = tool.run(BASE)
    assert not result.ok
    assert "抓取失败" in result.content


def test_duplicate_items_across_pages_deduped():
    fetcher, _ = _make_fetcher(2)
    # 让前两页共享一个置顶 URL。
    def fetch(url):
        p = _page_num(url)
        return url, _page_html(p, 2, pinned=True), 200

    tool = _tool(fetch)
    result = tool.run(BASE)
    assert result.ok
    # 两页各 5 条 + 同一置顶，去重后 11 个唯一日期标题链接。
    assert "窗口内条目数：11 条" in result.content


def test_zero_budget_marks_incomplete():
    fetcher, requested = _make_fetcher(5)
    tool = _tool(fetcher, budget_seconds=0.0)
    result = tool.run(BASE)
    assert result.ok
    assert "不完整" in result.content
    assert "时间预算" in result.content
    assert requested == []


def test_invalid_dates_and_order_rejected():
    fetcher, _ = _make_fetcher(2)
    tool = _tool(fetcher)
    assert not tool.run(BASE, date_from="8月1日").ok
    assert not tool.run(BASE, date_from="2024-09-30", date_to="2024-08-01").ok


def test_private_url_blocked():
    config = SimpleNamespace(allow_private_network=False, fetch_timeout=2.0)
    tool = CollectListTool(config=config, fetcher=lambda u: (u, "", 200))
    result = tool.run("http://127.0.0.1:8080/list")
    assert not result.ok
    assert "非公网" in result.content or "本机" in result.content


def test_parse_helpers():
    assert parse_window_date("2024/8/1") == "2024-08-01"
    assert parse_window_date(None) is None
    with pytest.raises(ValueError):
        parse_window_date("2024-13-01")
    assert parse_keywords("本科生, 教务、通知；abc") == ["本科生", "教务", "通知", "abc"]
