from __future__ import annotations

from dsh.pagelinks import (
    extract_page_links,
    format_page_links,
    max_page_links,
)

BASE = "https://www.example.edu.cn/cs/index.htm"


def test_resolves_links_and_skips_non_http():
    html = (
        '<a href="/cs/news/list.htm">通知</a>'
        '<a href="#main">锚点</a>'
        '<a href="javascript:void(0)">脚本</a>'
        '<a href="mailto:a@example.com">邮箱</a>'
    )
    links = extract_page_links(html, BASE)

    assert [link.url for link in links] == [
        "https://www.example.edu.cn/cs/news/list.htm"
    ]
    assert links[0].text == "通知"


def test_pager_and_section_rank_before_external():
    html = (
        '<a href="https://partner.example.org/ad">合作站点</a>'
        '<a href="/cs/intro">学院简介</a>'
        '<a href="/cs/notices">通知公告</a>'
        '<a href="/cs/notices?page=3">下一页</a>'
    )
    links = extract_page_links(html, BASE)
    urls = [link.url for link in links]

    assert urls[0] == "https://www.example.edu.cn/cs/notices?page=3"
    assert "notices" in urls[1]
    # 同站普通栏目仍排在外部链接之前。
    assert urls.index("https://www.example.edu.cn/cs/intro") < urls.index(
        "https://partner.example.org/ad"
    )


def test_subdomain_counts_as_same_site():
    html = '<a href="https://m.example.edu.cn/u/123">移动版主页</a>'
    links = extract_page_links(html, "https://www.example.edu.cn/page")

    assert len(links) == 1
    assert links[0].score >= 100


def test_deduplicates_and_keeps_longer_anchor_text():
    html = (
        '<a href="/news/list_2.htm">通知</a>'
        '<a href="/news/list_2.htm">通知公告列表</a>'
    )
    links = extract_page_links(html, BASE)

    assert len(links) == 1
    assert links[0].text == "通知公告列表"


def test_limit_and_empty():
    html = "".join(f'<a href="/n{i}">栏目{i}</a>' for i in range(20))
    assert len(extract_page_links(html, BASE, limit=5)) == 5
    assert extract_page_links("", BASE) == []
    assert extract_page_links(html, BASE, limit=0) == []


def test_env_disables_links(monkeypatch):
    monkeypatch.setenv("DSH_MAX_PAGE_LINKS", "0")
    assert max_page_links() == 0
    html = '<a href="/news">通知公告</a>'
    assert extract_page_links(html, BASE) == []


def test_format_block_mentions_real_urls():
    links = extract_page_links(
        '<a href="/news/list_2.htm">下一页</a>', BASE
    )
    block = format_page_links(links)

    assert "栏目/分页链接" in block
    assert "下一页" in block
    assert "https://www.example.edu.cn/news/list_2.htm" in block
    assert format_page_links([]) == ""
