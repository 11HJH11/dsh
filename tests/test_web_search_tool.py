from __future__ import annotations

from dsh.tools.web_search import (
    _diversify_domain,
    _is_weak_match,
    domain_limit,
)


def _item(url: str, title: str = "标题", snippet: str = "摘要") -> dict:
    return {"url": url, "title": title, "snippet": snippet}


def test_domain_quota_keeps_order_and_caps_same_host():
    items = [
        _item("https://a.com/1"),
        _item("https://www.a.com/2"),
        _item("https://a.com/3"),
        _item("https://b.com/1"),
    ]

    kept = _diversify_domain(items, 2)

    assert [it["url"] for it in kept] == [
        "https://a.com/1",
        "https://www.a.com/2",
        "https://b.com/1",
    ]


def test_domain_quota_zero_disables():
    items = [_item(f"https://a.com/{i}") for i in range(5)]
    assert len(_diversify_domain(items, 0)) == 5


def test_domain_limit_env(monkeypatch):
    monkeypatch.setenv("DSH_SEARCH_PER_DOMAIN", "4")
    assert domain_limit() == 4
    monkeypatch.setenv("DSH_SEARCH_PER_DOMAIN", "bad")
    assert domain_limit() == 2
    monkeypatch.setenv("DSH_SEARCH_PER_DOMAIN", "99")
    assert domain_limit() == 10


def test_weak_match_when_no_query_terms_hit():
    query = "卢禹锟"
    unrelated = [
        _item("https://baike.example/x", "卢姓起源", "卢姓是中文姓氏之一"),
        _item("https://dict.example/y", "卢字解释", "卢的读音和部首"),
    ]
    assert _is_weak_match(query, unrelated) is True


def test_strong_match_not_flagged():
    query = "卢禹锟"
    related = [
        _item("https://example.com/a", "卢禹锟是谁", "卢禹锟相关报道"),
    ]
    assert _is_weak_match(query, related) is False


def test_weak_match_when_only_one_common_term_hits():
    query = "Armitage Field China Lake 1975 bicentennial Navy pilot milestone"
    items = [
        _item(
            "https://www.kali.org/tools/armitage/",
            "armitage | Kali Linux Tools",
            "Armitage is a scriptable red team collaboration tool",
        )
    ]
    assert _is_weak_match(query, items) is True


def test_weak_match_empty_inputs():
    assert _is_weak_match("查询", []) is False
    assert _is_weak_match("", [_item("https://a.com")]) is False
