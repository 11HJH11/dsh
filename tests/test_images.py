from __future__ import annotations

from dsh.images import extract_image_links, format_image_links


def test_resolves_relative_and_lazy_src():
    html = (
        '<html><body>'
        '<img src="/static/a.png" alt="榜单">'
        '<img data-src="https://cdn.example.com/large/b.jpg">'
        "</body></html>"
    )
    links = extract_image_links(html, "https://www.example.com/post/1")

    assert [item.url for item in links] == [
        "https://www.example.com/static/a.png",
        "https://cdn.example.com/large/b.jpg",
    ]
    assert links[0].alt == "榜单"


def test_filters_icons_avatars_and_tiny_images():
    html = (
        '<img src="https://x.com/assets/logo.png">'
        '<img src="https://x.com/avatar/123.jpg" width="40" height="40">'
        '<img src="https://x.com/content/chart.webp" width="800">'
    )
    links = extract_image_links(html, "https://x.com/page")

    assert len(links) == 1
    assert "chart.webp" in links[0].url


def test_deduplicates_and_respects_limit():
    html = "".join(
        f'<img src="https://cdn.example.com/p{i}.png">' for i in range(8)
    ) + '<img src="https://cdn.example.com/p0.png#frag">'
    links = extract_image_links(html, "https://cdn.example.com/", limit=3)

    assert len(links) == 3
    assert len({item.url for item in links}) == 3


def test_empty_and_data_uri_skipped():
    assert extract_image_links("", "https://x.com") == []
    html = '<img src="data:image/png;base64,AAAA">'
    assert extract_image_links(html, "https://x.com") == []


def test_format_block_mentions_image_qa():
    block = format_image_links(
        extract_image_links('<img src="https://x.com/a.png">', "https://x.com")
    )
    assert "image_qa" in block
    assert "https://x.com/a.png" in block
    assert format_image_links([]) == ""
