from dsh.listextract import (
    extract_list_items,
    find_next_page,
    format_list_summary,
)

BASE = "https://example.edu.cn/cs/tzgg/list.htm"


def test_extracts_date_after_title_link():
    html = """
    <ul class="news">
      <li><a href="/cs/n1.htm">关于开展九月工作的通知</a><span>2024-09-30</span></li>
      <li><a href="/cs/n2.htm">八月底安排</a><span>2024/08/21</span></li>
    </ul>
    """
    items = extract_list_items(html, BASE)
    assert [i.date for i in items] == ["2024-09-30", "2024-08-21"]
    assert "九月工作" in items[0].title
    assert items[0].url == "https://example.edu.cn/cs/n1.htm"


def test_extracts_date_before_title_link():
    html = """
    <li><span>2024年8月3日</span> <a href="n3.htm">日期在前的通知</a></li>
    <li><span>2024.09.01</span> <a href="n4.htm">另一条</a></li>
    """
    items = extract_list_items(html, BASE)
    assert [i.date for i in items] == ["2024-08-03", "2024-09-01"]
    assert items[0].title == "日期在前的通知"


def test_invalid_dates_are_dropped():
    html = """
    <a href="/a">坏月份</a> 2024-13-40
    <a href="/b">正常</a> 2024-09-10
    <a href="/c">坏日期</a> 2024-02-31
    """
    items = extract_list_items(html, BASE)
    assert [i.date for i in items] == ["2024-09-10"]


def test_duplicate_title_date_url_deduped():
    li = '<li><a href="/n.htm">重复通知</a>2024-09-10</li>'
    items = extract_list_items(f"<ul>{li}{li}</ul>", BASE)
    assert len(items) == 1


def test_find_next_page_skips_prev_and_absolutizes():
    html = """
    <div class="pager">
      <a href="list35.psp">上一页</a>
      <a href="list33.psp">下一页</a>
    </div>
    """
    assert find_next_page(html, BASE) == "https://example.edu.cn/cs/tzgg/list33.psp"


def test_rel_next_is_accepted_without_text():
    html = '<a rel="next" href="?page=2">2</a>'
    assert find_next_page(html, BASE) == "https://example.edu.cn/cs/tzgg/list.htm?page=2"


def test_summary_empty_for_single_or_non_list_page():
    html = "<article><p>这是一篇正文，仅在末尾出现一个日期 2024-09-01。</p></article>"
    assert format_list_summary(html, BASE) == ""


def test_summary_lists_items_range_and_next_link():
    html = """
    <ul>
      <li><a href="/1">九月通知甲</a>2024-09-30</li>
      <li><a href="/2">八月通知乙</a>2024-08-02</li>
    </ul>
    <a href="list2.htm">下一页</a>
    """
    block = format_list_summary(html, BASE)
    assert "识别到 2 条" in block
    assert "2024-09-30 九月通知甲" in block
    assert "日期范围：2024-08-02 至 2024-09-30" in block
    assert "下一页真实链接：https://example.edu.cn/cs/tzgg/list2.htm" in block


def test_js_shell_with_pager_suggests_browser_render():
    html = """
    <div id="app"></div>
    <script>loadList(1)</script>
    <a href="list20.psp">下一页</a>
    """
    block = format_list_summary(html, BASE)
    assert "JavaScript" in block or "动态加载" in block
    assert "browser_fetch" in block
    assert "list20.psp" in block


def test_no_guessed_pager_without_direction_control():
    # 只有裸页码、没有“下一页”方向控件时不猜测下一页 URL。
    html = '<a href="list2.psp">2</a><a href="list3.psp">3</a>'
    assert find_next_page(html, BASE) is None
    assert format_list_summary(html, BASE) == ""


def test_date_from_url_path_when_visible_text_has_no_date():
    html = """
    <ul>
      <li><a href="/cs/2024/0930/12345.htm">九月末发布的通知标题甲</a></li>
      <li><a href="/cs/2024/08/21/678.htm">八月的另一条通知标题乙</a></li>
    </ul>
    """
    items = extract_list_items(html, BASE)
    assert [i.date for i in items] == ["2024-09-30", "2024-08-21"]
    assert "标题甲" in items[0].title
    assert items[0].url == "https://example.edu.cn/cs/2024/0930/12345.htm"


def test_date_from_compact_url_digits():
    html = '<a href="/info/20240915/abc.htm">一条只有紧凑数字日期路径的通知</a>'
    items = extract_list_items(html, BASE)
    assert len(items) == 1
    assert items[0].date == "2024-09-15"


def test_url_date_does_not_duplicate_visible_date_entry():
    html = (
        '<li><a href="/2024/0930/n.htm">同时带文本和路径日期的通知标题</a>'
        "<span>2024-09-30</span></li>"
    )
    items = extract_list_items(html, BASE)
    assert len(items) == 1
    assert items[0].date == "2024-09-30"


def test_url_date_skips_navigation_and_invalid_dates():
    html = """
    <a href="/2024/0930/list.htm">下一页</a>
    <a href="/2024/1340/x.htm">非法日期路径的文章标题足够长</a>
    <a href="/2024/0231/y.htm">不存在的二月三十一日标题也足够长</a>
    """
    assert extract_list_items(html, BASE) == []
