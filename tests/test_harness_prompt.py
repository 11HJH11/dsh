"""收口提示的通用策略约束（不绑定任何具体题目、账号或标准答案）。"""

from dsh.agent import _FINAL_NUDGE
from dsh.harness import HARNESS_SYSTEM_PROMPT


def test_final_nudge_puts_best_answer_first():
    # 有相关证据时，末次生成必须先给最佳答案，而不是以“无法获取”开场。
    assert "首句" in _FINAL_NUDGE
    assert "最可能" in _FINAL_NUDGE or "最佳归类" in _FINAL_NUDGE
    # 精确数值仍禁止估算，避免为了收口而编造数字。
    assert "不得估算" in _FINAL_NUDGE


def test_harness_prompt_normalizes_closed_category_answers():
    # 学历/学位等封闭类别优先输出标准层次词，在读、年级等状态退为补充。
    assert "标准类别词" in HARNESS_SYSTEM_PROMPT
    assert "本科/学士" in HARNESS_SYSTEM_PROMPT


def test_harness_prompt_allows_best_classification_when_ranking_blocked():
    # 能取到榜首原文时仍以榜首为准，不允许用主页标签替代。
    assert "榜首" in HARNESS_SYSTEM_PROMPT
    # 排序原文确实取不到时，不再强制只交“未获取”，允许基于权威证据最佳归类。
    assert "最强相关证据" in HARNESS_SYSTEM_PROMPT
    assert "最佳归类" in HARNESS_SYSTEM_PROMPT


def test_harness_prompt_guards_against_weak_search_and_invented_names():
    # 搜索只命中泛词/同名软件时不得当证据。
    assert "相关性弱" in HARNESS_SYSTEM_PROMPT
    # 域名、机构名、人名必须来自原文，禁止凭印象拼写。
    assert "专有名称" in HARNESS_SYSTEM_PROMPT
    assert "官网域名" in HARNESS_SYSTEM_PROMPT
    # “官方未公布”不能整表偷懒填写。
    assert "官方未公布" in HARNESS_SYSTEM_PROMPT
    # 长列表题要把已核实条目落盘，避免上下文压缩丢失。
    assert "notes.md" in HARNESS_SYSTEM_PROMPT
