from __future__ import annotations

import time
from typing import Any

import pytest

from dsh.agent import (
    Agent,
    _split_images,
    _tool_note,
    _trim_tool_context,
    _user_message,
)
from dsh.llm import AssistantMessage, LLMError, ToolCall
from dsh.tools.base import FunctionTool, ToolRegistry, ToolResult


class EchoTool(FunctionTool):
    name = "echo"
    description = "回显输入"
    parameters = {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    }

    def __init__(self) -> None:
        self.calls = 0

    def run(self, text: str, **_: Any) -> ToolResult:
        self.calls += 1
        return ToolResult(True, f"echo:{text}", "已回显")


class FakeModel:
    def __init__(self, replies: list[AssistantMessage]) -> None:
        self._replies = list(replies)
        self.calls: list[list[dict[str, Any]]] = []
        self.timeouts: list[float | None] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout: float | None = None,
    ) -> AssistantMessage:
        self.calls.append(list(messages))
        self.timeouts.append(timeout)
        return self._replies.pop(0)


def test_executes_tool_then_answers():
    model = FakeModel(
        [
            AssistantMessage("", [ToolCall("call_1", "echo", '{"text": "你好"}')]),
            AssistantMessage("最终回答", []),
        ]
    )
    events = []
    agent = Agent(model, ToolRegistry([EchoTool()]), max_steps=4)

    answer = agent.run("测试", on_event=events.append)

    assert answer == "最终回答"
    assert [event.kind for event in events] == ["tool_call", "tool_result"]
    assert events[0].tool_name == "echo"
    assert any(
        message.get("role") == "tool"
        and message.get("tool_call_id") == "call_1"
        and message.get("content") == "echo:你好"
        for message in agent.messages
    )
    assert agent.messages[-1] == {"role": "assistant", "content": "最终回答"}


def test_invalid_arguments_become_tool_error():
    model = FakeModel(
        [
            AssistantMessage("", [ToolCall("call_1", "echo", '{"wrong": 1}')]),
            AssistantMessage("我会调整参数。", []),
        ]
    )
    agent = Agent(model, ToolRegistry([EchoTool()]), max_steps=4)

    assert agent.run("测试") == "我会调整参数。"
    tool_message = next(m for m in agent.messages if m.get("role") == "tool")
    assert "参数不匹配" in tool_message["content"]


def test_unknown_tool_becomes_tool_error():
    model = FakeModel(
        [
            AssistantMessage("", [ToolCall("call_1", "missing", "{}")]),
            AssistantMessage("工具不存在。", []),
        ]
    )
    agent = Agent(model, ToolRegistry([EchoTool()]), max_steps=4)

    agent.run("测试")
    tool_message = next(m for m in agent.messages if m.get("role") == "tool")
    assert "不存在名为 missing 的工具" in tool_message["content"]


def test_stops_at_max_steps():
    replies = [
        AssistantMessage("", [ToolCall(f"call_{i}", "echo", '{"text": "x"}')])
        for i in range(2)
    ]
    replies.append(AssistantMessage("收敛后的最终答案", []))
    model = FakeModel(replies)
    agent = Agent(model, ToolRegistry([EchoTool()]), max_steps=2)

    answer = agent.run("循环")

    assert answer == "收敛后的最终答案"
    assert len(model.calls) == 3


def test_rolls_back_on_llm_error():
    class FailingModel:
        def complete(self, messages, tools, timeout=None):
            raise LLMError("boom")

    agent = Agent(FailingModel(), ToolRegistry([EchoTool()]))
    with pytest.raises(LLMError, match="boom"):
        agent.run("你好")
    assert len(agent.messages) == 1
    assert agent.messages[0]["role"] == "system"


class FailingTool(FunctionTool):
    name = "fail"
    description = "总是失败"
    parameters = {"type": "object", "properties": {"x": {"type": "string"}}, "required": []}

    def __init__(self) -> None:
        self.calls = 0

    def run(self, **_: Any) -> ToolResult:
        self.calls += 1
        return ToolResult(False, "错误：目标网页不可达", "失败")


def test_early_exit_after_streak_of_failures():
    replies = [
        AssistantMessage("", [ToolCall(f"c{i}", "fail", "{}")]) for i in range(3)
    ]
    replies.append(AssistantMessage("基于现有信息的兜底答案", []))
    model = FakeModel(replies)
    failing = FailingTool()
    agent = Agent(model, ToolRegistry([failing]), max_steps=8)

    answer = agent.run("测试")

    # 连续 3 次失败后停止换源，不再发起第 4 次带工具的轮次，
    # 直接走不带工具的最终收敛；模型总调用 = 3 轮工具 + 1 次兜底。
    assert failing.calls == 3
    assert len(model.calls) == 4
    assert answer == "基于现有信息的兜底答案"


def test_time_budget_reserve_skips_tools_but_still_answers():
    # 检索预算为 0（总预算全部留给作答）：不应发起任何工具调用，直接收敛。
    model = FakeModel([AssistantMessage("时间内的最终答案", [])])
    events = []
    agent = Agent(
        model,
        ToolRegistry([EchoTool()]),
        max_steps=8,
        max_seconds=45.0,
        answer_reserve_seconds=45.0,
    )

    answer = agent.run("测试", on_event=events.append)

    assert answer == "时间内的最终答案"
    assert not [e for e in events if e.kind == "tool_call"]
    assert len(model.calls) == 1


def test_local_fallback_uses_last_valid_tool_snippet():
    agent = Agent(FakeModel([]), ToolRegistry([EchoTool()]))
    agent.messages.append(
        {"role": "tool", "tool_call_id": "c1", "content": "错误：打不开"}
    )
    agent.messages.append(
        {"role": "tool", "tool_call_id": "c2", "content": "北京中轴线于 2024 年列入。"}
    )
    text = agent._local_fallback()
    assert "2024" in text

    agent2 = Agent(FakeModel([]), ToolRegistry([EchoTool()]))
    agent2.messages.append(
        {"role": "tool", "tool_call_id": "c1", "content": "错误：失败"}
    )
    assert "未能确认" in agent2._local_fallback()


def test_local_fallback_flattens_search_json():
    import json

    payload = json.dumps(
        {
            "query": "q",
            "sources": ["Bing 1 条"],
            "results": [
                {"title": "标题甲", "snippet": "关键摘要甲", "url": "https://a"},
                {"title": "标题乙", "snippet": "摘要乙", "url": "https://b"},
            ],
        },
        ensure_ascii=False,
    )
    agent = Agent(FakeModel([]), ToolRegistry([EchoTool()]))
    agent.messages.append({"role": "tool", "tool_call_id": "c1", "content": payload})
    text = agent._local_fallback()
    assert "标题甲" in text and "关键摘要甲" in text
    assert '"sources"' not in text
    assert '"query"' not in text


def test_local_fallback_skips_budget_and_limit_notes():
    agent = Agent(FakeModel([]), ToolRegistry([EchoTool()]))
    agent.messages.append(
        {"role": "tool", "tool_call_id": "c1", "content": "北京中轴线于 2024 年列入世界遗产。"}
    )
    agent.messages.append(
        {
            "role": "tool",
            "tool_call_id": "c2",
            "content": _tool_note("已达到本题检索时间预算，未执行该调用，请直接作答。"),
        }
    )
    agent.messages.append(
        {
            "role": "tool",
            "tool_call_id": "c3",
            "content": _tool_note("web_search 在本题已达 6 次上限，不要再搜索。"),
        }
    )

    text = agent._local_fallback()

    assert "2024" in text
    assert "未执行该调用" not in text
    assert "调用上限" not in text


def test_local_fallback_skips_legacy_budget_note_without_prefix():
    agent = Agent(FakeModel([]), ToolRegistry([EchoTool()]))
    agent.messages.append(
        {
            "role": "tool",
            "tool_call_id": "c1",
            "content": "已达到本题检索时间预算，未执行该调用，请基于已有信息直接作答。",
        }
    )

    assert "未能确认" in agent._local_fallback()


def test_final_answer_failure_falls_back_to_real_evidence_only():
    class AlwaysFailingModel:
        def complete(self, messages, tools, timeout=None):
            raise LLMError("timed out")

    agent = Agent(AlwaysFailingModel(), ToolRegistry([EchoTool()]))
    agent.messages.append(
        {"role": "tool", "tool_call_id": "c1", "content": "上市开支为 5,733 千美元。"}
    )
    agent.messages.append(
        {
            "role": "tool",
            "tool_call_id": "c2",
            "content": _tool_note("已达到本题检索时间预算，未执行该调用。"),
        }
    )

    answer = agent._final_answer()

    assert "5,733" in answer
    assert "未执行该调用" not in answer


def test_final_answer_retries_once_on_empty_content():
    # 第一次收敛返回空 content（推理模型偶发），第二次给出答案。
    model = FakeModel(
        [
            AssistantMessage("", []),
            AssistantMessage("重试后的结论", []),
        ]
    )
    agent = Agent(model, ToolRegistry([EchoTool()]))
    agent.messages.append({"role": "tool", "tool_call_id": "c1", "content": "一些证据"})

    answer = agent._final_answer()

    assert answer == "重试后的结论"
    assert len(model.calls) == 2


def test_tool_call_limit_is_enforced_with_placeholder():
    echo = EchoTool()
    model = FakeModel(
        [
            AssistantMessage(
                "",
                [
                    ToolCall("c1", "echo", '{"text": "a"}'),
                    ToolCall("c2", "echo", '{"text": "b"}'),
                    ToolCall("c3", "echo", '{"text": "c"}'),
                ],
            ),
            AssistantMessage("最终答案", []),
        ]
    )
    agent = Agent(
        model,
        ToolRegistry([echo]),
        max_steps=4,
        tool_call_limits={"echo": 2},
    )

    agent.run("测试")

    assert echo.calls == 2
    tool_messages = [m for m in agent.messages if m.get("role") == "tool"]
    assert len(tool_messages) == 3
    assert "调用上限" in tool_messages[2]["content"]
    assert tool_messages[2]["tool_call_id"] == "c3"


def test_capped_search_still_allows_fetch_next_turn():
    search = EchoTool()
    search.name = "web_search"
    fetch = EchoTool()
    fetch.name = "web_fetch"
    model = FakeModel(
        [
            AssistantMessage(
                "",
                [ToolCall(f"s{i}", "web_search", '{"text": "q"}') for i in range(5)],
            ),
            AssistantMessage(
                "",
                [ToolCall("f1", "web_fetch", '{"text": "https://x"}')],
            ),
            AssistantMessage("最终答案", []),
        ]
    )
    agent = Agent(
        model,
        ToolRegistry([search, fetch]),
        max_steps=6,
        tool_call_limits={"web_search": 1, "web_fetch": 6},
    )

    answer = agent.run("测试")

    assert search.calls == 1  # 其余 4 次搜索被封顶，未真正执行
    assert fetch.calls == 1  # 封顶不计入失败早退，下一轮抓取照常进行
    assert answer == "最终答案"
    tool_contents = [m["content"] for m in agent.messages if m.get("role") == "tool"]
    assert "echo:https://x" in tool_contents  # 抓取真实执行并回填
    assert any("可调用 web_fetch" in c for c in tool_contents)  # 封顶文案引导转抓取


def test_usage_is_accumulated():
    model = FakeModel(
        [
            AssistantMessage(
                "",
                [ToolCall("c1", "echo", '{"text": "a"}')],
                usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
            ),
            AssistantMessage(
                "答案",
                [],
                usage={"prompt_tokens": 130, "completion_tokens": 10, "total_tokens": 140},
            ),
        ]
    )
    agent = Agent(model, ToolRegistry([EchoTool()]), max_steps=4)

    agent.run("测试")

    assert agent.usage["prompt_tokens"] == 230
    assert agent.usage["completion_tokens"] == 30
    assert agent.usage["total_tokens"] == 260


def test_reset_keeps_system_prompt():
    agent = Agent(FakeModel([]), ToolRegistry([EchoTool()]))
    agent.messages.append({"role": "user", "content": "旧消息"})
    agent.reset()
    assert len(agent.messages) == 1
    assert agent.messages[0]["role"] == "system"


def test_trim_folds_old_tool_results():
    messages = [
        {"role": "system", "content": "s"},
        {"role": "tool", "tool_call_id": "c1", "content": "A" * 500},
        {"role": "tool", "tool_call_id": "c2", "content": "B" * 500},
        {"role": "tool", "tool_call_id": "c3", "content": "C" * 500},
    ]

    _trim_tool_context(messages, limit=700, keep_last=1, head_chars=100)

    tool = [m for m in messages if m["role"] == "tool"]
    assert tool[-1]["content"] == "C" * 500  # 最近一条完整保留
    assert "已折叠" in tool[0]["content"]
    assert "已折叠" in tool[1]["content"]
    assert tool[0]["tool_call_id"] == "c1"  # 配对结构不变
    assert sum(len(m["content"]) for m in tool) <= 800


def test_trim_keeps_small_context_untouched():
    messages = [
        {"role": "tool", "tool_call_id": "c1", "content": "短结果"},
    ]
    _trim_tool_context(messages, limit=1000)
    assert messages[0]["content"] == "短结果"


def test_split_images_extracts_urls_and_strips_markdown():
    text = "看下图。\n![附件 1](https://x/a.png)\n再数骰子。"
    cleaned, urls = _split_images(text)
    assert urls == ["https://x/a.png"]
    assert "![" not in cleaned
    assert "看下图" in cleaned
    assert "再数骰子" in cleaned


def test_user_message_plain_text_stays_string():
    msg = _user_message("普通文字题，没有图片")
    assert msg["role"] == "user"
    assert msg["content"] == "普通文字题，没有图片"


def test_user_message_multimodal_has_image_block():
    prompt = "数骰子\n![附件 1](https://x/a.png)"
    msg = _user_message(prompt)
    assert msg["role"] == "user"
    blocks = msg["content"]
    assert blocks[0] == {"type": "text", "text": "数骰子"}
    assert blocks[1] == {"type": "image_url", "image_url": {"url": "https://x/a.png"}}


class _FlakyAfterToolModel:
    """第一次返回工具调用，之后（含收敛阶段）一律超时。"""

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages, tools, timeout=None):
        self.calls += 1
        if self.calls == 1:
            return AssistantMessage(
                "", [ToolCall("c1", "echo", '{"text": "已抓取证据文本"}')]
            )
        raise LLMError("Request timed out.")


def test_model_timeout_after_tool_keeps_evidence_fallback():
    model = _FlakyAfterToolModel()
    agent = Agent(model, ToolRegistry([EchoTool()]), max_steps=4)

    answer = agent.run("测试")

    # 检索后段超时不回滚整轮，本地兜底仍带上已抓到的证据。
    assert "已抓取证据文本" in answer
    assert any(message.get("role") == "tool" for message in agent.messages)


def test_final_skips_model_when_exit_reserve_exhausted():
    # 总预算为 0：连一次最小模型调用都不够，直接本地兜底，且不调用模型。
    model = FakeModel([])
    agent = Agent(
        model,
        ToolRegistry([EchoTool()]),
        max_seconds=0.0,
        answer_reserve_seconds=0.0,
    )

    answer = agent.run("测试")

    assert "未能确认" in answer
    assert model.calls == []


def test_final_nudge_contains_one_shot_self_check():
    model = FakeModel([AssistantMessage("最终答案", [])])
    agent = Agent(model, ToolRegistry([EchoTool()]))
    agent.messages.append({"role": "tool", "tool_call_id": "c1", "content": "一些证据"})

    agent._final_answer()

    nudge = model.calls[0][-1]["content"]
    assert "对象" in nudge
    assert "口径" in nudge
    assert "首句" in nudge


class SlowTool(FunctionTool):
    name = "slow"
    description = "慢工具"
    parameters = {"type": "object", "properties": {}, "required": []}

    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.calls = 0

    def run(self, **_: Any) -> ToolResult:
        self.calls += 1
        time.sleep(self.delay)
        return ToolResult(True, "迟到的结果", "完成")


def test_slow_tool_is_cut_at_search_deadline(monkeypatch):
    # 工具耗时超过检索剩余时间时，到截止线立即放弃，把收尾作答时间保住。
    import dsh.agent as agent_mod

    monkeypatch.setattr(agent_mod, "_MIN_TOOL_SECONDS", 0.4)
    monkeypatch.setattr(agent_mod, "_MIN_MODEL_CALL_SECONDS", 0.2)
    monkeypatch.setattr(agent_mod, "_EXIT_RESERVE_SECONDS", 0.2)
    monkeypatch.setattr(agent_mod, "_MIN_FINAL_SECONDS", 0.5)

    slow = SlowTool(3.0)
    model = FakeModel(
        [
            AssistantMessage("", [ToolCall("c1", "slow", "{}")]),
            AssistantMessage("收尾答案", []),
        ]
    )
    agent = Agent(
        model,
        ToolRegistry([slow]),
        max_steps=4,
        max_seconds=2.0,
        answer_reserve_seconds=1.2,
    )

    started = time.monotonic()
    answer = agent.run("测试")
    elapsed = time.monotonic() - started

    assert answer == "收尾答案"
    assert len(model.calls) == 2
    assert model.timeouts[-1] is not None and model.timeouts[-1] > 0
    assert elapsed < 2.0  # 没有被慢工具拖到截止线之后
    tool_msg = next(m for m in agent.messages if m.get("role") == "tool")
    assert "执行超时" in tool_msg["content"]


def test_tool_skipped_when_remaining_below_minimum():
    # 剩余时间不足一次最小工具耗时：不启动工具，直接记占位提示并收敛。
    slow = SlowTool(0.01)
    model = FakeModel([AssistantMessage("收尾答案", [])])
    agent = Agent(
        model,
        ToolRegistry([slow]),
        max_steps=4,
        max_seconds=3.0,
        answer_reserve_seconds=2.5,
    )
    agent.messages.append(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "slow", "arguments": "{}"},
                }
            ],
        }
    )

    timeout = agent._tool_call_timeout(agent._search_deadline())

    assert timeout is None
    assert slow.calls == 0


def test_final_call_timeout_uses_full_remaining_budget():
    # 收尾作答用满硬退出前的剩余时间，不被 request_timeout（20s）或 45s 预留上限掐断。
    agent = Agent(
        FakeModel([]),
        ToolRegistry([EchoTool()]),
        max_seconds=150.0,
        answer_reserve_seconds=45.0,
        request_timeout=20.0,
    )
    timeout = agent._final_call_timeout()
    assert timeout is not None
    assert timeout > 100.0

    # 检索用满截止线后（约 105s）进入收尾：仍能拿到约 36s 作答时间。
    agent._start = time.monotonic() - 105.0
    later = agent._final_call_timeout()
    assert later is not None
    assert 30.0 < later < 40.0


def test_search_call_timeout_uses_deadline_not_request_timeout():
    model = FakeModel([AssistantMessage("答案", [])])
    agent = Agent(
        model,
        ToolRegistry([EchoTool()]),
        max_seconds=150.0,
        answer_reserve_seconds=45.0,
        request_timeout=9.0,
    )

    agent.run("测试")

    # 有总预算时允许用满到模型截止线（约 112s = 150 - 8 退出 - 30 收尾下限），
    # 既不被 9s 掐断，也不会挤掉收尾作答的下限时间。
    assert model.timeouts[0] is not None
    assert 105.0 < model.timeouts[0] <= 112.0

    # 没有总预算时才退回 request_timeout。
    agent2 = Agent(model, ToolRegistry([EchoTool()]), request_timeout=9.0)
    assert agent2._search_call_timeout(None) == 9.0
