from __future__ import annotations

import json

import httpx
import openai
import pytest

from dsh.llm import (
    LLMError,
    ToolCall,
    _is_retryable,
    _parse_dsml_calls,
    complete_with_retry,
)


def test_parse_single_dsml_invoke():
    content = (
        "<｜DSML｜ calls>\n"
        '<｜DSML｜ invoke name="web_fetch">\n'
        '<｜DSML｜ parameter name="url" string="true">https://example.com/a</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>"
    )
    calls = _parse_dsml_calls(content)
    assert len(calls) == 1
    assert calls[0].name == "web_fetch"
    args = json.loads(calls[0].arguments)
    assert args == {"url": "https://example.com/a"}


def test_parse_multiple_dsml_invoke():
    content = (
        "<｜DSML｜ calls>\n"
        '<｜DSML｜ invoke name="web_fetch">\n'
        '<｜DSML｜ parameter name="max_chars" string="false">6000</｜DSML｜ parameter>\n'
        '<｜DSML｜ parameter name="url" string="true">https://a.com</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n"
        '<｜DSML｜ invoke name="web_fetch">\n'
        '<｜DSML｜ parameter name="url" string="true">https://b.com</｜DSML｜ parameter>\n'
        "</｜DSML｜ invoke>\n"
        "</｜DSML｜ calls>"
    )
    calls = _parse_dsml_calls(content)
    assert len(calls) == 2
    assert calls[0].name == "web_fetch"
    assert json.loads(calls[0].arguments) == {"max_chars": "6000", "url": "https://a.com"}
    assert json.loads(calls[1].arguments) == {"url": "https://b.com"}


def test_parse_double_pipe_dsml_invoke():
    content = (
        "<｜｜DSML｜｜ calls>\n"
        '<｜｜DSML｜｜ invoke name="web_fetch">\n'
        '<｜｜DSML｜｜ parameter name="url" string="true">'
        'https://x.cn</｜｜DSML｜｜ parameter>\n'
        "</｜｜DSML｜｜ invoke>\n"
        "</｜｜DSML｜｜ calls>"
    )
    calls = _parse_dsml_calls(content)
    assert len(calls) == 1
    assert calls[0].name == "web_fetch"
    assert json.loads(calls[0].arguments) == {"url": "https://x.cn"}


def test_parse_dsml_returns_empty_for_plain_text():
    assert _parse_dsml_calls("这是一段普通最终答案，没有工具调用。") == []
    assert _parse_dsml_calls("") == []


def test_toolcall_id_assigned():
    calls = _parse_dsml_calls(
        '<｜DSML｜ invoke name="web_search">'
        '<｜DSML｜ parameter name="query" string="true">x</｜DSML｜ parameter>'
        "</｜DSML｜ invoke>"
    )
    assert isinstance(calls[0], ToolCall)
    assert calls[0].id.startswith("dsml_")


def test_retryable_connection_error():
    req = httpx.Request("GET", "http://x")
    assert _is_retryable(openai.APIConnectionError(message="c", request=req)) is True


def test_retryable_5xx():
    req = httpx.Request("GET", "http://x")
    resp = httpx.Response(503, request=req)
    assert _is_retryable(openai.APIStatusError("s", response=resp, body=None)) is True


def test_non_retryable_4xx():
    req = httpx.Request("GET", "http://x")
    resp = httpx.Response(401, request=req)
    assert _is_retryable(openai.APIStatusError("s", response=resp, body=None)) is False


class _FakeCompletions:
    def __init__(self, exc=None, response=None):
        self.exc = exc
        self.response = response
        self.calls = 0
        self.timeouts = []

    def create(self, **kwargs):
        self.calls += 1
        self.timeouts.append(kwargs.get("timeout"))
        if self.exc is not None:
            raise self.exc
        return self.response


class _FakeClient:
    def __init__(self, completions):
        class _Chat:
            pass

        self.chat = _Chat()
        self.chat.completions = completions


def test_timeout_error_is_not_retried():
    req = httpx.Request("GET", "http://x")
    completions = _FakeCompletions(exc=openai.APITimeoutError(request=req))
    client = _FakeClient(completions)

    with pytest.raises(LLMError):
        complete_with_retry(client, [], [], "m", timeout=3.0, sleep=lambda _s: None)

    # 超时已耗满一次预算，不再外层重试，避免 timeout×重试 叠加。
    assert completions.calls == 1
    assert completions.timeouts == [3.0]


def test_fast_connection_error_retried_once():
    req = httpx.Request("GET", "http://x")
    completions = _FakeCompletions(
        exc=openai.APIConnectionError(message="c", request=req)
    )
    client = _FakeClient(completions)

    with pytest.raises(LLMError):
        complete_with_retry(client, [], [], "m", sleep=lambda _s: None)

    assert completions.calls == 2


def test_call_level_timeout_passed_to_create():
    completions = _FakeCompletions(response=object())
    client = _FakeClient(completions)

    result = complete_with_retry(client, [], [], "m", timeout=12.5)

    assert result is completions.response
    assert completions.timeouts == [12.5]
