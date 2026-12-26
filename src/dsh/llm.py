"""把 OpenAI 兼容接口的返回值转换成 Agent 内部使用的数据结构。

Agent 只依赖 ChatModel 协议，便于在测试中替换成假模型。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import Config

# DeepSeek 原生工具调用标记（DSML）。兼容层不稳定时，模型会把工具调用以这种
# 文本标记写在 content 里，而不是标准 tool_calls 字段，需要额外解析。
# 分隔竖线可能是单竖线 `｜DSML｜` 或双竖线 `｜｜DSML｜｜` 两种变体，都需兼容。
_DSML_INVOKE_RE = re.compile(
    r"<｜{1,2}DSML｜{1,2}\s*invoke\s+name=\"([^\"]+)\"[^>]*>(.*?)</｜{1,2}DSML｜{1,2}\s*invoke>",
    re.DOTALL,
)
_DSML_PARAM_RE = re.compile(
    r"<｜{1,2}DSML｜{1,2}\s*parameter\s+name=\"([^\"]+)\"[^>]*>(.*?)</｜{1,2}DSML｜{1,2}\s*parameter>",
    re.DOTALL,
)


class LLMError(RuntimeError):
    """调用大模型失败。"""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class AssistantMessage:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)


def _extract_usage(response: Any) -> dict[str, int]:
    """从 OpenAI 兼容响应提取 token 用量（含推理模型的 reasoning_tokens）。"""
    usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    out: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = getattr(usage, key, None)
        if isinstance(value, (int, float)):
            out[key] = int(value)
    try:
        details = getattr(usage, "completion_tokens_details", None)
        reasoning = getattr(details, "reasoning_tokens", None)
        if isinstance(reasoning, (int, float)):
            out["reasoning_tokens"] = int(reasoning)
    except Exception:
        pass
    return out


def _parse_dsml_calls(content: str) -> list[ToolCall]:
    """把 content 里的 DSML 文本工具调用解析成 ToolCall 列表。"""
    calls: list[ToolCall] = []
    for i, match in enumerate(_DSML_INVOKE_RE.finditer(content or "")):
        name = match.group(1).strip()
        body = match.group(2)
        params: dict[str, Any] = {}
        for pm in _DSML_PARAM_RE.finditer(body):
            params[pm.group(1).strip()] = pm.group(2).strip()
        calls.append(
            ToolCall(
                id=f"dsml_{i}",
                name=name,
                arguments=json.dumps(params, ensure_ascii=False),
            )
        )
    return calls


class ChatModel(Protocol):
    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout: float | None = None,
    ) -> AssistantMessage: ...


class OpenAIChatModel:
    """DeepSeek / OpenAI / 其他 OpenAI 兼容服务的统一适配器。"""

    def __init__(self, config: Config) -> None:
        self._model = config.model
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - 正常安装后不会触发
            raise LLMError("缺少 openai 依赖，请先执行 pip install -e .") from exc
        # 关闭 SDK 内部重试：否则 SDK 默认重试 2 次，会与外层重试、调用级超时
        # 相乘，单次卡住可能耗掉上百秒并触发 runner 强杀。重试由本模块统一控制。
        self._client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.request_timeout,
            max_retries=0,
        )

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout: float | None = None,
    ) -> AssistantMessage:
        try:
            response = complete_with_retry(
                self._client, messages, tools, self._model, timeout=timeout
            )
        except LLMError:
            raise
        except Exception as exc:
            raise LLMError(_friendly_error(exc)) from exc

        if not response.choices:
            raise LLMError("模型服务返回了空结果，请稍后再试。")
        message = response.choices[0].message
        calls = [
            ToolCall(
                id=call.id,
                name=call.function.name,
                arguments=call.function.arguments or "{}",
            )
            for call in (message.tool_calls or [])
        ]
        if not calls:
            calls = _parse_dsml_calls(message.content or "")
        text = "" if calls else (message.content or "")
        return AssistantMessage(
            content=text, tool_calls=calls, usage=_extract_usage(response)
        )


def _is_retryable(exc: Exception) -> bool:
    """连接/超时/服务端 5xx 属于偶发抖动，可重试一次；4xx 鉴权、限流、参数错误不重试。"""
    try:
        import openai
    except ImportError:
        return False
    timeout_err = getattr(openai, "APITimeoutError", ())
    if isinstance(exc, (openai.APIConnectionError, timeout_err)):
        return True
    if isinstance(exc, openai.APIStatusError) and exc.status_code in {500, 502, 503, 504}:
        return True
    return False


def _is_timeout_error(exc: Exception) -> bool:
    """读/连接超时：已经耗满一次 timeout，再重试会让单题耗时翻倍。"""
    try:
        import openai
    except ImportError:
        return False
    return isinstance(exc, openai.APITimeoutError)


def complete_with_retry(
    client,
    messages,
    tools,
    model,
    timeout: float | None = None,
    sleep=time.sleep,
):
    """对快速偶发错误重试一次；超时类错误不重试，避免突破单题时间盒。"""
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            create_kwargs: dict[str, Any] = dict(
                model=model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=0.3,
            )
            if timeout is not None and timeout > 0:
                # 调用级超时覆盖 client 默认值，由 Agent 按剩余预算动态传入。
                create_kwargs["timeout"] = float(timeout)
            return client.chat.completions.create(**create_kwargs)
        except Exception as exc:
            last_exc = exc
            if (
                attempt == 0
                and _is_retryable(exc)
                and not _is_timeout_error(exc)
            ):
                sleep(1)
                continue
            raise LLMError(_friendly_error(exc)) from exc
    if last_exc is not None:
        raise LLMError(_friendly_error(last_exc)) from last_exc


def _friendly_error(exc: Exception) -> str:
    try:
        import openai
    except ImportError:  # pragma: no cover
        openai = None  # type: ignore[assignment]

    if openai is not None:
        if isinstance(exc, openai.AuthenticationError):
            return "API Key 无效或已过期（401），请检查 .env 中的 DSH_API_KEY。"
        if isinstance(exc, openai.RateLimitError):
            return "请求过于频繁或账户余额不足（429），请稍后再试。"
        if isinstance(exc, openai.APIConnectionError):
            return f"无法连接模型服务：{exc}"
        if isinstance(exc, openai.APIStatusError):
            return f"模型服务返回 HTTP {exc.status_code}：{exc}"
    return f"调用模型失败（{type(exc).__name__}）：{exc}"
