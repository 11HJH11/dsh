"""最小 Agent 循环：模型 → 工具 → 模型 → …… → 最终回答。"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .llm import AssistantMessage, ChatModel, LLMError
from .tools.base import ToolRegistry, ToolResult

SYSTEM_PROMPT = """你是 dsh，一个运行在命令行里的最小形态 Agent。

你拥有两个工具：
- web_search：搜索互联网，得到标题、链接和摘要；
- web_fetch：抓取网页并提取正文。

工作原则：
1. 遇到实时信息、事实核查、你不确定或无法凭记忆回答的问题，先搜索再作答。
2. 搜索结果不够时，主动打开高相关链接阅读全文；可以多次调用工具。
3. 引用网页信息时给出 Markdown 链接，不要编造来源。
4. 工具失败时如实说明，并尝试更换搜索词或来源。
5. 用用户使用的语言回答，简洁、直接、有条理。"""

# 连续多少次工具调用拿不到有效结果就提前收敛作答，避免在不可达来源上空转跑满限时。
_BAD_STREAK_LIMIT = 3
# 剩余时间不足以完成一次最小模型调用时，不再发起请求，直接本地兜底。
_MIN_MODEL_CALL_SECONDS = 6.0
# 检索截止线前剩余不足该值时不启动新工具（网络请求可能耗时十几秒），
# 否则工具会越过截止线、把收尾模型调用的时间挤光。
_MIN_TOOL_SECONDS = 8.0
# 已发出的检索阶段模型调用至少为最终作答保留的时间：请求被客户端提前掐断
# 可能让平台侧该次用量无法结算（409），所以宁可让它跑完也不在截止线硬切。
_MIN_FINAL_SECONDS = 30.0
# 为打印结果、写归档与进程退出预留的时间（秒），模型调用不得用满总预算。
_EXIT_RESERVE_SECONDS = 8.0

# 检索阶段结束后追加的收敛指令：强制模型基于已有信息直接作答，避免空回复或继续要工具。
# 最后一次生成时让模型在同一条回复内完成口径自检，不额外增加往返调用与超时风险。
_FINAL_NUDGE = (
    "检索到此为止，不要再调用工具。请仅依据以上信息给出最终答案，输出前自行核对一遍：\n"
    "1. 对象：答案主体是否就是题目问的人/账号/机构/条目；\n"
    "2. 口径：截止日期、时间区间、计数范围、单位、币种、排序依据和输出格式是否与题目一致；\n"
    "3. 形态：首句直接给题目要的值（数值/名称/短语/日期/字段行），删掉检索过程、"
    "无关背景和与答案相反的自我否定；仅当题目要求来源、解释或文件时才补充；\n"
    "4. 收口：只要存在相关证据，首句就给出最可能的答案值或类别，不要以“未能获取/"
    "无法确定/无法落实”开头；仅当连可推断的相关证据都没有时才说明未获取。精确数字、"
    "日期、金额不得估算，但领域、名称、学历学位等级、是否类判断可依据已核实的权威标签"
    "与一致来源做最佳归类，不确定性放到后面半句，不占据结论首句；\n"
    "5. 简短：直接给结论，不要长篇推导或反复自我辩论；除题目明确要求长文/文件外，"
    "最终答案控制在 250 字以内，把时间留给输出本身；\n"
    "6. 硬约束：题目给出的期刊/出版方/年份/地区/奖项/主演/剧情等限定条件是硬约束，"
    "必须逐条与候选原文核对，任何一条对不上就排除该候选，不得因“内容更像”换答案；"
    "候选名称没在检索原文中出现或对不上其余线索时写“未能确认”，不要按剧情/印象造名称。"
)

# 注入给模型的流程控制类 tool 消息统一前缀（时间预算/调用封顶）。它们不是网页或
# 工具返回的证据，本地兜底摘录时必须跳过，避免把“未执行该调用/已达上限”当成结果。
_TOOL_NOTE_PREFIX = "【系统提示】"


def _tool_note(text: str) -> str:
    return f"{_TOOL_NOTE_PREFIX}{text}"


@dataclass
class AgentEvent:
    kind: str  # "tool_call" | "tool_result"
    tool_name: str
    arguments: str = ""
    summary: str = ""
    ok: bool = True


EventHandler = Callable[[AgentEvent], None]


class Agent:
    def __init__(
        self,
        model: ChatModel,
        registry: ToolRegistry,
        max_steps: int = 8,
        system_prompt: str | None = None,
        trace_recorder: Any | None = None,
        max_seconds: float | None = None,
        max_tool_chars: int = 16_000,
        answer_reserve_seconds: float = 40.0,
        tool_call_limits: dict[str, int] | None = None,
        request_timeout: float = 20.0,
        extra_images: list[str] | None = None,
    ) -> None:
        self._model = model
        self._registry = registry
        self._max_steps = max_steps
        self._max_seconds = max_seconds
        # 为最后一次模型作答预留的时间；检索阶段必须在总预算减去该值前停止。
        self._answer_reserve = max(0.0, answer_reserve_seconds)
        self._max_tool_chars = max_tool_chars
        # 单次模型调用的默认超时上限；实际还会被当前阶段剩余时间进一步截断。
        self._request_timeout = max(1.0, float(request_timeout))
        # 按工具名限制单题调用次数（如 web_search/web_fetch），防止换词空转烧 token。
        self._tool_limits = dict(tool_call_limits or {})
        self._call_counts: dict[str, int] = {}
        # 题目工作目录中的本地图片附件（data URI）；题面自带在线图片时不重复注入。
        self._extra_images = [url for url in (extra_images or []) if isinstance(url, str)]
        self.usage: dict[str, int] = {}
        self._start = time.monotonic()
        self._trace = trace_recorder
        prompt = system_prompt or SYSTEM_PROMPT
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": prompt}
        ]
        if self._trace is not None:
            self._trace.system(prompt)

    def reset(self) -> None:
        del self.messages[1:]

    def tool_schemas(self) -> list[dict[str, Any]]:
        return self._registry.schemas()

    def _complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        timeout: float | None = None,
    ) -> AssistantMessage:
        """调用模型并累计 token 用量。"""
        reply = self._model.complete(messages, tools, timeout=timeout)
        for key, value in (getattr(reply, "usage", None) or {}).items():
            if isinstance(value, (int, float)):
                self.usage[key] = self.usage.get(key, 0) + int(value)
        return reply

    def _model_cutoff(self) -> float | None:
        """已发出的检索阶段模型调用最晚结束时间：给收尾作答至少留 _MIN_FINAL_SECONDS。"""
        if self._max_seconds is None:
            return None
        return (
            self._start
            + max(0.0, self._max_seconds - _EXIT_RESERVE_SECONDS - _MIN_FINAL_SECONDS)
        )

    def _search_call_timeout(self, deadline: float | None) -> float | None:
        """检索阶段单次模型调用的超时；剩余不足以完成一次调用时返回 None。

        有总预算时用满到模型截止线（而不是较短的 request_timeout，也不是检索
        截止线）：模型请求被客户端提前掐断可能让平台侧该次用量无法结算，
        已发出的调用宁可让它跑完，只要还给收尾作答留够下限时间。
        """
        cutoff = self._model_cutoff()
        if cutoff is None:
            return self._request_timeout
        remaining = cutoff - time.monotonic() - 0.5
        if remaining < _MIN_MODEL_CALL_SECONDS:
            return None
        return max(1.0, remaining)

    def _final_call_timeout(self) -> float | None:
        """收敛阶段单次模型调用超时，额外预留进程退出时间；不足则返回 None。

        收尾作答包含长推理，用满到硬退出前的全部剩余时间，不套用
        request_timeout，避免长答案被客户端硬掐断导致该题用量无法结算。
        """
        if self._max_seconds is None:
            return self._request_timeout
        remaining = (
            self._start
            + self._max_seconds
            - _EXIT_RESERVE_SECONDS
            - time.monotonic()
            - 0.5
        )
        if remaining < _MIN_MODEL_CALL_SECONDS:
            return None
        return max(1.0, remaining)

    def _tool_call_timeout(self, deadline: float | None) -> float | None:
        """单次工具执行的超时；截止线前剩余不足最小工具耗时则返回 None（不启动）。"""
        if deadline is None:
            return None
        remaining = deadline - time.monotonic()
        if remaining < _MIN_TOOL_SECONDS:
            return None
        return max(1.0, remaining)

    def _execute_tool(
        self, name: str, arguments: str, timeout: float | None
    ) -> ToolResult:
        """执行工具；有时间上限时放到守护线程里等待，超时立即放弃，避免拖垮收尾预算。"""
        if timeout is None:
            return self._registry.execute(name, arguments)
        box: dict[str, Any] = {}

        def _worker() -> None:
            try:
                box["result"] = self._registry.execute(name, arguments)
            except BaseException as exc:  # pragma: no cover - 注册表已捕获常规异常
                box["error"] = exc

        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()
        worker.join(timeout)
        if worker.is_alive():
            return ToolResult(
                False,
                "错误：工具执行超时，已达本题检索时间预算，未取得结果。",
                "执行超时",
            )
        result = box.get("result")
        if isinstance(result, ToolResult):
            return result
        return ToolResult(
            False,
            f"错误：工具执行失败（{type(box.get('error')).__name__}: {box.get('error')}）。",
            "执行失败",
        )

    def _has_tool_evidence(self) -> bool:
        """是否已经进入过工具轮（即使结果失败/被封顶），用于决定异常时能否本地收尾。"""
        return any(message.get("role") == "tool" for message in self.messages)

    def run(self, user_text: str, on_event: EventHandler | None = None) -> str:
        start = len(self.messages)
        self.messages.append(_user_message(user_text, self._extra_images))
        if self._trace is not None:
            self._trace.user(user_text)
        try:
            return self._loop(on_event)
        except (KeyboardInterrupt, LLMError):
            # 中断或模型报错时回滚整轮，避免留下不完整的历史
            del self.messages[start:]
            raise

    def _search_deadline(self) -> float | None:
        if self._max_seconds is None:
            return None
        return self._start + max(0.0, self._max_seconds - self._answer_reserve)

    def _loop(self, on_event: EventHandler | None) -> str:
        bad_streak = 0
        deadline = self._search_deadline()
        for _ in range(self._max_steps):
            if deadline is not None and time.monotonic() >= deadline:
                break
            call_timeout = self._search_call_timeout(deadline)
            if call_timeout is None:
                break
            _trim_tool_context(self.messages, self._max_tool_chars)
            try:
                reply = self._complete(
                    self.messages, self._registry.schemas(), timeout=call_timeout
                )
            except Exception:
                # 已检索过则保留证据直接收敛（final 失败还有本地兜底），
                # 避免一次模型超时把整轮工具结果回滚成“模型调用失败”。
                if self._has_tool_evidence():
                    break
                raise
            if not reply.tool_calls:
                content = (reply.content or "").strip() or "（模型未返回文本内容）"
                self.messages.append({"role": "assistant", "content": content})
                if self._trace is not None:
                    self._trace.assistant(content)
                return content

            self.messages.append(_assistant_record(reply))
            if self._trace is not None:
                self._trace.assistant(reply.content or "")
            budget_exhausted = False
            for call in reply.tool_calls:
                # 时间预算不足时不再真正发起慢请求，但必须补一条 tool 消息与
                # tool_call_id 配对，否则下一次请求会因消息结构不合法而失败。
                tool_timeout = self._tool_call_timeout(deadline)
                if deadline is not None and tool_timeout is None:
                    placeholder = "已达到本题检索时间预算，未执行该调用，请基于已有信息直接作答。"
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": _tool_note(placeholder),
                        }
                    )
                    if self._trace is not None:
                        self._trace.tool(
                            call.name,
                            _parse_arguments(call.arguments),
                            _tool_note(placeholder),
                        )
                    bad_streak += 1
                    # 预算已耗尽：本轮所有调用都补完配对消息后直接进入收尾作答，
                    # 不再让模型多跑一整轮（推理模型这一轮常耗 30~40s，会把收尾时间吃光）。
                    budget_exhausted = True
                    continue

                limit = self._tool_limits.get(call.name)
                used = self._call_counts.get(call.name, 0)
                if limit is not None and limit > 0 and used >= limit:
                    if call.name == "web_search":
                        placeholder = (
                            f"web_search 在本题已达 {limit} 次上限，不要再搜索或更换关键词。"
                            "若已有高相关链接，可调用 web_fetch 打开其中最相关的 1~2 个"
                            "页面核实正文；否则直接基于已有搜索摘要给出最终答案。"
                        )
                    elif call.name == "web_fetch":
                        placeholder = (
                            f"web_fetch 在本题已达 {limit} 次上限，不要再打开新网页；"
                            "直接基于已抓取正文与搜索摘要给出最终答案。"
                        )
                    elif call.name == "collect_list":
                        placeholder = (
                            f"collect_list 在本题已达 {limit} 次上限，不要再翻页采集；"
                            "直接采用已返回的窗口计数与条目作答。若结果标注“不完整”，"
                            "答案中必须说明未覆盖完整时间窗，不能把部分计数当成总数。"
                        )
                    else:
                        placeholder = (
                            f"{call.name} 在本题已达 {limit} 次调用上限，"
                            "请立即基于已有信息给出最终答案。"
                        )
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": _tool_note(placeholder),
                        }
                    )
                    if self._trace is not None:
                        self._trace.tool(
                            call.name,
                            _parse_arguments(call.arguments),
                            _tool_note(placeholder),
                        )
                    # 封顶是预算控制而非工具失败：不计入连续无效早退，
                    # 给模型下一轮改用其他工具（如搜索到顶后转抓取）的机会。
                    continue

                self._call_counts[call.name] = used + 1
                if on_event is not None:
                    on_event(AgentEvent("tool_call", call.name, call.arguments))
                result = self._execute_tool(call.name, call.arguments, tool_timeout)
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": result.content,
                    }
                )
                if self._trace is not None:
                    self._trace.tool(
                        call.name, _parse_arguments(call.arguments), result.content
                    )
                if on_event is not None:
                    on_event(
                        AgentEvent(
                            "tool_result",
                            call.name,
                            summary=result.summary,
                            ok=result.ok,
                        )
                    )
                if result.ok and (result.content or "").strip():
                    bad_streak = 0
                else:
                    bad_streak += 1

            # 时间预算已耗尽：立刻收尾，不再发起下一轮模型调用。
            if budget_exhausted:
                break

            # 连续多次拿不到有效结果，说明当前来源链不可达；停止换源空转，
            # 直接基于已有信息收敛作答，避免跑满外部限时被强杀、丢整题结果。
            if bad_streak >= _BAD_STREAK_LIMIT:
                break

        return self._final_answer()

    def _final_answer(self) -> str:
        """检索结束后统一收敛答案；时间不足或模型空回复时本地兜底，保证有输出。"""
        # 追加一条明确的收敛指令，降低推理模型在无工具模式下只输出思维链、content 为空的概率。
        self.messages.append({"role": "user", "content": _FINAL_NUDGE})
        if self._trace is not None:
            self._trace.user(_FINAL_NUDGE)

        content = ""
        # 最多两次：第一次为空（推理模型偶发）时再试一次；每次都按剩余时间
        # 单独设置超时，超时/报错立即转本地兜底，不再叠加重试。
        for attempt in range(2):
            call_timeout = self._final_call_timeout()
            if call_timeout is None:
                break
            try:
                content = (
                    self._complete(self.messages, [], timeout=call_timeout)
                    .content
                    or ""
                ).strip()
            except Exception:
                content = ""
                break
            if content:
                break
            if attempt == 1:
                break

        if not content:
            content = self._local_fallback()
        self.messages.append({"role": "assistant", "content": content})
        if self._trace is not None:
            self._trace.assistant(content)
        return content

    def _local_fallback(self) -> str:
        """模型收敛失败或时间不足时，提取最近的可读检索证据，避免堆原始 JSON 或空答案。"""
        evidence = self._last_evidence_text()
        if evidence:
            return "（未能生成完整结论，以下为已检索到的最相关信息）\n" + evidence
        return "基于当前可访问的来源，未能确认该问题的确定答案。"

    def _last_evidence_text(self) -> str:
        """从最近的工具有效结果中提取纯文本证据（兼容搜索 JSON 与抓取正文）。"""
        for message in reversed(self.messages):
            if message.get("role") != "tool":
                continue
            raw = (message.get("content") or "").strip()
            if not raw or raw.startswith("错误") or "错误：" in raw[:16]:
                continue
            # 跳过时间预算/调用封顶等流程提示（含旧版本未加前缀的同文案），
            # 它们不是检索证据，否则兜底答案会出现“未执行该调用/已达上限”。
            if raw.startswith(_TOOL_NOTE_PREFIX) or raw.startswith("已达到本题检索时间预算"):
                continue

            lines: list[str] = []
            try:
                data = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                data = None

            if isinstance(data, dict) and isinstance(data.get("results"), list):
                for item in data["results"][:3]:
                    if not isinstance(item, dict):
                        continue
                    title = (item.get("title") or "").strip()
                    snippet = (item.get("snippet") or "").strip()
                    line = "。".join(p for p in (title, snippet) if p)
                    if line:
                        lines.append(line)
            else:
                lines.append(raw)

            text = "\n".join(lines).strip()
            if text:
                return text[:1200]
        return ""


_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")


def _split_images(text: str) -> tuple[str, list[str]]:
    """从 Markdown 题面拆出图片 URL；正文保留纯文本，图片交给模型多模态读取。"""
    urls: list[str] = []

    def _collect(match: re.Match[str]) -> str:
        urls.append(match.group(1))
        return ""

    cleaned = _IMAGE_RE.sub(_collect, text)
    return cleaned.strip(), urls


def _user_message(
    user_text: str, extra_images: list[str] | None = None
) -> dict[str, Any]:
    """构造首条 user 消息；含图片时用 OpenAI 兼容多模态 content 数组。

    题面 Markdown 中的在线图片优先；只有题面没有图片时，才追加 runner 落在本地
    工作目录的附件图片，避免同一图片重复占用视觉 token。
    """
    text, images = _split_images(user_text)
    if not images:
        images = [url for url in (extra_images or []) if url]
    if not images:
        return {"role": "user", "content": user_text}
    content: list[dict[str, Any]] = [{"type": "text", "text": text or user_text}]
    for url in images:
        content.append({"type": "image_url", "image_url": {"url": url}})
    return {"role": "user", "content": content}


def _trim_tool_context(
    messages: list[dict[str, Any]],
    limit: int,
    keep_last: int = 1,
    head_chars: int = 1200,
) -> None:
    """把超上限的旧工具结果折叠为占位摘要，避免多轮检索后上下文膨胀。

    只压缩较早的 tool 消息正文，保留最近 ``keep_last`` 条完整内容；
    消息结构（role、tool_call_id）不变，避免破坏调用配对。
    """
    tool_idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    if not tool_idx:
        return
    total = sum(len(messages[i].get("content") or "") for i in tool_idx)
    if total <= limit:
        return
    foldable = tool_idx[:-keep_last] if keep_last < len(tool_idx) else []
    for i in foldable:
        if total <= limit:
            break
        content = messages[i].get("content") or ""
        if len(content) <= head_chars:
            continue
        head = content[:head_chars]
        folded = f"[较早的检索/抓取结果已折叠]\n前文：{head}…"
        total -= len(content) - len(folded)
        messages[i]["content"] = folded


def _assistant_record(reply: AssistantMessage) -> dict[str, Any]:
    record: dict[str, Any] = {"role": "assistant", "content": reply.content or ""}
    if reply.tool_calls:
        record["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in reply.tool_calls
        ]
    return record


def _parse_arguments(raw: str) -> dict[str, Any]:
    """把工具参数的 JSON 字符串解析成对象；失败时返回空对象。"""
    try:
        obj = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {}
    return obj if isinstance(obj, dict) else {}
