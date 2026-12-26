"""最终答案与文件产物的兜底逻辑（不依赖模型调用，便于单测）。

覆盖两类 runner 会判格式错误/零分的情况：
1. 模型最终 answer 为空或只剩异常占位，但此前 write_file 已写入完整正文；
2. 题目明确要求写入某个文件，模型却只在 answer 里作答、没有调用 write_file。

所有补写都限制在题目工作目录内，且不覆盖已存在的同名文件（可能是输入附件）。
"""

from __future__ import annotations

import re
from pathlib import Path

from .tools.paths import UnsafePathError, resolve_work_path

# 与 harness._clean_answer 的兜底文案、harness 顶层异常分支保持一致。
_PLACEHOLDER_EXACT = {
    "",
    "（模型未返回有效内容）",
    "（未能基于检索结果形成有效结论）",
}
_FAILURE_PREFIXES = (
    "模型调用失败",
    "执行过程中出现错误",
    "任务被取消",
    "单题执行超过硬时限",
)

# 仅兜底可直接以 UTF-8 写出的文本类扩展名；二进制办公格式不在此伪造。
_TEXT_EXTENSIONS = r"(?:txt|md|json|jsonl|csv|tsv|html?|xml|ya?ml|py|log)"
_OUTPUT_NAME_RE = re.compile(
    r"(?:写入|写到|保存到|保存为|存为|输出到|输出为|导出到|导出为|另存为)\s*"
    r"[`'\"「『]?\s*"
    r"([A-Za-z0-9_\-./\\一-龥]+\." + _TEXT_EXTENSIONS + r")"
    r"[`'\"」』]?",
    re.IGNORECASE,
)


def is_placeholder_answer(text: str | None) -> bool:
    """最终答案是否为空、清洗占位或顶层失败信息（此时可用落盘正文兜底）。"""
    cleaned = (text or "").strip()
    if cleaned in _PLACEHOLDER_EXACT:
        return True
    return any(cleaned.startswith(prefix) for prefix in _FAILURE_PREFIXES)


def extract_output_path(prompt: str, workdir: Path | str) -> Path | None:
    """从题干“写入/保存为 xxx.txt”类表述提取最后一个合法输出路径。

    只返回工作目录内的相对文本文件路径；读取附件（“读取 data.csv”）不会命中。
    """
    if not prompt:
        return None
    matches = list(_OUTPUT_NAME_RE.finditer(prompt))
    if not matches:
        return None

    raw_name = matches[-1].group(1).replace("\\", "/").strip()
    try:
        target = resolve_work_path(workdir, raw_name)
    except UnsafePathError:
        return None
    return target


def _summary_of(content: str, fallback: str) -> str:
    text = " ".join(content.split())
    return text[:80] if text else fallback


def materialize_missing_output(
    prompt: str,
    answer: str,
    workdir: Path | str,
    outputs: object,
) -> str | None:
    """模型未调用 write_file 但题目要求落盘时，用最终答案补写文件并登记产物。

    返回补写文件的绝对 POSIX 路径；不需要/不能补写时返回 None。
    ``outputs`` 需具备 ``list()`` 与 ``add(path, summary, full_text)`` 方法。
    """
    try:
        if outputs.list():
            return None
        if is_placeholder_answer(answer):
            return None

        target = extract_output_path(prompt, workdir)
        if target is None or target.exists():
            # 已存在同名文件且未登记为本轮产物：可能是题目附件，绝不覆盖。
            return None

        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(answer, encoding="utf-8")
        absolute = target.as_posix()
        rel = target.relative_to(Path(workdir).resolve()).as_posix()
        outputs.add(absolute, _summary_of(answer, f"兜底写入 {rel}"), answer)
        return absolute
    except (OSError, ValueError, UnsafePathError):
        return None
