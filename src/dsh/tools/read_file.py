"""工作目录附件读取工具：list_files / read_file。

题目可能把 csv、txt、json、代码等附件放在 runner 的 work 目录；模型需要先列目录
再按文件名读取。仅允许文本文件，图片/二进制不在此处理（题面图直接多模态可见，
网页图片走 image_qa）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import FunctionTool, ToolResult
from .paths import UnsafePathError, resolve_work_path

_DEFAULT_READ_CHARS = 8000
_MAX_READ_CHARS = 20_000
_MAX_FILE_BYTES = 2_000_000
_LIST_LIMIT = 200
# 运行轨迹是 Agent 自己的诊断产物，不是题目附件，列目录时隐藏。
_HIDDEN_FROM_LIST = {"hb_trace.jsonl"}


def _coerce_int(value: Any, default: int, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


class ReadFileTool(FunctionTool):
    name = "read_file"
    description = (
        "读取当前题目工作目录中的文本附件或数据文件（如 csv、txt、md、json、jsonl、"
        "tsv、py）。path 使用相对路径；不确定文件名时先调用 list_files。"
        "默认最多返回 8000 字符，长文件可传更大的 max_chars（上限 20000）。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "工作目录内的相对文件路径，例如 data.csv 或 inputs/report.txt",
            },
            "max_chars": {
                "type": "integer",
                "description": "本次最多读取的字符数，可选，默认 8000、上限 20000",
            },
        },
        "required": ["path"],
        "additionalProperties": False,
    }

    def __init__(self, workdir: Path | str) -> None:
        self._workdir = Path(workdir).resolve()

    def run(self, path: str | None = None, max_chars: Any = None, **_: Any) -> ToolResult:
        try:
            target = resolve_work_path(self._workdir, path or "")
        except UnsafePathError as exc:
            return ToolResult(False, f"错误：{exc}", "非法路径")

        if not target.exists():
            return ToolResult(
                False,
                f"错误：文件不存在：{path}。可先调用 list_files 确认实际文件名。",
                "文件不存在",
            )
        if target.is_dir():
            return ToolResult(
                False,
                f"错误：{path} 是目录而不是文件，可调用 list_files 查看其中的文件。",
                "这是目录",
            )

        try:
            size = target.stat().st_size
            raw = target.read_bytes()[:_MAX_FILE_BYTES]
        except OSError as exc:
            return ToolResult(False, f"错误：读取文件失败（{exc}）。", "读取失败")

        if b"\x00" in raw[:4096]:
            return ToolResult(
                False,
                "错误：该文件看起来是二进制文件（图片、压缩包、Office 文档等），"
                "不能按文本读取；图片内容请使用 image_qa 或直接查看题面图片。",
                "二进制文件",
            )

        text = raw.decode("utf-8", errors="replace")
        limit = _coerce_int(max_chars, _DEFAULT_READ_CHARS, 1000, _MAX_READ_CHARS)
        total = len(text)
        shown = text[:limit]
        truncated = total > limit or size > _MAX_FILE_BYTES

        header = f"文件 {target.name}（共 {total} 字符"
        if size > _MAX_FILE_BYTES:
            header += f"，文件较大仅读取前 {_MAX_FILE_BYTES} 字节"
        if truncated:
            header += f"，以下显示前 {len(shown)} 字符"
        header += "）\n"
        return ToolResult(True, header + shown, f"读取 {target.name}")


class ListFilesTool(FunctionTool):
    name = "list_files"
    description = (
        "列出当前题目工作目录中的文件和子目录。题目提到附件、数据文件，或不确定 "
        "read_file/write_file 该用什么路径时，先调用本工具。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "subdir": {
                "type": "string",
                "description": "可选的子目录相对路径；不传则列出工作目录根。",
            }
        },
        "additionalProperties": False,
    }

    def __init__(self, workdir: Path | str) -> None:
        self._workdir = Path(workdir).resolve()

    def run(self, subdir: str | None = None, **_: Any) -> ToolResult:
        base = self._workdir
        display = "."
        if subdir and str(subdir).strip():
            try:
                base = resolve_work_path(self._workdir, subdir)
            except UnsafePathError as exc:
                return ToolResult(False, f"错误：{exc}", "非法路径")
            display = str(subdir).strip()

        if not base.exists():
            return ToolResult(False, f"错误：目录不存在：{display}", "目录不存在")
        if not base.is_dir():
            return ToolResult(False, f"错误：{display} 不是目录。", "不是目录")

        try:
            entries = list(base.iterdir())
        except OSError as exc:
            return ToolResult(False, f"错误：列出目录失败（{exc}）。", "列目录失败")

        dirs: list[str] = []
        files: list[str] = []
        for item in entries:
            name = item.name
            if name.startswith(".") or name in _HIDDEN_FROM_LIST:
                continue
            if item.is_dir():
                dirs.append(name + "/")
            elif item.is_file():
                files.append(f"{name}  ({item.stat().st_size} 字节)")

        dirs.sort(key=str.lower)
        files.sort(key=str.lower)
        lines = dirs + files
        if not lines:
            return ToolResult(True, f"目录 {display} 下没有可见文件。", "空目录")

        truncated = len(lines) > _LIST_LIMIT
        lines = lines[:_LIST_LIMIT]
        body = "\n".join(lines)
        if truncated:
            body += f"\n……仅显示前 {_LIST_LIMIT} 项"
        return ToolResult(True, f"目录 {display}：\n{body}", f"列出 {display}")
