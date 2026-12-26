"""write_file 工具：把文本写入工作目录下的文件，用于生成题目要求的产物。

同时把写入的文件记录到 FileOutputs，供 Harness 模式作为 outputs 上报。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import FunctionTool, ToolResult
from .paths import UnsafePathError, resolve_work_path


def _summarize(content: str, fallback: str) -> str:
    """生成一个非空的文件内容简介。"""
    text = " ".join(content.split())
    if text:
        return text[:80]
    return fallback


class FileOutputs:
    """记录 Agent 通过 write_file 生成的产物文件。

    对外 ``list()`` 只保留平台协议需要的 path/content（简介）；文件全文单独保存在
    ``_texts`` 中，仅用于最终 answer 为空时回填，不进入 outputs 数组。
    """

    def __init__(self) -> None:
        self._files: list[dict[str, str]] = []
        self._texts: dict[str, str] = {}
        self._last_text = ""

    def add(self, path: str, summary: str, full_text: str = "") -> None:
        for item in self._files:
            if item["path"] == path:
                item["content"] = summary
                break
        else:
            self._files.append({"path": path, "content": summary})
        if full_text:
            self._texts[path] = full_text
            self._last_text = full_text

    def list(self) -> list[dict[str, str]]:
        return [dict(item) for item in self._files]

    def last_text(self) -> str:
        """最近一次写入文件的完整正文；没有时返回空串。"""
        return self._last_text


class WriteFileTool(FunctionTool):
    name = "write_file"
    description = (
        "把文本内容写入当前工作目录下的文件，用于生成任务要求的产物文件"
        "（例如题目要求「把结果写入 answer.txt」）。path 使用相对路径，"
        "content 为要写入的完整文本。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "文件的相对路径，例如 answer.txt 或 reports/result.txt",
            },
            "content": {
                "type": "string",
                "description": "要写入文件的完整文本内容",
            },
            "description": {
                "type": "string",
                "description": "对文件内容的一句话简介（可选），用于上报产物",
            },
        },
        "required": ["path", "content"],
        "additionalProperties": False,
    }

    def __init__(self, workdir: Path, outputs: FileOutputs) -> None:
        self._workdir = Path(workdir).resolve()
        self._outputs = outputs

    def run(
        self,
        path: str | None = None,
        content: str | None = None,
        description: str | None = None,
        **_: Any,
    ) -> ToolResult:
        path = str(path or "").strip()
        if not path:
            return ToolResult(False, "错误：path 不能为空。", "参数无效")
        if not isinstance(content, str):
            return ToolResult(False, "错误：content 必须是字符串。", "参数无效")

        try:
            target = resolve_work_path(self._workdir, path)
        except UnsafePathError as exc:
            return ToolResult(False, f"错误：{exc}", "路径非法")

        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except OSError as exc:
            return ToolResult(False, f"错误：写入文件失败（{exc}）。", "写入失败")

        rel = target.relative_to(self._workdir).as_posix()
        # outputs.path 必须是 runner 可直接读取的绝对路径（统一用正斜杠），
        # 不能依赖 runner 退出 Agent 后仍以同一 cwd 解析相对路径。
        absolute = target.as_posix()
        summary = (description or "").strip() or _summarize(content, f"文件 {rel}")
        self._outputs.add(absolute, summary, content)
        return ToolResult(True, f"已写入 {rel}（{len(content)} 字符）。", "写入成功")
