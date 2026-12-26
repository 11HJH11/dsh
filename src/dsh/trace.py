"""轨迹记录：把 Agent 的每一条消息与工具调用逐行写成 .jsonl。

Harness Bench 要求：UTF-8，每行一个完整的 JSON 对象，至少写一条记录。
字段：seq 从 0 连续编号；turn 从 1 开始，首轮前的系统提示用 0；
time 为 Unix 毫秒时间戳。role 取值 system / user / context / assistant / tool。
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any


class TraceRecorder:
    """把消息/工具调用追加写入一个 .jsonl 文件。

    ``secrets`` 中的字符串（如模型临时 key）会在落盘前递归替换为 ``***``，
    避免模型把凭据写进参数或结果时明文进入轨迹与本地归档。
    """

    def __init__(self, path: Path, secrets: Sequence[str] | None = None) -> None:
        self._path = path
        self._file = path.open("w", encoding="utf-8")
        self._seq = 0
        self._turn = 0
        self._secrets = tuple(s for s in (secrets or []) if isinstance(s, str) and s)

    def _scrub(self, value: Any) -> Any:
        if not self._secrets:
            return value
        if isinstance(value, str):
            scrubbed = value
            for secret in self._secrets:
                scrubbed = scrubbed.replace(secret, "***")
            return scrubbed
        if isinstance(value, dict):
            return {key: self._scrub(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._scrub(item) for item in value]
        return value

    def _write(self, obj: dict[str, Any]) -> None:
        record: dict[str, Any] = {
            "seq": self._seq,
            "turn": self._turn,
            "time": int(time.time() * 1000),
        }
        record.update(obj)
        record = self._scrub(record)
        self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._file.flush()
        self._seq += 1

    def system(self, content: str) -> None:
        self._write({"role": "system", "content": content})

    def user(self, content: str) -> None:
        self._turn += 1
        self._write({"role": "user", "content": content})

    def assistant(self, content: str) -> None:
        self._write({"role": "assistant", "content": content})

    def tool(self, name: str, arguments: dict[str, Any], result: str) -> None:
        self._write(
            {"role": "tool", "name": name, "arguments": arguments, "result": result}
        )

    @property
    def path(self) -> Path:
        return self._path

    def close(self) -> None:
        try:
            self._file.close()
        except OSError:  # pragma: no cover
            pass
