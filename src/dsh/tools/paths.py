"""题目工作目录内的安全路径解析。

runner 每题使用独立的 work 目录启动 Agent；文件类工具只允许访问该目录，
统一挡住绝对路径、``..`` 穿越和隐藏文件（如 ``.env``）。
"""

from __future__ import annotations

from pathlib import Path, PureWindowsPath


class UnsafePathError(ValueError):
    """路径为空、越界、为绝对路径或访问隐藏条目。"""


def resolve_work_path(root: Path | str, name: str) -> Path:
    """把相对路径解析到 ``root`` 内的绝对路径，并做越界/隐藏校验。

    目标文件可以尚不存在（写入场景）；校验基于规范化后的路径前缀。
    """
    if name is None:
        raise UnsafePathError("路径不能为空")

    raw = str(name).strip()
    if not raw:
        raise UnsafePathError("路径不能为空")

    normalized = raw.replace("\\", "/")
    if normalized.startswith("/") or PureWindowsPath(raw).is_absolute():
        raise UnsafePathError("不允许使用绝对路径，只能使用工作目录内的相对路径")

    root_resolved = Path(root).resolve()
    target = (root_resolved / normalized).resolve()

    try:
        relative = target.relative_to(root_resolved)
    except ValueError as exc:
        raise UnsafePathError("路径越界，只能访问当前工作目录内的文件") from exc

    parts = relative.parts
    if any(part.startswith(".") and part not in {".", ".."} for part in parts):
        raise UnsafePathError("不允许访问以点开头的隐藏文件或目录")

    return target
