"""收集 runner 落在题目工作目录中的图片附件。

WebSearch Bench 的题面图片通常是在线 URL（由 Agent 直接多模态读取）；少数情况下
runner 会把附件下载到 work 目录。这里把本地图片转成 data URI，作为额外视觉输入，
避免模型把 PNG 当文本文件读取。仅处理常见图片格式，超大图复用视觉工具的压缩逻辑。
"""

from __future__ import annotations

import base64
from pathlib import Path

_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
_MIME_BY_SUFFIX = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
}
_DEFAULT_LIMIT = 3
_DEFAULT_MAX_BYTES = 8 * 1024 * 1024


def collect_local_images(
    workdir: Path | str,
    *,
    limit: int = _DEFAULT_LIMIT,
    max_bytes: int = _DEFAULT_MAX_BYTES,
) -> list[str]:
    """返回工作目录根下图片文件的 data URI 列表；任何单图失败都跳过，不影响答题。"""
    root = Path(workdir)
    if not root.is_dir() or limit <= 0:
        return []

    try:
        files = sorted(
            (
                path
                for path in root.iterdir()
                if path.is_file()
                and not path.name.startswith(".")
                and path.suffix.lower() in _IMAGE_SUFFIXES
            ),
            key=lambda path: path.name.lower(),
        )
    except OSError:
        return []

    data_uris: list[str] = []
    for path in files[:limit]:
        try:
            raw = path.read_bytes()
            mime = _MIME_BY_SUFFIX.get(path.suffix.lower(), "image/png")
            if len(raw) > max_bytes:
                # 延迟导入：Pillow 仅在确实需要压缩大图时使用。
                from .tools.image_qa import optimize_for_vision

                raw, mime = optimize_for_vision(raw, mime)
                if len(raw) > max_bytes:
                    continue
            encoded = base64.b64encode(raw).decode("ascii")
            data_uris.append(f"data:{mime};base64,{encoded}")
        except OSError:
            continue
    return data_uris
