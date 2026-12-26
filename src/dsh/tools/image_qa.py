"""image_qa 工具：下载网页图片并用多模态模型读取其中的文字/数值。

主 Agent 的工具消息只能是文本，因此把“取图 + 视觉识别”封装在工具内部，
对外仍返回普通字符串，复用现有工具注册、预算、轨迹与超时体系。
下载与视觉客户端均可注入，便于离线测试。
"""

from __future__ import annotations

import base64
import io
import os
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

import httpx

from ..config import Config
from ..net import (
    UnsafeURLError,
    assert_public_url,
    build_client,
    normalize_url,
)
from .base import FunctionTool, ToolResult

_IMAGE_TIMEOUT = 15.0
_DEFAULT_VISION_TIMEOUT = 60.0
_DEFAULT_MAX_IMAGE_BYTES = 8 * 1024 * 1024
# 送给视觉模型前的像素/体积收敛目标：榜单长图、高清截图常达数 MB，
# 直接 base64 内联会显著拉长视觉请求甚至超时；等比缩小并重编码为 JPEG。
_DEFAULT_MAX_SIDE = 1600
_DEFAULT_JPEG_QUALITY = 85
_TARGET_JPEG_BYTES = 1_500_000
_MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
}
_RETRYABLE_EXC = (
    httpx.ConnectTimeout,
    httpx.ConnectError,
    httpx.PoolTimeout,
    httpx.ReadTimeout,
)

Downloader = Callable[[str, str | None], tuple[bytes, str]]
Analyzer = Callable[[str, str], str]
Optimizer = Callable[[bytes, str], tuple[bytes, str]]


class ImageFetchError(RuntimeError):
    pass


def _env_int(name: str, default: int) -> int:
    raw = (os.environ.get(name) or "").strip()
    try:
        return int(raw) if raw else default
    except ValueError:
        return default


def _vision_timeout() -> float:
    raw = (os.environ.get("DSH_IMAGE_VISION_TIMEOUT") or "").strip()
    try:
        return float(raw) if raw else _DEFAULT_VISION_TIMEOUT
    except ValueError:
        return _DEFAULT_VISION_TIMEOUT


def optimize_for_vision(data: bytes, mime: str) -> tuple[bytes, str]:
    """等比缩小并转 JPEG，降低视觉 token 与超时概率。

    未安装 Pillow、图片损坏或处理失败时原样返回，由调用方继续尝试，不阻断识别。
    小图不放大；透明通道贴白底，避免转 RGB 后透明区域变黑影响读图。
    """
    try:
        from PIL import Image, ImageOps
    except Exception:  # noqa: BLE001 - Pillow 为可选增强依赖
        return data, mime

    try:
        with Image.open(io.BytesIO(data)) as opened:
            image = ImageOps.exif_transpose(opened)
            if getattr(image, "is_animated", False):
                image.seek(0)

            has_alpha = image.mode in {"RGBA", "LA"} or "transparency" in image.info
            if has_alpha:
                rgba = image.convert("RGBA")
                background = Image.new("RGB", rgba.size, (255, 255, 255))
                background.paste(rgba, mask=rgba.split()[-1])
                image = background
            else:
                image = image.convert("RGB")

            max_side = max(256, _env_int("DSH_IMAGE_MAX_SIDE", _DEFAULT_MAX_SIDE))
            image.thumbnail((max_side, max_side), Image.LANCZOS)

            quality = _env_int("DSH_IMAGE_JPEG_QUALITY", _DEFAULT_JPEG_QUALITY)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=quality, optimize=True)
            encoded = buffer.getvalue()

            # 仍偏大（超长榜单截图细节多）时再降一档分辨率与质量，只做一次。
            if len(encoded) > _TARGET_JPEG_BYTES and max_side > 1024:
                image.thumbnail((1280, 1280), Image.LANCZOS)
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG", quality=70, optimize=True)
                encoded = buffer.getvalue()

            return encoded, "image/jpeg"
    except Exception:  # noqa: BLE001 - 压缩失败不影响用原图请求视觉
        return data, mime


def _max_image_bytes() -> int:
    raw = (os.environ.get("DSH_IMAGE_MAX_BYTES") or "").strip()
    try:
        return int(raw) if raw else _DEFAULT_MAX_IMAGE_BYTES
    except ValueError:
        return _DEFAULT_MAX_IMAGE_BYTES


def _origin(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme and parts.hostname:
        return f"{parts.scheme}://{parts.netloc}/"
    return ""


def _image_identity(url: str) -> str:
    """忽略签名 query/fragment 与末尾斜杠的图片标识，用于附件匹配和结果缓存。"""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    host = (parts.hostname or "").lower()
    path = re.sub(r"/+$", "", parts.path or "")
    return f"{host}{path}" if host else path


class HttpImageDownloader:
    """直连下载图片，连接级失败时换备用代理；带 Referer 以通过常见防盗链。"""

    def __init__(self, config: Config, proxy_url: str | None = None) -> None:
        self._config = config
        self._client = build_client(_IMAGE_TIMEOUT)
        self._proxy_client = (
            build_client(_IMAGE_TIMEOUT, proxy=proxy_url) if proxy_url else None
        )

    def close(self) -> None:
        self._client.close()
        if self._proxy_client is not None:
            self._proxy_client.close()

    def __call__(self, url: str, page_url: str | None = None) -> tuple[bytes, str]:
        referer = _origin(page_url or "") or _origin(url)
        headers = {"Referer": referer} if referer else {}
        try:
            return self._get(url, self._client, headers)
        except _RETRYABLE_EXC:
            if self._proxy_client is not None:
                return self._get(url, self._proxy_client, headers)
            raise

    def _get(
        self, url: str, client: httpx.Client, headers: dict[str, str]
    ) -> tuple[bytes, str]:
        try:
            with client.stream("GET", url, headers=headers, follow_redirects=True) as resp:
                if resp.status_code >= 400:
                    raise ImageFetchError(f"图片服务器返回 HTTP {resp.status_code}")
                content_type = (
                    resp.headers.get("content-type", "").split(";")[0].strip().lower()
                )
                chunks: list[bytes] = []
                total = 0
                limit = _max_image_bytes()
                for chunk in resp.iter_bytes():
                    total += len(chunk)
                    if total > limit:
                        raise ImageFetchError(
                            f"图片超过大小上限 {limit // 1024 // 1024}MB"
                        )
                    chunks.append(chunk)
                data = b"".join(chunks)
        except ImageFetchError:
            raise
        except httpx.HTTPError as exc:
            raise ImageFetchError(f"网络错误（{type(exc).__name__}）") from exc

        if not data:
            raise ImageFetchError("图片内容为空")

        mime = content_type if content_type.startswith("image/") else ""
        if not mime:
            path = urlsplit(str(resp.url)).path.lower()
            for ext, candidate in _MIME_BY_EXT.items():
                if path.endswith(ext):
                    mime = candidate
                    break
        if not mime:
            raise ImageFetchError(f"目标不是可识别的图片（{content_type or '未知类型'}）")
        return data, mime


class OpenAIVisionAnalyzer:
    """用当前评测模型的多模态能力识别图片；不支持视觉时由工具层降级。"""

    def __init__(self, config: Config) -> None:
        from openai import OpenAI

        self._model = config.model
        self._client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=_vision_timeout(),
            max_retries=0,
        )

    def __call__(self, data_url: str, question: str) -> str:
        prompt = (
            question.strip()
            + "\n请只依据图片中可见的内容作答：逐项原样读出相关文字、数字、昵称、"
            "日期或高低关系；若图片中没有所问信息，明确说明“图中未显示”，不要推测。"
        )
        response = self._client.chat.completions.create(
            model=self._model,
            temperature=0.1,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
        )
        if not response.choices:
            raise RuntimeError("视觉模型返回为空")
        text = (response.choices[0].message.content or "").strip()
        if not text:
            raise RuntimeError("视觉模型返回了空文本")
        return text


class ImageQATool(FunctionTool):
    name = "image_qa"
    description = (
        "下载并识别一张网页图片（榜单长图、粉丝互动榜、数据图表、折线/柱状图、"
        "公告扫描件等），按 question 读出其中的文字和数值。当关键信息只存在于图片、"
        "普通网页正文抓取不到时使用；图片链接通常由 web_fetch/browser_fetch 结果末尾列出。"
        "不要用于图标、头像、广告或与问题无关的图片。"
    )
    parameters = {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "要识别的图片 http/https URL"},
            "question": {
                "type": "string",
                "description": "要从图片中读取的具体问题/字段，例如“按顺序读出榜单前三名昵称”。",
            },
            "page_url": {
                "type": "string",
                "description": "可选，图片所在网页 URL，用作防盗链 Referer。",
            },
        },
        "required": ["url", "question"],
        "additionalProperties": False,
    }

    _CACHE_LIMIT = 32

    def __init__(
        self,
        config: Config,
        downloader: Downloader | None = None,
        analyzer: Analyzer | None = None,
        optimizer: Optimizer | None = None,
        proxy_url: str | None = None,
        inline_urls: list[str] | set[str] | None = None,
    ) -> None:
        self._config = config
        self._downloader: Downloader = downloader or HttpImageDownloader(
            config, proxy_url=proxy_url
        )
        self._analyzer: Analyzer = analyzer or OpenAIVisionAnalyzer(config)
        self._optimizer: Optimizer = optimizer or optimize_for_vision
        # 题面已作为多模态输入的图片标识；模型若仍调用本工具则直接短路，不重复下载识别。
        self._inline_keys = {
            _image_identity(url) for url in (inline_urls or []) if isinstance(url, str)
        }
        # 同一图片同一问题的成功识别结果缓存，避免重复视觉请求拖慢单题。
        self._answer_cache: dict[tuple[str, str], str] = {}

    def set_inline_urls(self, urls: list[str] | set[str] | None) -> None:
        """注入题面已内联的图片 URL（harness 拆分题面后调用）。"""
        self._inline_keys = {
            _image_identity(url) for url in (urls or []) if isinstance(url, str)
        }

    def close(self) -> None:
        closer = getattr(self._downloader, "close", None)
        if callable(closer):
            try:
                closer()
            except Exception:  # noqa: BLE001
                pass

    def run(
        self,
        url: str,
        question: str = "",
        page_url: str | None = None,
        **_: Any,
    ) -> ToolResult:
        try:
            target = normalize_url(url)
        except (ValueError, UnsafeURLError) as exc:
            return ToolResult(False, f"错误：{exc}", "图片 URL 无效")

        if not self._config.allow_private_network:
            try:
                assert_public_url(target)
            except UnsafeURLError as exc:
                return ToolResult(False, f"错误：{exc}", "已拦截不安全地址")

        question = (question or "").strip()
        if not question:
            return ToolResult(False, "错误：question 不能为空。", "缺少识别问题")

        identity = _image_identity(target)
        if identity and identity in self._inline_keys:
            return ToolResult(
                True,
                "该图片是题目直接附带的附件，已作为图像输入提供给你，无需再调用 image_qa；"
                "请直接依据当前对话中可见的图像内容作答，也不要重复调用本工具。",
                "题面附件已内置",
            )

        cache_key = (identity, " ".join(question.split()))
        cached = self._answer_cache.get(cache_key)
        if cached is not None:
            return ToolResult(True, cached, "视觉结果缓存命中")

        try:
            data, mime = self._downloader(target, page_url)
        except Exception as exc:  # noqa: BLE001 - 下载失败不中断 Agent
            return ToolResult(
                False,
                f"错误：图片下载失败（{type(exc).__name__}: {exc}）。"
                "可换用网页正文、搜索摘要或其他来源，不要反复请求同一图片。",
                "图片下载失败",
            )

        try:
            data, mime = self._optimizer(data, mime)
        except Exception:  # noqa: BLE001 - 压缩仅为优化，异常时使用原图
            pass

        data_url = f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
        try:
            answer = self._analyzer(data_url, question)
        except Exception as exc:  # noqa: BLE001 - 视觉不可用时安全降级为文本工具
            return ToolResult(
                False,
                f"错误：图片识别失败（{type(exc).__name__}）。当前模型可能不支持图片输入，"
                "请基于已抓取正文与搜索摘要作答，不要重复识别同一图片。",
                "视觉识别失败",
            )

        content = f"图片识别结果：\n{answer}"
        if len(self._answer_cache) >= self._CACHE_LIMIT:
            oldest = next(iter(self._answer_cache))
            self._answer_cache.pop(oldest, None)
        self._answer_cache[cache_key] = content
        return ToolResult(True, content, "视觉识别完成")
