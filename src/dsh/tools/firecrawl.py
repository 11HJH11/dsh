"""Firecrawl 云端抓取通道（可选）。

静态抓取被反爬、JS 渲染、网关错误或超时时，由 ``WebFetchTool`` 调用本通道
兜底。只依赖 Firecrawl v2 REST API 与一个 API Key；未配置 Key/自托管地址时
不启用，也不影响原有抓取链路。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import httpx

from ..net import build_client

_DEFAULT_BASE_URL = "https://api.firecrawl.dev"
_DEFAULT_TIMEOUT = 30.0
# Key、套餐、权限类错误重试无意义，直接在本进程内禁用，避免每题反复等待。
_FATAL_STATUS = {401, 402, 403}
_TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}
_MAX_TRANSIENT_FAILURES = 2

# rescue 模式下值得花云端渲染时间的失败类别：反爬/网关、主机熔断、JS 空壳。
# 纯本地连接/DNS/超时（network/fetch_error）默认不绕云端，避免白等拖垮单题预算。
RESCUE_REASONS = {"blocked", "http_channel", "empty"}


def firecrawl_timeout() -> float:
    raw = (os.environ.get("DSH_FIRECRAWL_TIMEOUT") or "").strip()
    try:
        value = float(raw) if raw else _DEFAULT_TIMEOUT
    except ValueError:
        value = _DEFAULT_TIMEOUT
    return max(10.0, min(value, 180.0))


def firecrawl_mode() -> str:
    """触发策略：rescue（仅反爬/JS 壳/熔断）或 always（所有可恢复失败都试）。"""
    mode = (os.environ.get("DSH_FIRECRAWL_MODE") or "rescue").strip().lower()
    if mode in {"always", "all", "full", "on"}:
        return "always"
    return "rescue"


def is_firecrawl_enabled() -> bool:
    flag = (os.environ.get("DSH_FIRECRAWL_ENABLED") or "1").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    return bool(
        (os.environ.get("FIRECRAWL_API_KEY") or "").strip()
        or (os.environ.get("FIRECRAWL_API_URL") or "").strip()
    )


@dataclass
class FirecrawlPage:
    url: str
    final_url: str
    title: str
    markdown: str


class FirecrawlError(RuntimeError):
    def __init__(self, message: str, *, fatal: bool = False) -> None:
        super().__init__(message)
        self.fatal = fatal


class FirecrawlClient:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self._api_key = (
            api_key
            if api_key is not None
            else os.environ.get("FIRECRAWL_API_KEY", "")
        ).strip()
        base = (
            base_url
            or os.environ.get("FIRECRAWL_API_URL")
            or _DEFAULT_BASE_URL
        ).strip()
        self._base_url = (base or _DEFAULT_BASE_URL).rstrip("/")
        self._timeout = timeout or firecrawl_timeout()
        self._client = client
        self._owns_client = client is None
        self.disabled_reason = ""
        self._transient_failures = 0

    @property
    def enabled(self) -> bool:
        if self.disabled_reason:
            return False
        return bool(self._api_key) or self._base_url != _DEFAULT_BASE_URL

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = build_client(self._timeout)
        return self._client

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def scrape(self, url: str) -> FirecrawlPage:
        if self.disabled_reason:
            raise FirecrawlError(self.disabled_reason, fatal=True)

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload = {"url": url, "formats": ["markdown"]}

        try:
            response = self._http().post(
                f"{self._base_url}/v2/scrape",
                headers=headers,
                json=payload,
                timeout=self._timeout,
            )
        except httpx.HTTPError as exc:
            self._note_transient(f"网络错误：{type(exc).__name__}")
            raise FirecrawlError(
                f"Firecrawl 请求失败：{type(exc).__name__}"
            ) from exc

        if response.status_code >= 400:
            self._raise_status(response.status_code, response.text)

        try:
            body = response.json()
        except ValueError as exc:
            raise FirecrawlError("Firecrawl 返回了无法解析的 JSON") from exc

        if not isinstance(body, dict) or body.get("success") is False:
            message = self._extract_error(body) or "Firecrawl 抓取未成功"
            if _looks_fatal(message):
                self.disabled_reason = f"Firecrawl 已禁用：{message[:120]}"
            raise FirecrawlError(message, fatal=bool(self.disabled_reason))

        data = body.get("data")
        if not isinstance(data, dict):
            raise FirecrawlError("Firecrawl 返回缺少 data 字段")

        markdown = data.get("markdown") or data.get("content") or ""
        if not isinstance(markdown, str) or not markdown.strip():
            raise FirecrawlError("Firecrawl 未返回正文（页面可能需要登录或为空白）")

        metadata = data.get("metadata")
        if not isinstance(metadata, dict):
            metadata = {}
        title = str(metadata.get("title") or "").strip()
        final_url = str(
            metadata.get("sourceURL") or metadata.get("url") or url
        ).strip()
        return FirecrawlPage(
            url=url,
            final_url=final_url or url,
            title=title,
            markdown=markdown,
        )

    def _raise_status(self, status: int, text: str) -> None:
        detail = _short_error(text)
        if status in _FATAL_STATUS:
            reason = {
                401: "API Key 无效或未授权",
                402: "额度不足或需要付费套餐",
                403: "访问被拒绝（Key 权限或套餐限制）",
            }.get(status, f"HTTP {status}")
            self.disabled_reason = f"Firecrawl 已禁用：{reason}"
            if detail:
                self.disabled_reason += f"（{detail}）"
            raise FirecrawlError(self.disabled_reason, fatal=True)

        if status in _TRANSIENT_STATUS:
            self._note_transient(f"HTTP {status}")
            raise FirecrawlError(
                f"Firecrawl 临时错误 HTTP {status} {detail}".strip()
            )
        raise FirecrawlError(f"Firecrawl HTTP {status} {detail}".strip())

    def _note_transient(self, reason: str) -> None:
        self._transient_failures += 1
        if self._transient_failures >= _MAX_TRANSIENT_FAILURES:
            self.disabled_reason = (
                f"Firecrawl 连续 {self._transient_failures} 次临时失败"
                f"（最近：{reason}），本题不再调用"
            )

    @staticmethod
    def _extract_error(body: Any) -> str:
        if not isinstance(body, dict):
            return ""
        error = body.get("error")
        if isinstance(error, str):
            return error
        if isinstance(error, dict):
            return str(error.get("message") or error.get("detail") or "")
        message = body.get("message")
        return message if isinstance(message, str) else ""


def _short_error(text: str) -> str:
    return (text or "").strip().replace("\n", " ")[:160]


def _looks_fatal(message: str) -> bool:
    lowered = message.lower()
    return any(
        word in lowered
        for word in (
            "api key",
            "unauthorized",
            "forbidden",
            "invalid token",
            "credits",
            "quota",
            "额度",
            "余额",
            "套餐",
        )
    )


def build_firecrawl_client() -> FirecrawlClient | None:
    """配置了 Key/自托管地址且未显式关闭时返回客户端；否则返回 None。"""
    if not is_firecrawl_enabled():
        return None
    return FirecrawlClient()
