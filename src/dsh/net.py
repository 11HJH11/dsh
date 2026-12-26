"""HTTP 公共工具：请求头、URL 规范化、内网地址拦截、本地代理探测。"""

from __future__ import annotations

import ipaddress
import os
import socket
from urllib.parse import urlsplit

import httpx

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

DEFAULT_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Referer": "https://www.google.com/",
    "sec-ch-ua": '"Chromium";v="124", "Google Chrome";v="124"',
    "sec-ch-ua-mobile": "?0",
    "sec-ch-ua-platform": '"Windows"',
    "sec-fetch-dest": "document",
    "sec-fetch-mode": "navigate",
    "sec-fetch-site": "cross-site",
    "sec-fetch-user": "?1",
    "upgrade-insecure-requests": "1",
}


class UnsafeURLError(ValueError):
    """URL 指向本机或内网，出于安全考虑拒绝访问。"""


def normalize_url(raw: str) -> str:
    url = str(raw).strip()
    if not url:
        raise ValueError("URL 不能为空")
    if len(url) > 2000:
        raise ValueError("URL 过长（超过 2000 字符）")
    if url.startswith("//"):
        url = "https:" + url
    elif "://" not in url:
        url = "https://" + url

    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"}:
        raise UnsafeURLError("只支持 http/https 链接")
    if not parts.hostname:
        raise ValueError("URL 缺少主机名")
    return url


def assert_public_url(url: str) -> None:
    """解析域名并拒绝环回、内网、链路本地等非公网地址。"""
    host = urlsplit(url).hostname or ""
    if host == "localhost" or host.endswith(".localhost"):
        raise UnsafeURLError("出于安全考虑，禁止访问本机地址")

    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        # 解析失败时交给 HTTP 客户端给出具体错误
        return

    for info in infos:
        address = info[4][0].split("%", 1)[0]
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            continue
        if not ip.is_global:
            raise UnsafeURLError(f"出于安全考虑，禁止访问非公网地址（{host} → {address}）")


def build_client(timeout: float, proxy: str | None = None) -> httpx.Client:
    kwargs: dict = dict(
        headers=DEFAULT_HEADERS,
        timeout=httpx.Timeout(timeout),
        follow_redirects=False,
    )
    if proxy:
        # 兼容不同 httpx 版本：>=0.26 用 proxy=，旧版用 proxies=。
        try:
            return httpx.Client(proxy=proxy, **kwargs)
        except TypeError:  # pragma: no cover - 仅旧版本分支
            return httpx.Client(proxies=proxy, **kwargs)
    return httpx.Client(**kwargs)


_PROXY_PORTS = (7897, 7890, 10809, 10808, 2080, 1080)
_proxy_cache: str | None = None
_proxy_probed = False


def proxy_from_env() -> str | None:
    """从 DSH_PROXY 或标准代理环境变量读取代理地址。"""
    for key in ("DSH_PROXY", "HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        value = (os.environ.get(key) or "").strip()
        if value:
            if "://" not in value:
                value = "http://" + value
            return value
    return None


def detect_local_proxy(timeout: float = 0.3) -> str | None:
    """探测常见本地代理端口（Clash/v2ray 等），返回首个开放的 HTTP 代理。

    仅做 TCP 连通性探测，不修改系统代理；结果在单进程内缓存。
    """
    global _proxy_cache, _proxy_probed
    if _proxy_probed:
        return _proxy_cache
    _proxy_probed = True
    for port in _PROXY_PORTS:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=timeout):
                _proxy_cache = f"http://127.0.0.1:{port}"
                return _proxy_cache
        except OSError:
            continue
    _proxy_cache = None
    return None


def resolve_proxy() -> str | None:
    """决定故障转移代理：显式环境变量优先，否则在 DSH_AUTO_PROXY!=0 时探测本地端口。"""
    env_proxy = proxy_from_env()
    if env_proxy:
        return env_proxy
    if (os.environ.get("DSH_AUTO_PROXY", "1").strip().lower() in {"0", "false", "no"}):
        return None
    return detect_local_proxy()
