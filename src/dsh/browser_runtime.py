"""无头浏览器渲染运行时（Playwright + 本机 Chrome/Edge）。

设计要点：
- 使用独立持久化用户目录保存登录 Cookie，登录脚本与评测共用同一目录；
- 惰性启动，仅在真正调用 browser_fetch 时才拉起浏览器；
- 不绑定任何具体站点或账号，代理/超时/目录均可用环境变量覆盖。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

DEFAULT_PROFILE_DIR = Path.home() / ".dsh-browser-profile"
# 单次页面导航与渲染等待上限（毫秒），整体仍受 Agent 时间预算约束。
DEFAULT_NAV_TIMEOUT_MS = 20_000
DEFAULT_NETIDLE_WAIT_MS = 6_000
DEFAULT_SCROLL_ROUNDS = 3


class BrowserRenderError(RuntimeError):
    """浏览器启动或页面渲染失败。"""


def profile_dir() -> Path:
    raw = (os.environ.get("DSH_BROWSER_PROFILE") or "").strip()
    path = Path(raw) if raw else DEFAULT_PROFILE_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def browser_proxy() -> str | None:
    raw = (os.environ.get("DSH_BROWSER_PROXY") or "").strip()
    return raw or None


def browser_headless() -> bool:
    """评测浏览器是否无头，默认 True。

    强风控站点（登录墙/滑块/自动化指纹）在无头模式下可能只返回验证页；
    在有人值守的桌面可用 DSH_BROWSER_HEADLESS=0 切换为有头持久化浏览器。
    仅明确的 0/false/no/off 关闭无头，其余取值（含非法值）保持无头。
    """
    raw = (os.environ.get("DSH_BROWSER_HEADLESS") or "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    return True


def browser_channel() -> str | None:
    """强制使用的浏览器通道；None 表示按平台自动选择。

    支持 DSH_BROWSER_CHANNEL=msedge|chrome|chromium（或 auto）。
    """
    raw = (os.environ.get("DSH_BROWSER_CHANNEL") or "").strip().lower()
    if raw in ("", "auto"):
        return None
    if raw in ("edge", "msedge"):
        return "msedge"
    if raw in ("chrome", "googlechrome"):
        return "chrome"
    if raw in ("chromium", "bundled"):
        return "chromium"
    return raw


def _int_env(name: str, default: int) -> int:
    try:
        return int((os.environ.get(name) or "").strip() or default)
    except ValueError:
        return default


class BrowserRenderer:
    """复用同一个持久化浏览器上下文渲染多个页面。"""

    def __init__(
        self,
        user_data_dir: Path | str | None = None,
        headless: bool | None = None,
        proxy: str | None = None,
        nav_timeout_ms: int | None = None,
        scroll_rounds: int = DEFAULT_SCROLL_ROUNDS,
    ) -> None:
        self._dir = Path(user_data_dir) if user_data_dir else profile_dir()
        self._headless = browser_headless() if headless is None else headless
        self._proxy = proxy if proxy is not None else browser_proxy()
        self._nav_timeout = nav_timeout_ms or _int_env(
            "DSH_BROWSER_NAV_TIMEOUT_MS", DEFAULT_NAV_TIMEOUT_MS
        )
        self._scroll_rounds = scroll_rounds
        self._pw: Any = None
        self._context: Any = None
        self.channel: str | None = None

    def _candidate_channels(self) -> list[str | None]:
        forced = browser_channel()
        if forced == "chromium":
            return [None]
        if forced:
            return [forced]
        # Windows 自带 Edge，国内直连通常更稳；其他平台优先 Chrome。
        if sys.platform == "win32":
            return ["msedge", "chrome", None]
        return ["chrome", "msedge", None]

    def _launch(self) -> None:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:  # pragma: no cover - 依赖缺失分支
            raise BrowserRenderError(
                "未安装 playwright，请先在虚拟环境执行 pip install playwright。"
            ) from exc

        self._dir.mkdir(parents=True, exist_ok=True)
        self._pw = sync_playwright().start()
        launch_kwargs: dict[str, Any] = {
            "user_data_dir": str(self._dir),
            "headless": self._headless,
            "locale": "zh-CN",
            "viewport": {"width": 1366, "height": 900},
            "args": ["--disable-blink-features=AutomationControlled"],
            # 去掉默认的 --enable-automation 开关与“自动测试软件”提示条。
            "ignore_default_args": ["--enable-automation"],
        }
        if self._proxy:
            launch_kwargs["proxy"] = {"server": self._proxy}

        last_exc: Exception | None = None
        tried: list[str] = []
        # 按 DSH_BROWSER_CHANNEL / 平台优先级复用系统 Edge/Chrome，都失败再用内置内核。
        for channel in self._candidate_channels():
            label = channel or "chromium"
            tried.append(label)
            try:
                if channel:
                    self._context = self._pw.chromium.launch_persistent_context(
                        channel=channel, **launch_kwargs
                    )
                else:
                    self._context = self._pw.chromium.launch_persistent_context(
                        **launch_kwargs
                    )
                self.channel = label
                self._apply_stealth()
                return
            except Exception as exc:  # noqa: BLE001 - 逐个通道回退
                last_exc = exc
                self._safe_close_context()
                continue
        self._safe_stop_playwright()
        raise BrowserRenderError(
            f"浏览器启动失败（已尝试 {'/'.join(tried)}）："
            f"{type(last_exc).__name__ if last_exc else 'Unknown'}: {last_exc}"
        )

    def _apply_stealth(self) -> None:
        """对所有新页面注入最基础的自动化特征掩盖；失败不影响渲染主流程。"""
        if self._context is None:
            return
        try:
            self._context.add_init_script(
                "Object.defineProperty(navigator,'webdriver',"
                "{get:()=>undefined});"
            )
        except Exception:  # noqa: BLE001
            pass

    def _ensure(self) -> Any:
        if self._context is None:
            self._launch()
        return self._context

    def render(self, url: str) -> tuple[str, str]:
        """打开页面、等待动态内容加载并滚动触发懒加载，返回 (最终URL, 渲染后HTML)。"""
        context = self._ensure()
        page = context.new_page()
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=self._nav_timeout)
            try:
                page.wait_for_load_state(
                    "networkidle", timeout=DEFAULT_NETIDLE_WAIT_MS
                )
            except Exception:  # noqa: BLE001 - 长轮询站点不会 networkidle，忽略
                pass
            for _ in range(max(0, self._scroll_rounds)):
                try:
                    page.mouse.wheel(0, 4000)
                    page.wait_for_timeout(600)
                except Exception:  # noqa: BLE001
                    break
            try:
                page.wait_for_timeout(500)
            except Exception:  # noqa: BLE001
                pass
            return page.url, page.content()
        except Exception as exc:
            raise BrowserRenderError(
                f"页面渲染失败：{type(exc).__name__}: {exc}"
            ) from exc
        finally:
            try:
                page.close()
            except Exception:  # noqa: BLE001
                pass

    def _safe_close_context(self) -> None:
        if self._context is not None:
            try:
                self._context.close()
            except Exception:  # noqa: BLE001
                pass
            self._context = None

    def _safe_stop_playwright(self) -> None:
        if self._pw is not None:
            try:
                self._pw.stop()
            except Exception:  # noqa: BLE001
                pass
            self._pw = None

    def close(self) -> None:
        self._safe_close_context()
        self._safe_stop_playwright()
