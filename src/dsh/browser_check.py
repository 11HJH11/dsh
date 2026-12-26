"""检查持久化浏览器配置里各平台的登录态是否已写入。

用法：

    .venv\\Scripts\\python.exe -m dsh.browser_check

只读取本地 Cookie 名称，并对 B 站用官方 nav 接口做一次轻量校验；
不会打开可见窗口，也不会修改任何账号数据。
"""

from __future__ import annotations

from .browser_runtime import BrowserRenderer, profile_dir

# 各平台用于判断“已登录”的常见 Cookie 名（仅本地存在性判断，不涉及任何题目）。
LOGIN_COOKIES: dict[str, tuple[str, list[str]]] = {
    "bilibili": ("bilibili.com", ["SESSDATA", "DedeUserID"]),
    "douyin": ("douyin.com", ["sessionid", "sessionid_ss", "sid_tt"]),
    "weibo": ("weibo.com", ["SUB"]),
    "zhihu": ("zhihu.com", ["z_c0"]),
    "xiaohongshu": ("xiaohongshu.com", ["web_session"]),
    "youtube": ("youtube.com", ["LOGIN_INFO", "SAPISID"]),
}


def _domain_matches(domain: str, suffix: str) -> bool:
    domain = domain.lstrip(".")
    return domain == suffix or domain.endswith("." + suffix)


def main() -> int:
    print(f"profile={profile_dir()}")
    # 默认无头；设置 DSH_BROWSER_HEADLESS=0 可在有头窗口下自检（便于人工过验证）。
    renderer = BrowserRenderer()
    try:
        context = renderer._ensure()
        print(f"channel={renderer.channel}")
        cookies = context.cookies()

        for platform, (suffix, keys) in LOGIN_COOKIES.items():
            domain_names: set[str] = set()
            count = 0
            for cookie in cookies:
                domain = cookie.get("domain") or ""
                if _domain_matches(domain, suffix):
                    count += 1
                    domain_names.add(cookie.get("name") or "")
            hit = [key for key in keys if key in domain_names]
            print(
                f"{platform}: cookie_login={bool(hit)} "
                f"matched={','.join(hit) if hit else '-'} cookie_count={count}"
            )

        # B 站额外用 nav 接口确认 SESSDATA 未过期（context.request 自动带 Cookie）。
        try:
            resp = context.request.get(
                "https://api.bilibili.com/x/web-interface/nav", timeout=15_000
            )
            payload = resp.json()
            is_login = bool((payload.get("data") or {}).get("isLogin"))
            print(f"bilibili_nav_valid={is_login}")
        except Exception as exc:  # noqa: BLE001
            print(f"bilibili_nav_valid=unknown ({type(exc).__name__})")

        print("check_done")
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"check_error={type(exc).__name__}: {exc}")
        print("如果提示配置目录被占用，请先关闭登录浏览器，或在登录终端按回车保存后再试。")
        return 1
    finally:
        renderer.close()


if __name__ == "__main__":
    raise SystemExit(main())
