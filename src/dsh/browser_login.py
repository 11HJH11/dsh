"""手动登录并保存浏览器登录态。

用法（在你自己的真实终端里运行，会弹出浏览器窗口）：

    .venv\\Scripts\\python.exe -m dsh.browser_login
    .venv\\Scripts\\python.exe -m dsh.browser_login https://weibo.com https://www.zhihu.com

不带网址时默认打开常用平台首页；也可以在弹出的窗口地址栏自行输入任意网址。
在弹出的浏览器里手动登录需要的平台，全部完成后回到终端按回车关闭，
Cookie/登录态会保存在持久化配置目录，评测时 browser_fetch 自动复用。
注意：运行评测（无头模式）前，请先关闭这里打开的浏览器，避免配置目录被占用。
"""

from __future__ import annotations

import sys

from .browser_runtime import BrowserRenderer, profile_dir

# 不带参数时默认打开的登录入口（只是平台首页，不是固定题目/接口）。
DEFAULT_LOGIN_URLS = [
    "https://weibo.com",
    "https://www.zhihu.com",
    "https://www.douyin.com",
    "https://www.bilibili.com",
]


def main(urls: list[str] | None = None) -> int:
    start_urls = urls if urls else DEFAULT_LOGIN_URLS
    print(f"浏览器配置目录：{profile_dir()}")
    print("正在打开浏览器……请在窗口中手动登录需要的平台。")

    renderer = BrowserRenderer(headless=False)
    try:
        context = renderer._ensure()
        for index, url in enumerate(start_urls):
            try:
                if index == 0 and context.pages:
                    page = context.pages[0]
                else:
                    page = context.new_page()
                page.goto(url, wait_until="domcontentloaded", timeout=20_000)
            except Exception as exc:  # noqa: BLE001
                print(f"打开 {url} 失败（可在地址栏手动输入）：{type(exc).__name__}")
        input("登录完成后，回到本终端按回车保存并关闭浏览器……")
    except KeyboardInterrupt:
        print("\n已取消，正在关闭浏览器……")
    finally:
        renderer.close()
    print("登录态已保存。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
