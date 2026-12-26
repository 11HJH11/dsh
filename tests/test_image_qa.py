from __future__ import annotations

import io

import httpx
import pytest
from PIL import Image

from dsh.config import Config
from dsh.tools import image_qa as image_qa_module
from dsh.tools.image_qa import (
    HttpImageDownloader,
    ImageFetchError,
    ImageQATool,
    optimize_for_vision,
)


def make_config(**overrides) -> Config:
    values = {
        "api_key": "test-key",
        "base_url": "https://example.com",
        "model": "m",
        "max_steps": 4,
        "request_timeout": 5.0,
        "search_timeout": 9.0,
        "fetch_timeout": 14.0,
        "search_backend": "auto",
        "searxng_url": None,
        "allow_private_network": False,
        "max_fetch_chars": 2500,
        "max_download_bytes": 2_000_000,
        "max_tool_chars": 16_000,
    }
    values.update(overrides)
    return Config(**values)


PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"0" * 32


def make_tool(downloader=None, analyzer=None) -> ImageQATool:
    return ImageQATool(
        make_config(),
        downloader=downloader,
        analyzer=analyzer,
    )


def test_image_qa_success_returns_vision_text():
    captured = {}

    def downloader(url, page_url):
        captured["url"] = url
        captured["referer"] = page_url
        return PNG_BYTES, "image/png"

    def analyzer(data_url, question):
        captured["data_url"] = data_url
        captured["question"] = question
        return "第一名：示例昵称"

    tool = make_tool(downloader, analyzer)
    result = tool.run(
        url="https://cdn.example.com/rank.png",
        question="读出榜首昵称",
        page_url="https://weibo.com/post/1",
    )

    assert result.ok
    assert "示例昵称" in result.content
    assert captured["url"] == "https://cdn.example.com/rank.png"
    assert captured["referer"] == "https://weibo.com/post/1"
    assert captured["data_url"].startswith("data:image/png;base64,")
    assert "榜首昵称" in captured["question"]
    tool.close()


def test_image_qa_requires_question():
    called = False

    def downloader(url, page_url):
        nonlocal called
        called = True
        return PNG_BYTES, "image/png"

    tool = make_tool(downloader, lambda d, q: "x")
    result = tool.run(url="https://cdn.example.com/a.png", question="  ")

    assert not result.ok
    assert "question" in result.content
    assert called is False
    tool.close()


def test_image_qa_blocks_private_url():
    called = False

    def downloader(url, page_url):
        nonlocal called
        called = True
        return PNG_BYTES, "image/png"

    tool = make_tool(downloader, lambda d, q: "x")
    result = tool.run(url="http://127.0.0.1:9000/secret.png", question="读数字")

    assert not result.ok
    assert called is False
    tool.close()


def test_download_failure_does_not_call_vision():
    analyzed = False

    def downloader(url, page_url):
        raise ImageFetchError("HTTP 403")

    def analyzer(data_url, question):
        nonlocal analyzed
        analyzed = True
        return "不应到达"

    tool = make_tool(downloader, analyzer)
    result = tool.run(url="https://cdn.example.com/a.png", question="读昵称")

    assert not result.ok
    assert "图片下载失败" in result.content
    assert "403" in result.content
    assert analyzed is False
    tool.close()


def test_vision_failure_degrades_safely():
    def downloader(url, page_url):
        return PNG_BYTES, "image/png"

    def analyzer(data_url, question):
        raise RuntimeError("model does not support image input")

    tool = make_tool(downloader, analyzer)
    result = tool.run(url="https://cdn.example.com/a.png", question="读昵称")

    assert not result.ok
    assert "图片识别失败" in result.content
    assert "不要重复识别" in result.content
    tool.close()


def test_http_downloader_sends_referer_and_detects_image(monkeypatch):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["referer"] = request.headers.get("referer")
        return httpx.Response(200, headers={"content-type": "image/png"}, content=PNG_BYTES)

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(
        image_qa_module,
        "build_client",
        lambda timeout, proxy=None: httpx.Client(transport=transport),
    )

    downloader = HttpImageDownloader(make_config())
    data, mime = downloader(
        "https://img.example.com/a.png", page_url="https://example.com/post"
    )

    assert data == PNG_BYTES
    assert mime == "image/png"
    assert seen["referer"] == "https://example.com/"
    downloader.close()


def test_http_downloader_rejects_non_image(monkeypatch):
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, headers={"content-type": "text/html"}, content=b"<html>blocked</html>"
        )
    )
    monkeypatch.setattr(
        image_qa_module,
        "build_client",
        lambda timeout, proxy=None: httpx.Client(transport=transport),
    )

    downloader = HttpImageDownloader(make_config())
    with pytest.raises(ImageFetchError, match="不是可识别的图片"):
        downloader("https://img.example.com/a", None)
    downloader.close()


def test_http_downloader_enforces_size_limit(monkeypatch):
    monkeypatch.setenv("DSH_IMAGE_MAX_BYTES", "16")
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200, headers={"content-type": "image/png"}, content=PNG_BYTES
        )
    )
    monkeypatch.setattr(
        image_qa_module,
        "build_client",
        lambda timeout, proxy=None: httpx.Client(transport=transport),
    )

    downloader = HttpImageDownloader(make_config())
    with pytest.raises(ImageFetchError, match="大小上限"):
        downloader("https://img.example.com/big.png", None)
    downloader.close()


def _png(size: tuple[int, int], mode: str = "RGB", color=(200, 40, 40, 255)) -> bytes:
    image = Image.new(mode, size, color if mode == "RGBA" else color[:3])
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_optimize_downscales_large_image_to_jpeg():
    raw = _png((3000, 2000))
    encoded, mime = optimize_for_vision(raw, "image/png")

    assert mime == "image/jpeg"
    with Image.open(io.BytesIO(encoded)) as result:
        assert result.format == "JPEG"
        assert max(result.size) <= 1600
        # 等比缩放，宽高比基本不变。
        assert abs(result.size[0] / result.size[1] - 3000 / 2000) < 0.02


def test_optimize_does_not_upscale_small_image():
    raw = _png((200, 100))
    encoded, _ = optimize_for_vision(raw, "image/png")

    with Image.open(io.BytesIO(encoded)) as result:
        assert result.size == (200, 100)


def test_optimize_flattens_transparency_to_white():
    raw = _png((300, 200), mode="RGBA", color=(0, 0, 0, 0))
    encoded, mime = optimize_for_vision(raw, "image/png")

    assert mime == "image/jpeg"
    with Image.open(io.BytesIO(encoded)) as result:
        assert result.mode == "RGB"


def test_optimize_returns_original_on_corrupt_bytes():
    bad = b"this is not an image"
    assert optimize_for_vision(bad, "image/png") == (bad, "image/png")


def test_tool_optimizes_before_sending_to_vision():
    raw = _png((2000, 1000))
    captured: dict[str, str] = {}

    def analyzer(data_url: str, question: str) -> str:
        captured["data_url"] = data_url
        return "榜首：示例"

    tool = ImageQATool(
        make_config(),
        downloader=lambda url, page_url: (raw, "image/png"),
        analyzer=analyzer,
    )
    result = tool.run(url="https://cdn.example.com/chart.png", question="读数值")

    assert result.ok
    assert captured["data_url"].startswith("data:image/jpeg;base64,")
    tool.close()


def test_tool_keeps_original_when_optimizer_raises():
    raw = _png((100, 100))
    captured: dict[str, str] = {}

    def boom(data: bytes, mime: str):
        raise RuntimeError("optimize failed")

    def analyzer(data_url: str, question: str) -> str:
        captured["data_url"] = data_url
        return "ok"

    tool = ImageQATool(
        make_config(),
        downloader=lambda url, page_url: (raw, "image/png"),
        analyzer=analyzer,
        optimizer=boom,
    )
    result = tool.run(url="https://cdn.example.com/a.png", question="读数值")

    assert result.ok
    assert captured["data_url"].startswith("data:image/png;base64,")
    tool.close()


def test_same_image_and_question_is_served_from_cache():
    analyzer_calls = 0

    def analyzer(data_url: str, question: str) -> str:
        nonlocal analyzer_calls
        analyzer_calls += 1
        return "榜首昵称：甲"

    tool = make_tool(lambda url, page_url: (PNG_BYTES, "image/png"), analyzer)
    first = tool.run(url="https://cdn.example.com/rank.png", question="读榜首")
    second = tool.run(url="https://cdn.example.com/rank.png", question="读榜首")

    assert first.ok and second.ok
    assert analyzer_calls == 1
    assert "甲" in second.content
    assert "缓存" in second.summary
    tool.close()


def test_different_question_is_not_cached():
    analyzer_calls = 0

    def analyzer(data_url: str, question: str) -> str:
        nonlocal analyzer_calls
        analyzer_calls += 1
        return question

    tool = make_tool(lambda url, page_url: (PNG_BYTES, "image/png"), analyzer)
    tool.run(url="https://cdn.example.com/rank.png", question="读榜首")
    tool.run(url="https://cdn.example.com/rank.png", question="读第二名")

    assert analyzer_calls == 2
    tool.close()


def test_inline_attachment_short_circuits_without_download_or_vision():
    download_calls = 0
    vision_calls = 0

    def downloader(url, page_url):
        nonlocal download_calls
        download_calls += 1
        return PNG_BYTES, "image/png"

    def analyzer(data_url, question):
        nonlocal vision_calls
        vision_calls += 1
        return "不应调用视觉"

    tool = ImageQATool(
        make_config(),
        downloader=downloader,
        analyzer=analyzer,
        inline_urls=["https://cdn.example.com/attach.png?sign=abc&expires=1"],
    )
    # 模型回传时丢掉了签名 query，仍应按 host+path 识别为同一题面附件。
    result = tool.run(url="https://cdn.example.com/attach.png", question="读图中数字")

    assert result.ok
    assert "题目直接附带" in result.content
    assert download_calls == 0
    assert vision_calls == 0
    tool.close()


def test_set_inline_urls_updates_short_circuit_set():
    tool = make_tool(lambda url, page_url: (PNG_BYTES, "image/png"), lambda d, q: "x")
    tool.set_inline_urls(["https://cdn.example.com/other.png"])
    result = tool.run(url="https://cdn.example.com/other.png", question="读字段")
    assert result.ok
    assert "题目直接附带" in result.content
    tool.close()
