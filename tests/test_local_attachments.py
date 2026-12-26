from __future__ import annotations

from dsh.agent import _user_message
from dsh.local_attachments import collect_local_images


def test_collect_local_images_as_data_uri(tmp_path):
    (tmp_path / "a.png").write_bytes(b"\x89PNG\r\n fake-bytes")
    (tmp_path / "note.txt").write_text("not an image", encoding="utf-8")

    uris = collect_local_images(tmp_path)

    assert len(uris) == 1
    assert uris[0].startswith("data:image/png;base64,")


def test_collect_ignores_hidden_and_sorts(tmp_path):
    (tmp_path / "b.jpg").write_bytes(b"jpeg")
    (tmp_path / "a.png").write_bytes(b"png")
    (tmp_path / ".secret.png").write_bytes(b"hidden")

    uris = collect_local_images(tmp_path)

    assert len(uris) == 2
    # 文件名排序后 a.png 在前，MIME 与扩展名对应。
    assert uris[0].startswith("data:image/png;")
    assert uris[1].startswith("data:image/jpeg;")


def test_collect_missing_directory(tmp_path):
    assert collect_local_images(tmp_path / "not-exist") == []


def test_user_message_uses_local_images_without_online():
    msg = _user_message("请看附件", ["data:image/png;base64,AAAA"])

    assert isinstance(msg["content"], list)
    assert msg["content"][0] == {"type": "text", "text": "请看附件"}
    assert msg["content"][1]["image_url"]["url"].startswith("data:image/png;")


def test_online_images_take_precedence_over_local():
    msg = _user_message(
        "![题面图](https://example.com/a.png)",
        ["data:image/png;base64,BBBB"],
    )

    urls = [
        block["image_url"]["url"]
        for block in msg["content"]
        if block.get("type") == "image_url"
    ]
    assert urls == ["https://example.com/a.png"]
