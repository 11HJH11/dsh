from __future__ import annotations

from dsh.harness import _archive_result
from dsh.trace import TraceRecorder


def test_trace_recorder_scrubs_secret(tmp_path):
    path = tmp_path / "hb_trace.jsonl"
    recorder = TraceRecorder(path, secrets=["sk-secret-123"])

    recorder.user("请使用 key sk-secret-123")
    recorder.tool(
        "web_fetch",
        {"url": "https://example.com?token=sk-secret-123"},
        "结果中也有 sk-secret-123",
    )
    recorder.close()

    text = path.read_text(encoding="utf-8")
    assert "sk-secret-123" not in text
    assert "***" in text


def test_archive_scrubs_secret(tmp_path, monkeypatch):
    archive_dir = tmp_path / "runs"
    monkeypatch.setenv("DSH_ARCHIVE_DIR", str(archive_dir))

    _archive_result(
        "题干包含 sk-archive-key",
        {"answer": "答案 sk-archive-key", "outputs": [], "trace": ""},
        tmp_path / "missing-trace.jsonl",
        1.0,
        {},
        secret="sk-archive-key",
    )

    prompt = next(archive_dir.rglob("prompt.txt")).read_text(encoding="utf-8")
    result = next(archive_dir.rglob("result.json")).read_text(encoding="utf-8")

    assert "sk-archive-key" not in prompt
    assert "sk-archive-key" not in result
    assert "***" in prompt and "***" in result
