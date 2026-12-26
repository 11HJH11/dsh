from __future__ import annotations

import json

from dsh import harness


def _run_payload(output: str) -> dict:
    block = output.split("<hb_result>", 1)[1].split("</hb_result>", 1)[0].strip()
    return json.loads(block)


def test_resolve_model_failure_still_emits_hb_result(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DSH_ARCHIVE_DIR", str(tmp_path / "runs"))

    def boom(*_args, **_kwargs):
        raise RuntimeError("model gateway down")

    monkeypatch.setattr(harness, "_resolve_model", boom)

    code = harness.run_harness(
        [
            "--baseurl",
            "https://model.example/v1",
            "--key",
            "test-key",
            "prompt",
            "一道测试题",
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert "<hb_result>" in captured.out
    payload = _run_payload(captured.out)
    assert "RuntimeError" in payload["answer"]
    assert "model gateway down" in payload["answer"]
    assert payload["outputs"] == []
    assert payload["trace"].endswith("hb_trace.jsonl")


def test_config_error_still_emits_hb_result(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("DSH_ARCHIVE_DIR", str(tmp_path / "runs"))

    def boom(*_args, **_kwargs):
        raise harness.ConfigError("missing base url")

    monkeypatch.setattr(harness, "Config", _FailingConfig)

    code = harness.run_harness(
        [
            "--baseurl",
            "https://model.example/v1",
            "--key",
            "test-key",
            "prompt",
            "一道测试题",
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    payload = _run_payload(captured.out)
    assert "ConfigError" in payload["answer"]


class _FailingConfig:
    @classmethod
    def from_env(cls):
        raise harness.ConfigError("missing base url")
