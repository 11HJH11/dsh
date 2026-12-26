from __future__ import annotations

import json

from dsh.harness import _hard_timeout_result


def test_hard_timeout_result_is_valid_submission(tmp_path):
    trace = tmp_path / "hb_trace.jsonl"
    payload = _hard_timeout_result(trace)

    serialized = json.dumps(payload, ensure_ascii=False)

    assert "硬时限" in serialized
    assert payload["outputs"] == []
    assert payload["trace"].endswith("hb_trace.jsonl")
