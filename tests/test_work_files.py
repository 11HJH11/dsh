from __future__ import annotations

from pathlib import Path

import pytest

from dsh.answer_outputs import (
    extract_output_path,
    is_placeholder_answer,
    materialize_missing_output,
)
from dsh.tools.read_file import ListFilesTool, ReadFileTool
from dsh.tools.write_file import FileOutputs, WriteFileTool


def test_write_output_uses_absolute_path_and_keeps_full_text(tmp_path: Path):
    outputs = FileOutputs()
    tool = WriteFileTool(tmp_path, outputs)

    result = tool.run(path="answer.txt", content="榜首：测试用户\n年龄：23", description="结果")

    assert result.ok
    target = tmp_path / "answer.txt"
    assert target.is_file()
    item = outputs.list()[0]
    assert Path(item["path"]).is_absolute()
    assert item["path"].endswith("answer.txt")
    assert "榜首" not in item["content"] or len(item["content"]) <= 80
    assert "测试用户" in outputs.last_text()


def test_write_same_path_updates_single_output(tmp_path: Path):
    outputs = FileOutputs()
    tool = WriteFileTool(tmp_path, outputs)

    tool.run(path="a.txt", content="第一版")
    tool.run(path="a.txt", content="第二版正文")

    items = outputs.list()
    assert len(items) == 1
    assert outputs.last_text() == "第二版正文"
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "第二版正文"


def test_write_rejects_traversal_and_hidden(tmp_path: Path):
    outputs = FileOutputs()
    tool = WriteFileTool(tmp_path, outputs)

    assert not tool.run(path="../evil.txt", content="x").ok
    assert not tool.run(path=".env", content="x").ok
    assert outputs.list() == []


def test_read_file_returns_text(tmp_path: Path):
    (tmp_path / "data.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    tool = ReadFileTool(tmp_path)

    result = tool.run(path="data.csv")

    assert result.ok
    assert "a,b" in result.content


def test_read_file_missing_directory_and_unsafe(tmp_path: Path):
    (tmp_path / "sub").mkdir()
    tool = ReadFileTool(tmp_path)

    assert not tool.run(path="missing.txt").ok
    assert not tool.run(path="sub").ok
    assert not tool.run(path="../outside.txt").ok
    assert not tool.run(path=".env").ok
    assert not tool.run(path=str(tmp_path / "data.csv")).ok


def test_read_binary_file_rejected(tmp_path: Path):
    (tmp_path / "blob.dat").write_bytes(b"\x00\x01\x02\x00binary")
    result = ReadFileTool(tmp_path).run(path="blob.dat")
    assert not result.ok
    assert "二进制" in result.content


def test_list_files_hides_trace_and_hidden(tmp_path: Path):
    (tmp_path / "answer.txt").write_text("x", encoding="utf-8")
    (tmp_path / "hb_trace.jsonl").write_text("{}", encoding="utf-8")
    (tmp_path / ".secret").write_text("x", encoding="utf-8")
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "r.md").write_text("x", encoding="utf-8")

    result = ListFilesTool(tmp_path).run()

    assert result.ok
    assert "answer.txt" in result.content
    assert "reports/" in result.content
    assert "hb_trace.jsonl" not in result.content
    assert ".secret" not in result.content


@pytest.mark.parametrize(
    "text,expected",
    [
        ("", True),
        ("   ", True),
        ("（模型未返回有效内容）", True),
        ("模型调用失败：timeout", True),
        ("执行过程中出现错误：RuntimeError", True),
        ("42", False),
        ("答案是 2024 年", False),
    ],
)
def test_is_placeholder_answer(text: str, expected: bool):
    assert is_placeholder_answer(text) is expected


def test_extract_output_filename_patterns(tmp_path: Path):
    assert extract_output_path("请把结果写入 answer.txt", tmp_path).name == "answer.txt"
    nested = extract_output_path("保存到 reports/final.md", tmp_path)
    assert nested is not None
    assert nested.relative_to(tmp_path).as_posix() == "reports/final.md"
    assert extract_output_path("写入 结果.csv", tmp_path).name == "结果.csv"
    # 读取附件不是输出指令。
    assert extract_output_path("请先读取 data.csv 再作答", tmp_path) is None
    # 穿越路径不允许。
    assert extract_output_path("写入 ../evil.txt", tmp_path) is None


def test_materialize_writes_missing_required_file(tmp_path: Path):
    outputs = FileOutputs()

    path = materialize_missing_output(
        "请将最终名单保存为 result.txt", "榜首：测试用户", tmp_path, outputs
    )

    assert path is not None
    assert Path(path).is_absolute()
    assert (tmp_path / "result.txt").read_text(encoding="utf-8") == "榜首：测试用户"
    assert outputs.list()[0]["path"].endswith("result.txt")
    assert outputs.last_text() == "榜首：测试用户"


def test_materialize_skips_when_outputs_exist(tmp_path: Path):
    outputs = FileOutputs()
    outputs.add(str(tmp_path / "a.txt"), "已有产物", "正文")

    assert (
        materialize_missing_output("写入 answer.txt", "答案", tmp_path, outputs) is None
    )
    assert not (tmp_path / "answer.txt").exists()


def test_materialize_skips_placeholder_answer(tmp_path: Path):
    outputs = FileOutputs()

    result = materialize_missing_output(
        "写入 answer.txt", "（模型未返回有效内容）", tmp_path, outputs
    )

    assert result is None
    assert outputs.list() == []
    assert not (tmp_path / "answer.txt").exists()


def test_materialize_does_not_overwrite_existing_attachment(tmp_path: Path):
    (tmp_path / "result.txt").write_text("原始附件内容", encoding="utf-8")
    outputs = FileOutputs()

    result = materialize_missing_output(
        "把答案写入 result.txt", "新答案", tmp_path, outputs
    )

    assert result is None
    assert (tmp_path / "result.txt").read_text(encoding="utf-8") == "原始附件内容"
    assert outputs.list() == []
