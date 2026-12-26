"""本地跑分：用 SimpleQA（CSV 列：problem, answer）的子集跑 dsh harness 模式。

调用方式与 harness-bench 一致（dsh --baseurl … --key … prompt <题目>），
每题用独立临时目录、默认 175s 超时，解析 <hb_result> 里的 answer，
并用模型本身做 LLM 判分（正确/错误/未作答），只用于看改动前后的相对变化，
不预测 Final2024 的成绩。

需要自己的模型凭据（平台凭据只随 runner 下发，本地拿不到）：
  --baseurl / --key  或环境变量 DSH_BASE_URL / DSH_API_KEY

示例（10 题，Firecrawl 每题最多 3 次搜索 ≈ 每题 ≤6 credits）：
  .venv\\Scripts\\python.exe scripts\\local_bench.py ^
      --csv simpleqa_test_set.csv ^
      --limit 10 --seed 2026 --baseurl https://api.deepseek.com --key sk-xxx --firecrawl-max 3
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import subprocess
import tempfile
import time
from pathlib import Path

import httpx

_HB_RE = re.compile(r"<hb_result>\s*(.*?)\s*</hb_result>", re.S)


def _normalize(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^\w\u4e00-\u9fff]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _verdict(gold: str, pred: str) -> str:
    p = _normalize(pred)
    g = _normalize(gold)
    if not p:
        return "未作答"
    if not g:
        return "无标准答案"
    if g == p or g in p:
        return "正确"
    return "错误"


def _discover_model(baseurl: str, key: str) -> str:
    try:
        r = httpx.get(
            baseurl.rstrip("/") + "/models",
            headers={"Authorization": f"Bearer {key}"},
            timeout=10,
        )
        if r.status_code == 200:
            ids = [m.get("id") for m in r.json().get("data", []) if m.get("id")]
            if ids:
                return str(ids[0])
    except Exception:
        pass
    return "deepseek-chat"


def _llm_grade(
    baseurl: str, key: str, model: str, problem: str, gold: str, pred: str
) -> str | None:
    """参考 SimpleQA 的 GPT 判分做法：让模型判 正确/错误/未作答；失败返回 None 走启发式。"""
    if not pred.strip():
        return "未作答"
    prompt = (
        "You are grading answers to a short factual question.\n"
        f"Question: {problem}\n"
        f"Gold answer: {gold}\n"
        f"Predicted answer: {pred}\n\n"
        "Does the predicted answer contain the gold answer (allow for typos, "
        "partial names, extra explanation, or equivalent wording)? "
        "Reply with exactly one word: CORRECT, INCORRECT, or NOT_ATTEMPTED."
    )
    try:
        r = httpx.post(
            baseurl.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 300,
            },
            timeout=60,
        )
        if r.status_code != 200:
            return None
        message = r.json()["choices"][0]["message"]
        # 推理模型可能把关键词先说在 reasoning_content 里，content 为空时一并兜底。
        content = (message.get("content") or "").upper()
        text = content if content.strip() else (message.get("reasoning_content") or "").upper()
    except Exception:
        return None
    matches = re.findall(r"NOT[_ ]ATTEMPTED|INCORRECT|CORRECT", text)
    if not matches:
        return None
    last = matches[-1].replace(" ", "_")
    if last == "NOT_ATTEMPTED":
        return "未作答"
    if last == "INCORRECT":
        return "错误"
    return "正确"


def _run_one(
    exe: str,
    baseurl: str,
    key: str,
    problem: str,
    timeout: float,
    firecrawl_max: int,
) -> tuple[str, float, str]:
    """返回 (answer, elapsed, status)。"""
    tmpdir = tempfile.mkdtemp(prefix="dsh_local_")
    env = os.environ.copy()
    if firecrawl_max > 0:
        env["DSH_FIRECRAWL_SEARCH_MAX"] = str(firecrawl_max)
    cmd = [exe, "--baseurl", baseurl, "--key", key, "prompt", problem]
    started = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            cwd=tmpdir,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        elapsed = time.monotonic() - started
        match = _HB_RE.search(proc.stdout or "")
        if not match:
            return "", elapsed, f"未解析到 hb_result（exit={proc.returncode}）"
        try:
            payload = json.loads(match.group(1))
        except ValueError:
            return "", elapsed, "hb_result 不是合法 JSON"
        return str(payload.get("answer") or ""), elapsed, "ok"
    except subprocess.TimeoutExpired:
        return "", time.monotonic() - started, "超时（被本脚本强杀）"
    except OSError as exc:
        return "", time.monotonic() - started, f"启动失败：{exc}"


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="用本地 CSV（problem/answer）子集测 dsh")
    parser.add_argument("--csv", required=True, help="CSV 路径（需含 problem 列，可含 answer）")
    parser.add_argument("--limit", type=int, default=10, help="抽多少题")
    parser.add_argument("--seed", type=int, default=2026, help="抽样随机种子")
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="跳过题干里带 markdown 图片 ![...](...) 的题（本地图片链接失效时用）",
    )
    parser.add_argument(
        "--exe", default=str(here / ".venv" / "Scripts" / "dsh.exe")
    )
    parser.add_argument("--baseurl", default=os.environ.get("DSH_BASE_URL", ""))
    parser.add_argument("--key", default=os.environ.get("DSH_API_KEY", ""))
    parser.add_argument("--timeout", type=float, default=175.0)
    parser.add_argument(
        "--firecrawl-max",
        type=int,
        default=3,
        help="每题 Firecrawl 搜索次数上限（0=不限）；3 次约 6 credits/题",
    )
    parser.add_argument("--out", default="", help="报告输出前缀（默认写到 local_bench_out/）")
    args = parser.parse_args(argv)

    if not args.baseurl or not args.key:
        print(
            "缺少模型凭据：请加 --baseurl <模型地址> --key <你的Key>，"
            "或设环境变量 DSH_BASE_URL / DSH_API_KEY。\n"
            "（harness-bench 的临时凭据只在它自己的运行期里，本地脚本拿不到。）"
        )
        return 2
    if not Path(args.exe).exists():
        print(f"找不到 dsh 可执行文件：{args.exe}")
        return 2

    with open(args.csv, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if (r.get("problem") or "").strip()]
    if args.text_only:
        rows = [r for r in rows if "![" not in r["problem"]]
    if not rows:
        print("CSV 里没有可用的 problem 行")
        return 2
    if args.limit >= len(rows):
        picked = rows  # 题量不超过 limit 时保持原顺序
    else:
        rng = random.Random(args.seed)
        picked = rng.sample(rows, args.limit)

    out_dir = Path(args.out) if args.out else here / "local_bench_out"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    report_json = out_dir / f"bench_{stamp}.json"
    report_md = out_dir / f"bench_{stamp}.md"
    out_dir.mkdir(parents=True, exist_ok=True)

    total = len(picked)
    results: list[dict] = []
    counts = {"正确": 0, "错误": 0, "未作答": 0, "无标准答案": 0}
    model = _discover_model(args.baseurl, args.key)
    print(f"判分模型：{model}", flush=True)
    for idx, row in enumerate(picked, 1):
        problem = row["problem"].strip()
        gold = (row.get("answer") or "").strip()
        old_answer = (row.get("old_answer") or "").strip()
        case = (row.get("case") or f"Q{idx}").strip()
        print(f"[{idx}/{total}] {case} {problem[:70]}", flush=True)
        answer, elapsed, status = _run_one(
            args.exe,
            args.baseurl,
            args.key,
            problem,
            args.timeout,
            args.firecrawl_max,
        )
        if status != "ok":
            verdict = "未作答"
        elif not gold:
            verdict = "无标准答案"
        else:
            verdict = (
                _llm_grade(args.baseurl, args.key, model, problem, gold, answer)
                or _verdict(gold, answer)
            )
        counts[verdict] = counts.get(verdict, 0) + 1
        short_ans = re.sub(r"\s+", " ", answer)[:120]
        print(
            f"    {verdict} | {elapsed:.1f}s | {status} | 答: {short_ans} | 标答: {gold}",
            flush=True,
        )
        if old_answer:
            short_old = re.sub(r"\s+", " ", old_answer)[:120]
            print(f"    旧答案: {short_old}", flush=True)
        results.append(
            {
                "case": case,
                "problem": problem,
                "gold": gold,
                "old_answer": old_answer,
                "answer": answer,
                "verdict": verdict,
                "status": status,
                "elapsed": round(elapsed, 1),
            }
        )

    total = len(results)
    graded = total - counts["无标准答案"]
    acc = counts["正确"] / graded if graded else 0.0
    if graded:
        summary = (
            f"共 {total} 题：正确 {counts['正确']}，错误 {counts['错误']}，"
            f"未作答 {counts['未作答']}，无标准答案 {counts['无标准答案']}，"
            f"正确率 {acc:.0%}（LLM 判分，仅看相对变化，不等于 Final2024 成绩）"
        )
    else:
        answered = total - counts["未作答"]
        summary = (
            f"共 {total} 题：无标准答案（只能人工对照旧答案），"
            f"有答案 {answered}，未作答 {counts['未作答']}"
        )
    print("\n" + summary)
    report_json.write_text(
        json.dumps(
            {"summary": summary, "results": results},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    lines = [f"# 本地跑分报告（{stamp}）", "", summary, ""]
    for i, r in enumerate(results, 1):
        case = r.get("case") or f"Q{i}"
        lines += [
            f"## {case}. {r['problem']}",
            f"- 判定：{r['verdict']}（{r['status']}，{r['elapsed']}s）",
            f"- 标准答案：{r['gold']}",
            f"- 旧答案：{r['old_answer']}",
            f"- 新答案：{r['answer']}",
            "",
        ]
    report_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"报告：{report_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())