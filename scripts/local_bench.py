"""本地跑分：用 SimpleQA（CSV 列：problem, answer）的子集跑 dsh harness 模式。

调用方式与 harness-bench 一致（dsh --baseurl … --key … prompt <题目>），
每题用独立临时目录、默认 175s 超时，解析 <hb_result> 里的 answer 并做近似判分
（小写归一化后的子串命中，不是官方 GPT 判分，只用于看相对变化）。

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

_HB_RE = re.compile(r"<hb_result>\s*(.*?)\s*</hb_result>", re.S)


def _normalize(text: str) -> str:
    text = (text or "").lower()
    text = re.sub(r"[^\w\u4e00-\u9fff]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _verdict(gold: str, pred: str) -> str:
    p = _normalize(pred)
    g = _normalize(gold)
    if not p:
        return "空答案"
    if not g:
        return "无标准答案"
    if g == p or g in p:
        return "近似正确"
    return "近似错误"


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
    parser = argparse.ArgumentParser(description="用 SimpleQA 子集本地测 dsh")
    parser.add_argument("--csv", required=True, help="SimpleQA CSV 路径")
    parser.add_argument("--limit", type=int, default=10, help="抽多少题")
    parser.add_argument("--seed", type=int, default=2026, help="抽样随机种子")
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
        rows = [r for r in csv.DictReader(fh) if r.get("problem") and r.get("answer")]
    if not rows:
        print("CSV 里没有 problem/answer 行")
        return 2
    rng = random.Random(args.seed)
    picked = rng.sample(rows, min(args.limit, len(rows)))

    out_dir = Path(args.out) if args.out else here / "local_bench_out"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    report_json = out_dir / f"simpleqa_{stamp}.json"
    report_md = out_dir / f"simpleqa_{stamp}.md"
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    counts = {"近似正确": 0, "近似错误": 0, "空答案": 0, "无标准答案": 0}
    for idx, row in enumerate(picked, 1):
        problem = row["problem"].strip()
        gold = row["answer"].strip()
        print(f"[{idx}/{len(picked)}] {problem[:80]}", flush=True)
        answer, elapsed, status = _run_one(
            args.exe,
            args.baseurl,
            args.key,
            problem,
            args.timeout,
            args.firecrawl_max,
        )
        verdict = _verdict(gold, answer) if status == "ok" else "空答案"
        counts[verdict] = counts.get(verdict, 0) + 1
        short_ans = re.sub(r"\s+", " ", answer)[:120]
        print(
            f"    {verdict} | {elapsed:.1f}s | {status} | 答: {short_ans} | 标答: {gold}",
            flush=True,
        )
        results.append(
            {
                "problem": problem,
                "gold": gold,
                "answer": answer,
                "verdict": verdict,
                "status": status,
                "elapsed": round(elapsed, 1),
            }
        )

    total = len(results)
    graded = total - counts["无标准答案"]
    acc = counts["近似正确"] / graded if graded else 0.0
    summary = (
        f"共 {total} 题：近似正确 {counts['近似正确']}，近似错误 {counts['近似错误']}，"
        f"空答案 {counts['空答案']}，近似正确率 {acc:.0%}"
        "（子串近似判分，仅看相对变化）"
    )
    print("\n" + summary)
    report_json.write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [f"# SimpleQA 子集本地跑分（{stamp}）", "", summary, ""]
    for i, r in enumerate(results, 1):
        lines += [
            f"## Q{i}. {r['problem']}",
            f"- 判定：{r['verdict']}（{r['status']}，{r['elapsed']}s）",
            f"- 标准答案：{r['gold']}",
            f"- dsh 答案：{r['answer']}",
            "",
        ]
    report_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"报告：{report_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())