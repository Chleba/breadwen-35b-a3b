#!/usr/bin/env python3
"""Concurrent evaluator for the held-out 'Three Nicefy' Creative 3D (Three.js) & Interactive Web HTML benchmark."""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from jepa_rsi.eval_matilda24 import _call_basalt
from jepa_rsi.matilda_graders import verify_matilda_task


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate held-out Creative 3D & Web benchmark.")
    p.add_argument("--suite", default="data/three_nicefy_eval_24.jsonl")
    p.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    p.add_argument("--label", default="v2_0")
    p.add_argument("--out-json", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=6144)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--reasoning-effort", default="high")
    p.add_argument("--jepa-mode", default="off")
    args = p.parse_args()

    tasks = [json.loads(l) for l in open(args.suite, "r", encoding="utf-8") if l.strip()]
    api_base = args.api_base.rstrip("/")
    with urllib.request.urlopen(api_base + "/models", timeout=15) as resp:
        model_name = str(json.loads(resp.read().decode("utf-8"))["data"][0]["id"])
    print(f"[three-nicefy] label={args.label} | model={model_name} | n={len(tasks)} | workers={args.workers}", flush=True)

    t0 = time.perf_counter()

    def _run_one(task: Dict[str, Any]) -> Dict[str, Any]:
        te = dict(task)
        te["max_tokens"] = args.max_tokens
        comp, toks, err = _call_basalt(
            api_base=api_base,
            api_key="",
            model_name=model_name,
            task=te,
            temperature=args.temperature,
            top_p=1.0,
            top_k=0,
            reasoning_effort=args.reasoning_effort,
            timeout_s=360.0,
            jepa_mode=args.jepa_mode,
        )
        vr = verify_matilda_task(task, comp, timeout_s=8.0) if not err else None
        ok = bool(vr and vr.passed)
        return {
            "task_id": task["task_id"],
            "source": task["source"],
            "domain": task["domain"],
            "passed": ok,
            "completion_tokens": toks,
            "code_chars": len(getattr(vr, "code_extracted", "") or "") if vr else 0,
            "error": err or (vr.error if vr else "empty"),
        }

    records: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        records = list(ex.map(_run_one, tasks))

    by_src: Dict[str, List[int]] = collections.defaultdict(list)
    for r in records:
        by_src[r["source"]].append(int(r["passed"]))
    n_pass = sum(int(r["passed"]) for r in records)
    summary = {
        "label": args.label,
        "n": len(records),
        "passed": n_pass,
        "accuracy": round(n_pass / max(1, len(records)), 4),
        "mean_tokens": round(sum(r["completion_tokens"] for r in records) / max(1, len(records)), 1),
        "mean_code_chars": round(sum(r["code_chars"] for r in records) / max(1, len(records)), 1),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "by_source": {k: {"passed": sum(v), "n": len(v), "acc": round(sum(v) / len(v), 4)} for k, v in sorted(by_src.items())},
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8")
    print(f"[three-nicefy:{args.label}] {n_pass}/{len(records)} ({summary['accuracy']*100:.1f}%) | {summary['by_source']} | {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
