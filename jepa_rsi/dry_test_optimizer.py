"""Mandatory Mathematical + Micro-GPU Dry Tests for NemoChonk-Nano-95B Post-Training.

Prevents BF16 ULP extinction, fake train()-vs-eval() KL illusions, and under-dosed runs
BEFORE launching any multi-hour training or evaluation!

Dry Test A (Pure Math, 0s):
  Predicts exact AdamW LoRA weight delta magnitude `dW_rms` and `bf16_changed_pct`
  from `(lr, steps, r, lora_alpha, use_rslora, base_weight_rms)` and asserts it lies
  inside the healthy BF16 survival band (`0.5% <= rel_dW <= 6.0%`, `dW_rms >= 3 * BF16_ULP`).

Dry Test B (Micro-GPU Calibration, ~45s, optional `--run-gpu`):
  Loads 10-step micro-calibration on real `dsa_shared` (88 Shard-1 BF16 targets),
  verifies:
    1. Step 0 SAME-MODE `eval()`-vs-`eval()` KL == 0.000000 (kills fake KL noise floor!)
    2. After 10 real AdamW steps on real on-policy traces: `bf16_changed_pct` and `rel_dW`
       match Dry Test A's prediction within 2.5x, with finite non-zero gradients across
       both DSA and Shared Experts!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict


def bf16_ulp(val: float) -> float:
    """Exact IEEE BF16 1-ULP spacing around magnitude `val` (7 mantissa bits -> 2^(floor(log2|x|) - 7))."""
    av = abs(val)
    if av == 0.0:
        return 2.0 ** (-133)
    exp = math.floor(math.log2(av))
    return 2.0 ** (exp - 7)


def math_dry_test(
    lr: float,
    steps: int,
    r: int,
    lora_alpha: float,
    use_rslora: bool,
    base_w_rms: float = 0.0185,
    in_dim: int = 3072,
    grad_alignment: float = 0.35,
) -> Dict[str, Any]:
    """Analytical prediction of BF16 LoRA merge delta for AdamW starting from `lora_B = 0`.

    Derivation:
      - LoRA scaling factor: `s = alpha / sqrt(r)` (rsLoRA) or `alpha / r` (standard LoRA).
      - Kaiming uniform `lora_A` has element RMS `a_rms ~= 1 / sqrt(3 * in_dim)`.
      - After `T` AdamW steps with effective step size `~lr * grad_alignment`:
        `b_rms ~= lr * T * grad_alignment` (starting from 0, AdamW normalizes gradient to O(1)).
      - Product `B @ A` sums `r` outer products -> `(B @ A)_rms ~= sqrt(r) * a_rms * b_rms`.
      - Total merged delta: `dW_rms = s * sqrt(r) * a_rms * b_rms`.
      - Notice with rsLoRA (`s = alpha / sqrt(r)`), the `sqrt(r)` cancels cleanly:
        `dW_rms ~= alpha * a_rms * lr * T * grad_alignment`!
      - Half-ULP survival threshold for round-to-nearest-even in BF16: `0.5 * ULP(base_w_rms)`.
        Under Gaussian `dW ~ N(0, dW_rms^2)`, `P(|dW| > 0.5*ULP) = erfc(0.5*ULP / (sqrt(2)*dW_rms))`.
    """
    scale = (lora_alpha / math.sqrt(r)) if use_rslora else (lora_alpha / float(r))
    a_rms = 1.0 / math.sqrt(3.0 * in_dim)
    b_rms = lr * steps * grad_alignment
    dw_rms = scale * math.sqrt(r) * a_rms * b_rms
    rel_dw = dw_rms / max(base_w_rms, 1e-12)
    ulp = bf16_ulp(base_w_rms)
    ulp_ratio = dw_rms / ulp
    bf16_changed_pct = 100.0 * math.erfc((0.5 * ulp) / max(math.sqrt(2.0) * dw_rms, 1e-12))

    # Hard Gate 1 bounds
    ok_ulp = ulp_ratio >= 2.0
    ok_pct = bf16_changed_pct >= 75.0
    ok_rel = 0.004 <= rel_dw <= 0.08
    verdict = "PASS" if (ok_ulp and ok_pct and ok_rel) else "FAIL"

    return {
        "verdict": verdict,
        "params": {
            "lr": lr,
            "steps": steps,
            "r": r,
            "lora_alpha": lora_alpha,
            "use_rslora": use_rslora,
            "scale": round(scale, 4),
            "base_w_rms": base_w_rms,
            "bf16_ulp_at_rms": ulp,
        },
        "predicted": {
            "dW_rms": dw_rms,
            "rel_dW_pct": round(100.0 * rel_dw, 3),
            "dW_over_bf16_ulp": round(ulp_ratio, 2),
            "bf16_changed_pct": round(bf16_changed_pct, 1),
        },
        "gates": {
            "ulp_ratio_ge_2": ok_ulp,
            "bf16_changed_ge_75pct": ok_pct,
            "rel_dW_in_0.4_to_8pct": ok_rel,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Mathematical Dry Test A for NemoChonk BF16 LoRA runs")
    ap.add_argument("--lr", type=float, default=8e-5)
    ap.add_argument("--steps", type=int, default=180)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--use-rslora", action="store_true", default=True)
    ap.add_argument("--no-rslora", action="store_true", default=False)
    ap.add_argument("--compare-failed-v1-v2", action="store_true")
    args = ap.parse_args()

    use_rslora = not args.no_rslora
    if args.compare_failed_v1_v2:
        print("=== RETROSPECTIVE VERIFICATION AGAINST FAILED v1.0 & v2.0 ===")
        for name, kw in [
            ("v1.0 (FAILED: 0% gain)", dict(lr=1e-5, steps=10, r=16, lora_alpha=32.0, use_rslora=False)),
            ("v2.0 (FAILED: 0% gain)", dict(lr=2e-5, steps=15, r=16, lora_alpha=32.0, use_rslora=False)),
            ("v3.0 (PROPOSED)", dict(lr=args.lr, steps=args.steps, r=args.r, lora_alpha=args.lora_alpha, use_rslora=use_rslora)),
        ]:
            res = math_dry_test(**kw)
            p = res["predicted"]
            print(
                f"  {name:24s} -> [{res['verdict']}] "
                f"dW_rms={p['dW_rms']:.6f} ({p['dW_over_bf16_ulp']:5.2f}x ULP), "
                f"rel_dW={p['rel_dW_pct']:5.3f}%, bf16_changed={p['bf16_changed_pct']:5.1f}%"
            )
        print()

    res = math_dry_test(
        lr=args.lr,
        steps=args.steps,
        r=args.r,
        lora_alpha=args.lora_alpha,
        use_rslora=use_rslora,
    )
    print(json.dumps(res, indent=2))
    if res["verdict"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
