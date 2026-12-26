#!/usr/bin/env python3
"""Unified v5.4 / v6.0 Rewards: Goldilocks Deadzone Hinge, Anti-Loop Detector & Dr. GRPO Advantages.

Supports BOTH:
  - Qwen4 Basalt pipeline (`compute_v54_reward`, `compute_dr_grpo_advantages`)
  - Universal / NemoChonk pipeline (`goldilocks_v54_reward`, `dr_grpo_advantages`, `RewardBreakdown`,
    `is_concise_sft_candidate`)
  - BOTH `<think>...</think>` (Qwen/DeepSeek) AND `[THINK]...[/THINK]` (Mistral Tekken v15).

The 3-zone Goldilocks Deadzone Hinge:
  1. [0%, 70%] of token budget B:   0.00 penalty  (full freedom to reason deeply!)
  2. (70%, 95%) of token budget B:  -soft_max * ((frac - 0.70) / 0.25)^2  (gentle budget clock)
  3. >= 95% of budget OR unclosed `<think>`/`[THINK]`: -cap_penalty (-0.35)
Plus an explicit Anti-Loop detector (-0.20) for repeated 8-grams or excessive second-guessing resets.
"""

from __future__ import annotations

import collections
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from jepa_rsi.verifier import split_thinking

_RESET_PHRASE_RE = re.compile(
    r"\b("
    r"wait,?\s+let\s+me|"
    r"wait\s+a\s+(?:sec|second|minute|moment)|"
    r"let(?:'s|s|\s+us|\s+me)\s+(?:double[\s-]?check|re[\s-]?check|re[\s-]?verify|verify\s+again|check\s+again|start\s+over)|"
    r"hold\s+on,?\s+let\s+me|"
    r"actually,?\s+let\s+me"
    r")\b",
    flags=re.IGNORECASE,
)

_WORD_RE = re.compile(r"[A-Za-z0-9_']+")


@dataclass
class RewardBreakdown:
    total: float
    base_pass: float
    format_bonus: float
    hinge_penalty: float
    loop_penalty: float
    truncated: bool
    loop_detected: bool
    length_ratio: float


def strip_think_tags(think_text: str) -> str:
    s = think_text
    for tag in ("<think>", "</think>", "[THINK]", "[/THINK]"):
        s = s.replace(tag, " ")
    return s.strip()


def has_unclosed_think(completion: str) -> bool:
    if not completion:
        return False
    if "<think>" in completion and "</think>" not in completion:
        return True
    if "[THINK]" in completion and "[/THINK]" not in completion:
        return True
    return False


def detect_thinking_loop(
    completion: str,
    ngram_n: int = 8,
    max_ngram_repeats: int = 4,
    max_reset_phrases: int = 4,
) -> Tuple[bool, str]:
    """Detect degenerate repetition or obsessive second-guessing loops inside `<think>`/`[THINK]`."""
    think_txt, _ = split_thinking(completion)
    body = strip_think_tags(think_txt if think_txt else completion)
    if len(body) < 180:
        return False, ""

    # 1. Second-guessing reset loop count
    resets = len(_RESET_PHRASE_RE.findall(body))
    if resets >= max_reset_phrases:
        return True, f"reset_loop:{resets}"

    # 2. Repeated word 8-gram detector (catches circular verification/grid re-listing)
    words = _WORD_RE.findall(body.lower())
    if len(words) >= ngram_n * max_ngram_repeats:
        counts = collections.Counter(
            tuple(words[i : i + ngram_n]) for i in range(len(words) - ngram_n + 1)
        )
        top_gram, top_cnt = counts.most_common(1)[0]
        if top_cnt >= max_ngram_repeats:
            return True, f"ngram_loop:{top_cnt}:{' '.join(top_gram[:4])}"

    return False, ""


def compute_v54_reward(
    task: Dict[str, Any],
    completion: str,
    passed: bool,
    n_tokens: int,
    max_tokens: int,
    *,
    format_bonus: float = 0.05,
    deadzone_knee: float = 0.70,
    soft_max_pen: float = 0.12,
    cap_penalty: float = 0.35,
    loop_penalty: float = 0.20,
) -> Tuple[float, Dict[str, Any]]:
    """Compute Goldilocks deadzone hinge + anti-loop shaped reward (Qwen4 Basalt API)."""
    from jepa_rsi.stage1_rsi_v2 import shaped_reward

    base_rew = shaped_reward(task, completion, passed, format_bonus=format_bonus)
    max_tok = max(1, int(max_tokens))
    frac = float(n_tokens) / float(max_tok)
    unclosed_think = has_unclosed_think(completion)
    hit_cap = (frac >= 0.95) or unclosed_think

    len_pen = 0.0
    if hit_cap:
        len_pen = float(cap_penalty)
    elif frac > deadzone_knee:
        span = max(1e-4, 0.95 - deadzone_knee)
        t = min(1.0, (frac - deadzone_knee) / span)
        len_pen = float(soft_max_pen) * (t * t)

    looped, loop_reason = detect_thinking_loop(completion)
    l_pen = float(loop_penalty) if looped else 0.0

    total = float(base_rew - len_pen - l_pen)
    info = {
        "base_rew": round(base_rew, 4),
        "frac": round(frac, 4),
        "hit_cap": hit_cap,
        "unclosed_think": unclosed_think,
        "len_pen": round(len_pen, 4),
        "looped": looped,
        "loop_reason": loop_reason,
        "loop_pen": round(l_pen, 4),
        "total_rew": round(total, 4),
    }
    return total, info


def goldilocks_v54_reward(
    task: Dict[str, Any],
    completion: str,
    passed: bool,
    completion_tokens: int,
    max_tokens: int,
    *,
    knee: float = 0.70,
    hard_cap_frac: float = 0.95,
    soft_max_pen: float = 0.12,
    hard_cap_pen: float = 0.35,
    loop_pen: float = 0.20,
    format_bonus: float = 0.04,
    mode: str = "standard",
) -> RewardBreakdown:
    """Compute the Universal v5.4 / v2.0 Goldilocks Deadzone Hinge + Anti-Loop reward.

    Modes:
      - `standard`: v5.4 0-70% deadzone, -0.12 soft clock, -0.35 cap-hit, -0.20 loop.
      - `decisive_v2`: Forensic-tuned for NemoChonk-95B's `[THINK]` spiral failure mode:
        rewards decisive concise `[/THINK]` closure (`+0.15` bonus when correct & <=55% budget,
        tapering smoothly to `0.0` at 80%), hard `-0.60` penalty for `truncated_in_think` / cap-hit,
        `-0.25` for repetition/reset loops. Creates sharp variance whenever any rollout spirals!
    """
    base_pass = 1.0 if passed else 0.0
    budget = max(1, int(max_tokens))
    ratio = float(completion_tokens) / float(budget)
    unclosed = has_unclosed_think(completion)
    truncated = (ratio >= hard_cap_frac) or unclosed

    if mode == "decisive_v2":
        if truncated:
            hinge = -0.60
        elif passed:
            if ratio <= 0.55:
                hinge = 0.15
            elif ratio <= 0.80:
                hinge = 0.15 * max(0.0, (0.80 - ratio) / 0.25)
            else:
                span = max(1e-6, hard_cap_frac - 0.80)
                frac = min(1.0, (ratio - 0.80) / span)
                hinge = -0.12 * (frac * frac)
        else:
            # Wrong but closed `[/THINK]` cleanly: mild clock only near cap (far better than -0.60 spiral!)
            if ratio > 0.80:
                span = max(1e-6, hard_cap_frac - 0.80)
                frac = min(1.0, (ratio - 0.80) / span)
                hinge = -0.15 * (frac * frac)
            else:
                hinge = 0.0
        loop_flag, _ = detect_thinking_loop(completion, max_ngram_repeats=3, max_reset_phrases=3)
        l_pen = -0.25 if loop_flag else 0.0
    else:
        if truncated:
            hinge = -abs(hard_cap_pen)
        elif ratio > knee:
            span = max(1e-6, hard_cap_frac - knee)
            frac = min(1.0, (ratio - knee) / span)
            hinge = -abs(soft_max_pen) * (frac * frac)
        else:
            hinge = 0.0
        loop_flag, _ = detect_thinking_loop(completion)
        l_pen = -abs(loop_pen) if loop_flag else 0.0

    # Small clean-format bonus ONLY when not truncated and visible answer is non-empty
    _, ans = split_thinking(completion)
    f_bonus = 0.0
    if not truncated and ans.strip():
        vtype = str(task.get("domain") or task.get("verifier_type") or "")
        if vtype in ("math_boxed", "math_numeric", "finqa_scalar", "exact_boxed", "exact_clean"):
            if "\\boxed{" in ans:
                f_bonus = format_bonus
        elif vtype in ("zebralogic", "zebralogic_csp", "knights_knaves"):
            if "```json" in ans.lower() or "{" in ans:
                f_bonus = format_bonus
        elif vtype in ("python_assert", "python_io", "rust_test", "glsl_shader", "threejs_node", "web_creative_html"):
            if "```" in ans:
                f_bonus = format_bonus
        else:
            f_bonus = format_bonus

    total = base_pass + f_bonus + hinge + l_pen
    return RewardBreakdown(
        total=round(total, 6),
        base_pass=base_pass,
        format_bonus=f_bonus,
        hinge_penalty=round(hinge, 6),
        loop_penalty=l_pen,
        truncated=truncated,
        loop_detected=loop_flag,
        length_ratio=round(ratio, 4),
    )


def compute_dr_grpo_advantages(
    rewards: List[float],
    std_floor: float = 0.25,
) -> List[float]:
    """Dr. GRPO unbiased advantage with floored std to prevent tiny-variance gradient spikes."""
    if not rewards:
        return []
    mean_r = sum(rewards) / len(rewards)
    var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
    std_r = math.sqrt(max(0.0, var_r))
    denom = max(std_r, float(std_floor))
    return [(r - mean_r) / denom for r in rewards]


# Alias used by `stage1_universal_grpo.py`
dr_grpo_advantages = compute_dr_grpo_advantages


def is_concise_sft_candidate(
    completion: str,
    completion_tokens: int,
    max_tokens: int,
    min_think_chars: int = 150,
    max_budget_frac: float = 0.65,
) -> bool:
    """Universal v5.4 SFT filter (used only when bootstrapping non-reasoning base models)."""
    if has_unclosed_think(completion):
        return False
    if completion_tokens > int(max_tokens * max_budget_frac):
        return False
    think, ans = split_thinking(completion)
    if not ans.strip():
        return False
    if len(strip_think_tags(think)) < min_think_chars:
        return False
    loop_flag, _ = detect_thinking_loop(completion)
    return not loop_flag
