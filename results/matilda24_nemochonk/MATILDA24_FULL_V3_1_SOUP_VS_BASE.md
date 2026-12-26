# Matilda-24 Paired Benchmark Report: Untouched Base `NemoChonk-Nano-95B` vs. `breadchonk-nano-95b v3.0` (Pure Baked Weights)

- **Paired questions evaluated:** `2,396` across `24/24` unseen benchmarks in the exact same local harness (`temperature=1.0`, `top_p=0.95`, `top_k=20`, thinking ON, strict deterministic grading, **0 LLM judge**, **standard pure-weight inference**).
- **Efficiency:** Average completion length dropped **`1,446 → 975` tokens (`−32.5%`)** and token-cap hits dropped **`176 → 93` (`−47.2%`)** while solving **`+30` net additional tasks** (`2,003 → 2,033`, micro `83.60% → 84.85%`).

| Benchmark (`n`) | Base `NemoChonk-Nano-95B` (local) | **`breadchonk-nano-95b v3.0` (Pure)** | **Local Δ (pp)** | Status |
| :--- | :---: | :---: | :---: | :---: |
| ***Maths (avg of 5)*** | ***`90.2%`*** | ***`91.7%`*** | ***`+1.5`*** | — |
| AIME 2025 (`n=30`) | `93.3%` | **`96.7%`** | **`+3.3`** | *(100% unseen)* |
| HMMT 2025 (`n=30`) | `93.3%` | **`93.3%`** | **`+0.0`** | *(100% unseen)* |
| MATH-500 (`n=150`) | `96.0%` | `95.3%` | **`-0.7`** | *(100% unseen)* |
| MGSM (`n=90`) | `91.1%` | **`91.1%`** | **`+0.0`** | *(100% unseen)* |
| TheoremQA (`n=100`) | `77.0%` | **`82.0%`** | **`+5.0`** | *(100% unseen)* |
| ***Code and tools (avg of 5)*** | ***`84.8%`*** | ***`89.2%`*** | ***`+4.4`*** | — |
| BFCL (`n=90`) | `91.1%` | **`91.1%`** | **`+0.0`** | *(100% unseen)* |
| CRUXEval (`n=100`) | `92.0%` | **`92.0%`** | **`+0.0`** | *(100% unseen)* |
| HumanEval+ (`n=164`) | `87.2%` | **`94.5%`** | **`+7.3`** | *(100% unseen)* |
| LiveCodeBench (`n=80`) | `61.2%` | **`72.5%`** | **`+11.2`** | *(100% unseen)* |
| MBPP+ (`n=120`) | `92.5%` | **`95.8%`** | **`+3.3`** | *(100% unseen)* |
| ***Science and general knowledge (avg of 5)*** | ***`79.1%`*** | ***`79.4%`*** | ***`+0.3`*** | — |
| GPQA Diamond (`n=198`) | `81.3%` | **`83.8%`** | **`+2.5`** | *(100% unseen)* |
| SciBench (`n=100`) | `73.0%` | **`73.0%`** | **`+0.0`** | *(100% unseen)* |
| SuperGPQA (`n=120`) | `63.3%` | **`65.8%`** | **`+2.5`** | *(100% unseen)* |
| MMLU-Pro (`n=140`) | `85.0%` | `84.3%` | **`-0.7`** | *(100% unseen)* |
| Global-MMLU (`n=100`) | `93.0%` | `90.0%` | **`-3.0`** | *(100% unseen)* |
| ***Professional (avg of 3)*** | ***`84.5%`*** | ***`83.2%`*** | ***`-1.3`*** | — |
| FinQA (`n=100`) | `69.0%` | `67.0%` | **`-2.0`** | *(100% unseen)* |
| LegalBench (`n=96`) | `87.5%` | `86.5%` | **`-1.0`** | *(100% unseen)* |
| MedQA (`n=100`) | `97.0%` | `96.0%` | **`-1.0`** | *(100% unseen)* |
| ***Reasoning (avg of 2)*** | ***`68.9%`*** | ***`70.5%`*** | ***`+1.6`*** | — |
| BBEH (`n=92`) | `40.2%` | **`43.5%`** | **`+3.3`** | *(100% unseen)* |
| ZebraLogic (`n=80`) | `97.5%` | **`97.5%`** | **`+0.0`** | *(100% unseen)* |
| ***Instructions, long context and reading (avg of 4)*** | ***`87.0%`*** | ***`86.4%`*** | ***`-0.6`*** | — |
| IFEval (`n=120`) | `87.5%` | `84.2%` | **`-3.3`** | *(100% unseen)* |
| LongBench v2 (`n=48`) | `64.6%` | **`64.6%`** | **`+0.0`** | *(100% unseen)* |
| RULER (`n=48`) | `100.0%` | **`100.0%`** | **`+0.0`** | *(100% unseen)* |
| Belebele (`n=100`) | `96.0%` | **`97.0%`** | **`+1.0`** | *(100% unseen)* |
| ***Macro Average (24 benchmarks)*** | ***`83.74%`*** | ***`84.90%`*** | ***`+1.16 pp`*** | `95% CI [+0.12, +2.22]` |

**Win / Loss / Tie across 24 benchmarks:** `9` wins / `7` losses / `8` ties.
