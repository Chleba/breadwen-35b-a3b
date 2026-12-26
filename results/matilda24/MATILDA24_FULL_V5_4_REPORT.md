# Matilda-24 Paired Benchmark Report: Base `Qwen4-35B-A3B` vs. `breadwen-35b-a3b (v5.4 Surgical Reasoning)`

- **Paired questions evaluated:** `2396` across `24/24` benchmarks in the exact same Basalt NVFP4 harness (`temp=1.0, top_p=0.95, top_k=20`, thinking ON, strict deterministic grading, **0 LLM judge**).
- **Reference column:** Published `Qwen4-35B-A3B / Matilda-Quokka-1-40B` scores from `Maincode/Matilda-Quokka-1-40B` (different harness/64k cap — shown for context only; **local paired Delta** is the ground truth!).

| Benchmark (`n`) | Base `Qwen4` (local) | **`breadwen-35b-a3b (v5.4 Surgical Reasoning)` (local)** | **Local Δ** | Unseen-Only Δ | Ref (`Qwen4 / Quokka 1`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ***Maths (avg of 5)*** | ***`83.7%`*** | ***`81.9%`*** | ***`-1.8%`*** | — | — |
| AIME 2025 (`n=30`) | `86.7%` | `80.0%` | **`-6.7%`** | `+0.0%` (`n=4`) | `93.3 / 96.7` |
| HMMT 2025 (`n=30`) | `70.0%` | **`70.0%`** | **`+0.0%`** | *(100% unseen)* | `86.7 / 98.3` |
| MATH-500 (`n=150`) | `90.7%` | **`92.7%`** | **`+2.0%`** | *(100% unseen)* | `93.4 / 96.0` |
| MGSM (`n=90`) | `90.0%` | `88.9%` | **`-1.1%`** | *(100% unseen)* | `92.8 / 93.7` |
| TheoremQA (`n=100`) | `81.0%` | `78.0%` | **`-3.0%`** | *(100% unseen)* | `83.5 / 84.1` |
| ***Code and tools (avg of 5)*** | ***`73.5%`*** | ***`79.4%`*** | ***`+5.9%`*** | — | — |
| BFCL (`n=90`) | `91.1%` | **`92.2%`** | **`+1.1%`** | *(100% unseen)* | `79.6 / 85.8` |
| CRUXEval (`n=100`) | `93.0%` | **`95.0%`** | **`+2.0%`** | *(100% unseen)* | `93.9 / 98.8` |
| HumanEval+ (`n=164`) | `80.5%` | **`92.7%`** | **`+12.2%`** | `-4.0%` (`n=25`) | `86.6 / 92.7` |
| LiveCodeBench (`n=80`) | `26.2%` | **`31.2%`** | **`+5.0%`** | `+4.1%` (`n=73`) | `78.5 / 93.3` |
| MBPP+ (`n=120`) | `76.7%` | **`85.8%`** | **`+9.2%`** | `+14.0%` (`n=57`) | `72.2 / 82.8` |
| ***Science and general knowledge (avg of 5)*** | ***`80.3%`*** | ***`80.9%`*** | ***`+0.7%`*** | — | — |
| GPQA Diamond (`n=198`) | `81.8%` | **`83.3%`** | **`+1.5%`** | *(100% unseen)* | `86.1 / 89.0` |
| SciBench (`n=100`) | `78.0%` | **`83.0%`** | **`+5.0%`** | *(100% unseen)* | `84.0 / 85.3` |
| SuperGPQA (`n=120`) | `72.5%` | `70.8%` | **`-1.7%`** | *(100% unseen)* | `63.7 / 61.7` |
| MMLU-Pro (`n=140`) | `85.0%` | `83.6%` | **`-1.4%`** | *(100% unseen)* | `85.2 / 86.8` |
| Global-MMLU (`n=100`) | `84.0%` | **`84.0%`** | **`+0.0%`** | *(100% unseen)* | `85.3 / 87.9` |
| ***Professional (avg of 3)*** | ***`81.5%`*** | ***`79.8%`*** | ***`-1.7%`*** | — | — |
| FinQA (`n=100`) | `62.0%` | `60.0%` | **`-2.0%`** | *(100% unseen)* | `82.0 / 82.3` |
| LegalBench (`n=96`) | `84.4%` | `81.2%` | **`-3.1%`** | *(100% unseen)* | `84.6 / 84.1` |
| MedQA (`n=100`) | `98.0%` | **`98.0%`** | **`+0.0%`** | *(100% unseen)* | `94.7 / 94.6` |
| ***Reasoning (avg of 2)*** | ***`70.0%`*** | ***`68.1%`*** | ***`-1.9%`*** | — | — |
| BBEH (`n=92`) | `50.0%` | **`50.0%`** | **`+0.0%`** | *(100% unseen)* | `61.4 / 74.3` |
| ZebraLogic (`n=80`) | `90.0%` | `86.2%` | **`-3.8%`** | *(100% unseen)* | `94.1 / 99.0` |
| ***Instructions, long context and reading (avg of 4)*** | ***`89.8%`*** | ***`90.5%`*** | ***`+0.7%`*** | — | — |
| IFEval (`n=120`) | `85.0%` | **`85.8%`** | **`+0.8%`** | *(100% unseen)* | `82.6 / 96.9` |
| LongBench v2 (`n=48`) | `77.1%` | **`79.2%`** | **`+2.1%`** | *(100% unseen)* | `66.0 / 63.9` |
| RULER (`n=48`) | `100.0%` | **`100.0%`** | **`+0.0%`** | *(100% unseen)* | `98.9 / 95.7` |
| Belebele (`n=100`) | `97.0%` | **`97.0%`** | **`+0.0%`** | *(100% unseen)* | `88.6 / 91.2` |
| ***Average (24 benchmarks)*** | ***`80.44%`*** | ***`81.20%`*** | ***`+0.76%`*** | `95% CI [-0.62, +2.12]` | `84.1 / 88.1` |

**Win / Loss / Tie across 24 benchmarks:** **`10` wins / `8` losses / `6` ties**.
