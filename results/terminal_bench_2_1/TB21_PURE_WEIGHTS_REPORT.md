# Terminal-Bench 2.1 (`TB21-Eval-24`) — Pure Baked Weights Report

Paired head-to-head evaluation on **`terminal-bench/terminal-bench-2-1`** using the official [**Harbor**](https://github.com/harbor-framework/harbor) harness (`v0.31.0`, `terminus-2` agent, `reasoning_effort="max"`, `temperature=1.0`, `max_input_tokens=131072`, `max_output_tokens=32768`, Docker CPU sandboxes, deterministic `pytest` verifiers).

- **Scope & Subset Transparency:** `TB21-Eval-24` is a deterministic **24-task stratified subset** of Terminal-Bench 2.1's 89 tasks spanning **13 categories** (19 medium, 4 hard, 1 easy; 0 GPU tasks; `agent_timeout <= 1200s`). Exact task manifest: [`split_plan.json`](./split_plan.json).
- **Engine Independence:** Both models were served with standard pure weights (zero custom runtime hooks or test-time steering).

## Headline Results (`TB21-Eval-24`, `n = 24`)

| Model (Pure Weights · Identical Harbor `terminus-2` Setup) | Pass Rate | Absolute Δ | Relative Δ | Paired W / L / T | Agent Timeouts | Wrong Answers | Total Output Tokens | Wall-Clock |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base `mistralai/NemoChonk-Nano-95B-A7B-Preview` | `12 / 24` (`50.0%`) | baseline | baseline | — | `12` | `0` | `298,451` | `58m 17s` |
| **`chleba/breadchonk-nano-95b` (`v3.0`, Pure Weights)** | **`21 / 24` (`87.5%`)** | **`+37.5 pp`** | **`+75.0%`** | **`9W / 0L / 15T`** | **`3` (`−75.0%`)** | **`0`** | **`255,854` (`−14.3%`)** | **`~35m` (`1.66×` faster)** |

- **Statistical Significance:** Exact two-sided McNemar `p = 0.0039`; 10,000-sample paired bootstrap **95% CI `[+16.7 pp, +58.3 pp]`**.
- **Mechanism:** Untouched Base produced `0` wrong answers — all `12/24` Base misses were multi-turn reasoning spirals hitting the `900s–1200s` task timeout. `breadchonk-nano-95b v3.0`'s concise reasoning reduces timeouts `12 → 3` while solving 9 additional tasks with `0` regressions.

## Per-Task Paired Breakdown

| Task | Category | Base (`NemoChonk-95B`) | **`breadchonk-nano-95b v3.0`** |
| :--- | :--- | :--- | :--- |
| `adaptive-rejection-sampler` | scientific-computing | TIMEOUT (1,073 tok) | TIMEOUT (916 tok) |
| `break-filter-js-from-html` | security | PASS (3,121 tok) | PASS (2,480 tok) |
| `build-pmars` | software-engineering | PASS (16,581 tok) | PASS (11,017 tok) |
| `chess-best-move` | games | TIMEOUT (24,499 tok) | TIMEOUT (22,049 tok) |
| `code-from-image` | file-operations | PASS (9,554 tok) | PASS (3,468 tok) |
| `configure-git-webserver` | system-administration | PASS (12,517 tok) | PASS (10,350 tok) |
| `constraints-scheduling` | personal-assistant | PASS (10,491 tok) | PASS (7,895 tok) |
| `count-dataset-tokens` | model-training | TIMEOUT (20,762 tok) | **PASS** (17,514 tok) |
| `db-wal-recovery` | file-operations | PASS (6,897 tok) | PASS (4,119 tok) |
| `git-multibranch` | software-engineering | PASS (13,077 tok) | PASS (12,803 tok) |
| `large-scale-text-editing` | debugging | TIMEOUT (14,193 tok) | **PASS** (8,823 tok) |
| `log-summary-date-ranges` | data-processing | PASS (5,980 tok) | PASS (3,821 tok) |
| `merge-diff-arc-agi-task` | debugging | PASS (17,677 tok) | PASS (18,566 tok) |
| `model-extraction-relu-logits` | model-training | TIMEOUT (12,043 tok) | TIMEOUT (907 tok) |
| `multi-source-data-merger` | data-processing | TIMEOUT (13,569 tok) | **PASS** (6,403 tok) |
| `nginx-request-logging` | system-administration | TIMEOUT (14,264 tok) | **PASS** (3,541 tok) |
| `overfull-hbox` | debugging | TIMEOUT (12,175 tok) | **PASS** (10,878 tok) |
| `password-recovery` | security | PASS (13,189 tok) | PASS (18,021 tok) |
| `pytorch-model-cli` | model-training | TIMEOUT (11,303 tok) | **PASS** (10,413 tok) |
| `pytorch-model-recovery` | scientific-computing | TIMEOUT (18,539 tok) | **PASS** (15,497 tok) |
| `query-optimize` | data-science | TIMEOUT (17,225 tok) | **PASS** (34,590 tok) |
| `sparql-university` | data-querying | TIMEOUT (13,157 tok) | **PASS** (15,969 tok) |
| `sqlite-db-truncate` | system-administration | PASS (8,617 tok) | PASS (6,929 tok) |
| `tune-mjcf` | mathematics | PASS (7,949 tok) | PASS (8,885 tok) |
