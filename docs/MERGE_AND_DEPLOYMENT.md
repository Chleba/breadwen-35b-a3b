# Merge & Deployment Guide — `breadwen-35b-a3b` / `breadwen4` LoRA

Step-by-step instructions to run our pre-merged Basalt NVFP4 pack OR merge [`chleba/breadwen4-35b-a3b-lora`](https://huggingface.co/chleba/breadwen4-35b-a3b-lora) into **ANY `Qwen4-35B-A3B` variant and quantization** (BF16, FP16, GPTQ-Int4, AWQ, FP8, GGUF / `llama.cpp` / Ollama / LM Studio, Apple Silicon MLX, or Basalt NVFP4).

> **Why our `30 MB` LoRA merges cleanly across almost every quantization:**
> `chleba/breadwen4-35b-a3b-lora` (`v5.2` / `v5.1`: 160 targets = 120 Shared Expert MLPs `r=8` + 40 Global QSA projections `r=24`; `v4.1` / `v3`: 40 Global QSA projections `r=32`/`r=16`) targets **ONLY weights that remain native BF16/FP16** even in quantized checkpoints (GPTQ-Int4, AWQ, W4A16, FP8, Basalt NVFP4). It touches **ZERO** quantized routed-expert tensors — so merging computes `W_merged = W_base + (alpha / r) * (B @ A)` in FP32 with **zero dequantization/requantization loss** and **0% runtime overhead**.

---

## Step 0 — Download the LoRA Adapter

```bash
pip install -U "huggingface_hub[cli]"

# Download latest released LoRA tag (v5.2, v5.1, v4.1, or v3; ~30 MB adapter weights)
hf download chleba/breadwen4-35b-a3b-lora \
  adapter_config.json adapter_model.safetensors \
  --revision v5.2 \
  --local-dir ./breadwen4-lora-v5.2
```

---

## Variant A — Full BF16 / FP16 `Qwen/Qwen4-35B-A3B` (`transformers`, `vLLM`, `SGLang`)

### Option A1: Standard `transformers` + `peft` (`merge_and_unload()`)
*(Needs ~110 GiB host RAM or multi-GPU VRAM; zero custom scripts required.)*

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen4-35B-A3B"
out_dir = "./breadwen-35b-a3b-bf16"

tokenizer = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    base_id,
    torch_dtype=torch.bfloat16,
    device_map="cpu",  # or "auto" on multi-GPU
    trust_remote_code=True,
)

model = PeftModel.from_pretrained(model, "chleba/breadwen4-35b-a3b-lora", revision="v5.2")
model = model.merge_and_unload()

model.save_pretrained(out_dir, safe_serialization=True, max_shard_size="5GB")
tokenizer.save_pretrained(out_dir)
print(f"Saved standalone merged BF16 model -> {out_dir}")
```

### Option A2: Zero-GPU, Low-RAM Streaming Shard Merge (Recommended — ~10s, Only Rewrites Touched Shards!)
Works on **ANY** local Hugging Face `safetensors` directory (BF16, FP16, **FP8**, **GPTQ-Int4**, **AWQ**, **AutoRound**, **W4A16**) using **0 GiB VRAM** and hardlinking untouched shards:

```bash
git clone https://github.com/Chleba/jepa_rsi_llm.git && cd jepa_rsi_llm
pip install torch safetensors

# 1. Dry-run first (verifies every key, shape, scaling & dtype — touches 0 files)
python jepa_rsi/merge_safetensors.py \
  --base-model /path/to/your-Qwen4-35B-A3B-checkpoint \
  --lora ./breadwen4-lora-v5.2 \
  --out-dir /path/to/breadwen-35b-a3b-merged \
  --dry-run

# 2. Lossless FP32-accumulated merge + bitwise parity verification (never mutates base!)
python jepa_rsi/merge_safetensors.py \
  --base-model /path/to/your-Qwen4-35B-A3B-checkpoint \
  --lora ./breadwen4-lora-v5.2 \
  --out-dir /path/to/breadwen-35b-a3b-merged \
  --verify-tensors
```
*(Use `--link-mode copy` instead of default hardlink if moving or uploading across filesystems.)*

---

## Variant B — GPTQ-Int4 / AWQ / FP8 / W4A16 (`vLLM`, `SGLang`, Single 32 GiB GPU)

1. **Merge directly** with `jepa_rsi/merge_safetensors.py` from **Option A2** (`--verify-tensors` confirms `160/160` merged tensors with `max_abs_diff = 0.0`).
2. **Or load without merging** in PyTorch on a single 32 GiB RTX 5090:
   ```python
   from peft import PeftModel
   from jepa_rsi.qwen4_loader import load_qwen4_gptq_int4

   model, tokenizer = load_qwen4_gptq_int4("models/Qwen4-35B-A3B-GPTQ-Int4", device="cuda:0")
   model = PeftModel.from_pretrained(model, "chleba/breadwen4-35b-a3b-lora", revision="v5.2")
   model.eval()
   ```
3. **Serve the merged directory in `vLLM` / `SGLang`:**
   ```bash
   vllm serve /path/to/breadwen-35b-a3b-merged --served-model-name breadwen-35b-a3b --trust-remote-code
   ```

> **Note for FP8 checkpoints where `self_attn` or `shared_expert` were quantized to FP8:** If `--dry-run` reports non-float/FP8 target tensors, merge into **Full BF16 first (Variant A)** and then run your quantizer (`llm-compressor` / `AutoAWQ` / `GPTQModel`).

---

## Variant C — GGUF (`llama.cpp`, Ollama, LM Studio — `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`, `IQ4_XS`)

### Option C1: Fast Path — Apply or Bake LoRA Directly into ANY Existing Qwen4 GGUF
```bash
# 1. Convert PEFT LoRA -> ~30 MB GGUF LoRA
python /path/to/llama.cpp/convert_lora_to_gguf.py \
  --base Qwen/Qwen4-35B-A3B \
  --outfile breadwen4-v5.2-lora.gguf \
  ./breadwen4-lora-v5.2

# 2a. Apply at runtime with zero extra disk:
llama-server -m Qwen4-35B-A3B-Q4_K_M.gguf --lora breadwen4-v5.2-lora.gguf -ngl 99

# 2b. OR permanently bake into a standalone GGUF (for Ollama / LM Studio / Jan):
llama-export-lora \
  -m Qwen4-35B-A3B-Q4_K_M.gguf \
  --lora breadwen4-v5.2-lora.gguf \
  -o breadwen-35b-a3b-Q4_K_M.gguf
```
*(Ollama: create a `Modelfile` with `FROM ./breadwen-35b-a3b-Q4_K_M.gguf` and run `ollama create breadwen-35b-a3b -f Modelfile`.)*

### Option C2: Maximum-Precision From-Scratch GGUF
1. Merge into Full BF16 (**Variant A1/A2** → `./breadwen-35b-a3b-bf16`).
2. Convert & quantize:
   ```bash
   python /path/to/llama.cpp/convert_hf_to_gguf.py ./breadwen-35b-a3b-bf16 \
     --outfile breadwen-35b-a3b-BF16.gguf --outtype bf16
   llama-quantize breadwen-35b-a3b-BF16.gguf breadwen-35b-a3b-Q4_K_M.gguf Q4_K_M
   ```

---

## Variant D — Apple Silicon MLX (`mlx-lm`)

```bash
# Merge into Full BF16 (Variant A1/A2 -> ./breadwen-35b-a3b-bf16), then convert:
pip install -U mlx-lm
mlx_lm.convert \
  --hf-path ./breadwen-35b-a3b-bf16 \
  --mlx-path ./breadwen-35b-a3b-mlx-4bit \
  -q --q-bits 4
```

---

## Variant E — Basalt NVFP4 (`RTX 5090 / Blackwell sm_120`, `~260 tok/s` + Vision)

Download our pre-merged, bit-exact verified standalone pack directly:
```bash
hf download chleba/breadwen-35b-a3b-NVFP4-basalt breadwen-35b-a3b-NVFP4.basalt --local-dir ./models
basalt serve ./models/breadwen-35b-a3b-NVFP4.basalt --max-context 262144 --kv int8 --spec 8 --vision dynamic
```

Or forge your own `.basalt` pack from untouched `Qwen4-35B-A3B-NVFP4.basalt` + any LoRA tag in ~25 seconds:
```bash
python jepa_rsi/merge_to_basalt.py \
  --base-pack /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --base-model /path/to/Qwen4-35B-A3B-GPTQ-Int4 \
  --lora ./breadwen4-lora-v5.2 \
  --out-pack /path/to/breadwen-35b-a3b-NVFP4.basalt \
  --verify
```
