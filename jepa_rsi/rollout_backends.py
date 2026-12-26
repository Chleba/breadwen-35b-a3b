"""Unified Rollout Backend Adapter for Universal v5.4 RLVR.

Supports:
  - `nemochonk_sm80`: Our native Rust+CUDA `glm53f-sm80` server (301 tok/s, B=2 micro-batching,
                      <0.5s live PEFT LoRA hot-swap via `/v1/load_lora_adapter` / `/v1/unload_lora_adapter`).
  - `vllm`          : OpenAI-compatible vLLM server with `--enable-lora` dynamic hot-swap.
  - `basalt`        : Qwen4 Basalt NVFP4 server (with optional scratch pack merge).
  - `sglang`/`openai`: Generic OpenAI-compatible `/v1/chat/completions` endpoint.
"""

from __future__ import annotations

import concurrent.futures
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class RolloutOutput:
    completion: str
    completion_tokens: int
    prompt_tokens: int
    finish_reason: str
    error: Optional[str] = None
    elapsed_s: float = 0.0


def reconstruct_completion(msg: Dict[str, Any], think_style: str = "qwen") -> str:
    """Reconstruct full assistant completion string preserving thinking tags."""
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
    if think_style == "tekken":
        if reasoning and "[/THINK]" not in content:
            if content:
                return f"[THINK]{reasoning}[/THINK]{content}"
            return f"[THINK]{reasoning}"
        return content
    # Default: Qwen / DeepSeek `<think>...</think>`
    if reasoning and "</think>" not in content:
        if content:
            return f"<think>\n{reasoning}\n</think>\n{content}"
        return f"<think>\n{reasoning}"
    return content


class OpenAIRolloutBackend:
    """Unified HTTP client for `nemochonk_sm80`, `vllm`, `basalt`, `sglang`, and `openai`."""

    def __init__(
        self,
        backend_type: str,
        api_base: str,
        model_name: str = "",
        max_workers: int = 2,
        timeout_s: float = 300.0,
    ):
        self.backend_type = backend_type.lower().strip()
        self.api_base = api_base.rstrip("/")
        if not self.api_base.endswith("/v1"):
            self.api_base += "/v1"
        self.max_workers = max(1, int(max_workers))
        self.timeout_s = float(timeout_s)
        self.think_style = "tekken" if self.backend_type == "nemochonk_sm80" else "qwen"
        self.model_name = model_name or self._auto_detect_model()
        self.active_lora_name: Optional[str] = None

    def _http_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        url = self.api_base + path
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=timeout_s or self.timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

    def _auto_detect_model(self) -> str:
        body = self._http_json("GET", "/models", timeout_s=20.0)
        return str(body["data"][0]["id"])

    def health(self) -> Dict[str, Any]:
        url = self.api_base[:-3] + "/health"
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def load_lora(self, adapter_dir: str, lora_name: str = "active_lora") -> Dict[str, Any]:
        """Hot-swap a PEFT LoRA adapter on `nemochonk_sm80` or `vllm` (<1s, zero restart!)."""
        if self.backend_type == "nemochonk_sm80":
            res = self._http_json(
                "POST",
                "/load_lora_adapter",
                {"lora_name": lora_name, "lora_path": str(adapter_dir)},
                timeout_s=120.0,
            )
            self.active_lora_name = lora_name
            return res
        if self.backend_type == "vllm":
            if self.active_lora_name:
                try:
                    self._http_json(
                        "POST",
                        "/unload_lora_adapter",
                        {"lora_name": self.active_lora_name},
                        timeout_s=60.0,
                    )
                except Exception:
                    pass
            res = self._http_json(
                "POST",
                "/load_lora_adapter",
                {"lora_name": lora_name, "lora_path": str(adapter_dir)},
                timeout_s=120.0,
            )
            self.active_lora_name = lora_name
            return res
        raise NotImplementedError(
            f"live hot-swap load_lora is not supported for backend '{self.backend_type}'"
        )

    def unload_lora(self) -> Dict[str, Any]:
        if self.backend_type == "nemochonk_sm80":
            res = self._http_json("POST", "/unload_lora_adapter", {}, timeout_s=60.0)
            self.active_lora_name = None
            return res
        if self.backend_type == "vllm" and self.active_lora_name:
            res = self._http_json(
                "POST",
                "/unload_lora_adapter",
                {"lora_name": self.active_lora_name},
                timeout_s=60.0,
            )
            self.active_lora_name = None
            return res
        return {"loaded": False}

    def generate_one(
        self,
        task: Dict[str, Any],
        *,
        reasoning_effort: str = "high",
        max_tokens: int = 2048,
        temperature: float = 0.7,
        top_p: float = 0.95,
        seed: Optional[int] = None,
    ) -> RolloutOutput:
        t0 = time.perf_counter()
        messages: List[Dict[str, str]] = []
        if task.get("system_prompt"):
            messages.append({"role": "system", "content": task["system_prompt"]})
        messages.append({"role": "user", "content": task["prompt"]})

        # vLLM routes per-request LoRA via `model=lora_name`; nemochonk_sm80 patches in-place.
        req_model = (
            self.active_lora_name
            if (self.backend_type == "vllm" and self.active_lora_name)
            else self.model_name
        )
        payload: Dict[str, Any] = {
            "model": req_model,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if reasoning_effort and reasoning_effort not in ("off", "none"):
            payload["reasoning_effort"] = reasoning_effort
        elif reasoning_effort in ("off", "none"):
            payload["enable_thinking"] = False
            payload["reasoning_effort"] = "none"

        try:
            body = self._http_json("POST", "/chat/completions", payload)
            choice = body["choices"][0]
            msg = choice.get("message") or {}
            usage = body.get("usage") or {}
            comp = reconstruct_completion(msg, think_style=self.think_style)
            return RolloutOutput(
                completion=comp,
                completion_tokens=int(usage.get("completion_tokens") or max(1, len(comp) // 4)),
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                finish_reason=str(choice.get("finish_reason") or "stop"),
                error=None,
                elapsed_s=time.perf_counter() - t0,
            )
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")[:300]
            return RolloutOutput("", 0, 0, "error", f"HTTP {e.code}: {err_body}", time.perf_counter() - t0)
        except Exception as e:
            return RolloutOutput("", 0, 0, "error", str(e), time.perf_counter() - t0)

    def generate_batch(
        self,
        jobs: List[Dict[str, Any]],
    ) -> List[RolloutOutput]:
        """Execute a list of rollout job dicts concurrently (hits B=2 micro-batching on glm53f-sm80!)."""
        if self.max_workers <= 1 or len(jobs) <= 1:
            return [self.generate_one(**j) for j in jobs]
        results: List[Optional[RolloutOutput]] = [None] * len(jobs)
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            futs = {ex.submit(self.generate_one, **j): idx for idx, j in enumerate(jobs)}
            for fut in concurrent.futures.as_completed(futs):
                idx = futs[fut]
                results[idx] = fut.result()
        return [r if r is not None else RolloutOutput("", 0, 0, "error", "missing") for r in results]
