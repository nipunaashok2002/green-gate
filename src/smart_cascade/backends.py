"""Model backends.

Every backend exposes ``generate(prompt, max_new_tokens) -> Generation`` and
reports exact input/output token counts so the B-Token economy can be computed.

* ``HFBackend``      – Hugging Face transformers, 4-bit NF4 (paper setup, CUDA / Colab T4)
* ``OllamaBackend``  – local Ollama server (convenient on laptops / Apple Silicon)
* ``MockBackend``    – deterministic offline simulator for tests and the demo's
                       "replay" mode. It does NOT represent real model quality.
"""
from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from typing import Callable, Protocol

from . import prompts as P


@dataclass
class Generation:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float


class Backend(Protocol):
    name: str
    params_b: float

    def generate(self, prompt: str, max_new_tokens: int) -> Generation: ...


# ---------------------------------------------------------------------------
# Hugging Face (4-bit NF4) – reproduces the paper's environment
# ---------------------------------------------------------------------------
class HFBackend:
    def __init__(self, model_id: str, params_b: float, load_in_4bit: bool = True,
                 temperature: float = 0.0):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model_id
        self.params_b = params_b
        self.temperature = temperature
        self.tok = AutoTokenizer.from_pretrained(model_id)
        kwargs = {"device_map": "auto"}
        if load_in_4bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        else:
            kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        self.model.eval()
        self._torch = torch

    def _chat(self, prompt: str) -> str:
        msgs = [{"role": "user", "content": f"{P.SYSTEM}\n\n{prompt}"}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def generate(self, prompt: str, max_new_tokens: int) -> Generation:
        text = self._chat(prompt)
        enc = self.tok(text, return_tensors="pt").to(self.model.device)
        n_in = enc["input_ids"].shape[1]
        gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=self.tok.eos_token_id)
        if self.temperature > 0:
            gen_kwargs.update(do_sample=True, temperature=self.temperature)
        else:
            gen_kwargs.update(do_sample=False)
        t0 = time.perf_counter()
        with self._torch.no_grad():
            out = self.model.generate(**enc, **gen_kwargs)
        dt = time.perf_counter() - t0
        new = out[0, n_in:]
        return Generation(self.tok.decode(new, skip_special_tokens=True), n_in, int(new.shape[0]), dt)


# ---------------------------------------------------------------------------
# Ollama – local REST API
# ---------------------------------------------------------------------------
class OllamaBackend:
    def __init__(self, model: str, params_b: float, host: str = "http://localhost:11434",
                 temperature: float = 0.0):
        self.name = model
        self.params_b = params_b
        self.host = host.rstrip("/")
        self.temperature = temperature

    def generate(self, prompt: str, max_new_tokens: int) -> Generation:
        payload = {
            "model": self.name,
            "messages": [{"role": "system", "content": P.SYSTEM},
                         {"role": "user", "content": prompt}],
            "stream": False,
            "options": {"num_predict": max_new_tokens, "temperature": self.temperature, "seed": 0},
        }
        req = urllib.request.Request(f"{self.host}/api/chat", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=600) as r:
            data = json.loads(r.read())
        dt = time.perf_counter() - t0
        return Generation(data["message"]["content"], int(data.get("prompt_eval_count", 0)),
                          int(data.get("eval_count", 0)), dt)

    @staticmethod
    def available(host: str = "http://localhost:11434") -> list[str]:
        try:
            with urllib.request.urlopen(f"{host.rstrip('/')}/api/tags", timeout=2) as r:
                return [m["name"] for m in json.loads(r.read()).get("models", [])]
        except Exception:
            return []


# ---------------------------------------------------------------------------
# Mock – deterministic simulator (tests + offline demo replay)
# ---------------------------------------------------------------------------
def approx_tokens(s: str) -> int:
    """~4 characters per token, the usual BPE rule of thumb."""
    return max(1, round(len(s) / 4))


class MockBackend:
    """Rule-driven simulator.

    ``responder(prompt, max_new_tokens) -> str`` decides the reply. Output is
    truncated to ``max_new_tokens`` (approximate tokens) so budgets matter.
    """

    def __init__(self, name: str, params_b: float, responder: Callable[[str, int], str],
                 tokens_per_s: float = 40.0):
        self.name = name
        self.params_b = params_b
        self.responder = responder
        self.tps = tokens_per_s

    def generate(self, prompt: str, max_new_tokens: int) -> Generation:
        text = self.responder(prompt, max_new_tokens)
        if approx_tokens(text) > max_new_tokens:
            text = text[: max_new_tokens * 4]
        n_in, n_out = approx_tokens(P.SYSTEM + prompt), approx_tokens(text)
        # latency model: prefill (fast) + decode (slow), scaled by size
        lat = (n_in / (self.tps * 20) + n_out / self.tps) * (self.params_b / 1.5) ** 0.5
        return Generation(text, n_in, n_out, lat)
