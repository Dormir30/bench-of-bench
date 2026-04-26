"""LLM backends: OpenAI-compatible API + HuggingFace transformers + mocks."""
from __future__ import annotations

import hashlib
import os
import random as _r
import re as _re
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence


@dataclass
class ChatMessage:
    role: str
    content: str


class LLMBackend:
    family: str
    model_id: str

    def chat(self, messages, temperature=0.7, max_tokens=1024, stop=None):
        raise NotImplementedError


class OpenAIBackend(LLMBackend):
    def __init__(self, family, model_id, base_url=None, api_key_env=None,
                 api_key=None, timeout=60.0, max_retries=3):
        from openai import OpenAI
        self.family = family
        self.model_id = model_id
        self.max_retries = max_retries
        key = api_key or (os.environ.get(api_key_env) if api_key_env else None) \
            or os.environ.get("OPENAI_API_KEY")
        if key is None:
            raise RuntimeError(
                f"No API key for {family}/{model_id}; set {api_key_env or 'OPENAI_API_KEY'}")
        self.client = OpenAI(base_url=base_url, api_key=key, timeout=timeout)

    def chat(self, messages, temperature=0.7, max_tokens=1024, stop=None):
        msg_dicts = [m if isinstance(m, dict) else {"role": m.role, "content": m.content}
                     for m in messages]
        last = None
        for attempt in range(self.max_retries):
            try:
                r = self.client.chat.completions.create(
                    model=self.model_id, messages=msg_dicts,
                    temperature=temperature, max_tokens=max_tokens, stop=stop)
                return r.choices[0].message.content or ""
            except Exception as e:
                last = e
                if attempt < self.max_retries - 1:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"OpenAIBackend failed: {last}")


class HFBackend(LLMBackend):
    def __init__(self, family, model_id, device="auto", dtype="auto",
                 trust_remote_code=False):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch
        self.family = family
        self.model_id = model_id
        self._torch = torch
        td = dtype if dtype != "auto" else "auto"
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=trust_remote_code)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=td, device_map=device,
            trust_remote_code=trust_remote_code).eval()

    def chat(self, messages, temperature=0.7, max_tokens=1024, stop=None):
        msg_dicts = [m if isinstance(m, dict) else {"role": m.role, "content": m.content}
                     for m in messages]
        prompt = self.tokenizer.apply_chat_template(
            msg_dicts, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with self._torch.inference_mode():
            out = self.model.generate(
                **inputs, do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                max_new_tokens=max_tokens,
                pad_token_id=self.tokenizer.eos_token_id)
        text = self.tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        if stop:
            for s in stop:
                i = text.find(s)
                if i >= 0:
                    text = text[:i]
        return text


class EchoBackend(LLMBackend):
    def __init__(self, family, model_id="echo"):
        self.family = family
        self.model_id = f"{family}-{model_id}"

    def chat(self, messages, temperature=0.7, max_tokens=1024, stop=None):
        last = messages[-1]
        t = last["content"] if isinstance(last, dict) else last.content
        return f"[{self.family} echo] {t[:60]}"


class MockBackend(LLMBackend):
    """Deterministic pseudo-LLM with per-family numeric bias."""

    def __init__(self, family, model_id="mock", seed=0):
        self.family = family
        self.model_id = f"{family}-{model_id}"
        self._seed = seed

    def _family_bias(self):
        return (sum(ord(c) for c in self.family) % 5) + 1

    def chat(self, messages, temperature=0.7, max_tokens=1024, stop=None):
        sys = messages[0]
        user = messages[-1]
        sys_text = sys["content"] if isinstance(sys, dict) else sys.content
        user_text = user["content"] if isinstance(user, dict) else user.content

        if "gatekeeper" in sys_text.lower() or "ACCEPT or REJECT" in sys_text:
            return "ACCEPT"

        if ("problem writer" in sys_text.lower()
                or "math problem writer" in sys_text.lower()):
            m = _re.search(r"Write\s+(\d+)\s+", user_text)
            n = int(m.group(1)) if m else 5
            rng = _r.Random(hashlib.md5(
                (self.family + user_text).encode("utf-8")).hexdigest())
            b = self._family_bias()
            lines = []
            for _ in range(n):
                a = rng.randint(2 + b, 20 + b)
                c = rng.randint(2, 12)
                op = rng.choice(["+", "-", "*"])
                ans = a + c if op == "+" else a - c if op == "-" else a * c
                lines.append(
                    '{"problem": "Compute %d %s %d.", "answer": "%d"}'
                    % (a, op, c, ans))
            return "\n".join(lines)

        m = _re.search(r"Compute\s+(-?\d+)\s*([+\-*])\s*(-?\d+)", user_text)
        if m:
            a, op, c = int(m.group(1)), m.group(2), int(m.group(3))
            gold = a + c if op == "+" else a - c if op == "-" else a * c
            rng = _r.Random(hashlib.md5(
                (self.family + user_text).encode("utf-8")).hexdigest())
            ok = (a - (self._family_bias() + 2)) >= 0
            if ok or rng.random() < 0.6:
                return f"Answer: {gold}"
            return f"Answer: {gold + rng.randint(1, 3)}"
        return "Answer: 0"


def build_backend(spec):
    bk = spec.get("backend", "openai").lower()
    family = spec["family"]
    model = spec["model"]
    if bk in ("openai", "openai-compatible", "compat"):
        return OpenAIBackend(family=family, model_id=model,
                             base_url=spec.get("base_url"),
                             api_key_env=spec.get("api_key_env"))
    if bk in ("hf", "huggingface", "transformers"):
        return HFBackend(family=family, model_id=model,
                         device=spec.get("device", "auto"),
                         dtype=spec.get("dtype", "auto"),
                         trust_remote_code=spec.get("trust_remote_code", False))
    if bk in ("echo", "fake", "test"):
        return EchoBackend(family=family, model_id=model)
    if bk in ("mock", "smoke"):
        return MockBackend(family=family, model_id=model,
                           seed=int(spec.get("seed", 0)))
    raise ValueError(f"unknown backend: {bk}")
