"""Probe OpenRouter (or any OpenAI-compatible) model IDs before running the pilot.

Usage
-----
    export OPENROUTER_API_KEY=sk-or-...
    python probe_models.py                    # uses config.yaml families + curated fallbacks
    python probe_models.py --config config.yaml
    python probe_models.py --only-config      # only test models already in config.yaml
    python probe_models.py --only-fallbacks   # skip config, only test the fallback list
    python probe_models.py --model foo/bar    # test a single model id
    python probe_models.py --write-ok         # rewrite config.yaml families[*].model
                                              # with the first OK id per family slot

Each probe sends a 5-token chat completion. Cost is effectively zero
(<$0.001 total). Good for catching model-id drift / deprecation before
spending real money on a full pilot run.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

try:
    import yaml
except ImportError:
    print("pip install pyyaml", file=sys.stderr)
    raise


# Curated fallback lists — hand-picked OpenRouter slugs known to exist as of
# 2026-04. Ordered from most-preferred to least-preferred. We include a few
# "free" variants so a user with a free-tier key still has something to run.
FALLBACKS: Dict[str, List[str]] = {
    "llama": [
        "meta-llama/llama-3.1-8b-instruct",
        "meta-llama/llama-3.1-8b-instruct:free",
        "meta-llama/llama-3-8b-instruct",
        "meta-llama/llama-3.2-3b-instruct",
    ],
    "qwen": [
        "qwen/qwen-2.5-7b-instruct",
        "qwen/qwen-2.5-7b-instruct:free",
        "qwen/qwen2.5-7b-instruct",
        "qwen/qwen-2-7b-instruct",
    ],
    "mistral": [
        "mistralai/mistral-7b-instruct-v0.3",
        "mistralai/mistral-7b-instruct-v0.2",
        "mistralai/mistral-7b-instruct:free",
        "mistralai/mistral-nemo",
        "mistralai/mistral-7b-instruct",
    ],
    "gemma": [
        "google/gemma-2-9b-it",
        "google/gemma-2-9b-it:free",
        "google/gemma-7b-it",
    ],
}


# Size-matched third-family candidates (non-Llama, non-Qwen, 7-9B class).
# Used when you want all three pilot families in the same size class.
# Feed via `--size-matched` flag. These are hand-picked OpenRouter slugs plausible
# as of 2026-04; user should verify with a probe before committing.
SIZE_MATCHED_THIRD: List[str] = [
    "01-ai/yi-1.5-9b-chat",
    "01-ai/yi-1.5-6b-chat",
    "deepseek/deepseek-chat-7b",
    "deepseek-ai/deepseek-llm-7b-chat",
    "internlm/internlm2-7b",
    "internlm/internlm2_5-7b-chat",
    "openchat/openchat-7b",
    "nousresearch/nous-hermes-2-mistral-7b-dpo",
    "cohere/command-r7b",
    "cohere/command-r7b-12-2024",
    "microsoft/phi-3-medium-128k-instruct",
    "microsoft/phi-3-small-8k-instruct",
    "teknium/openhermes-2.5-mistral-7b",
    "huggingfaceh4/zephyr-7b-beta",
]


def _probe_one(client, model_id: str, timeout: float = 30.0) -> Tuple[bool, str]:
    """Send a minimal chat completion. Return (ok, message)."""
    try:
        r = client.chat.completions.create(
            model=model_id,
            messages=[{"role": "user", "content": "Say OK."}],
            max_tokens=5,
            temperature=0.0,
            timeout=timeout,
        )
        txt = (r.choices[0].message.content or "").strip().replace("\n", " ")
        return True, txt[:60]
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _family_key(model_id: str) -> Optional[str]:
    m = model_id.lower()
    if "llama" in m:   return "llama"
    if "qwen" in m:    return "qwen"
    if "mistral" in m: return "mistral"
    if "gemma" in m:   return "gemma"
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    ap.add_argument("--model", default=None, help="probe a single model id and exit")
    ap.add_argument("--only-config", action="store_true")
    ap.add_argument("--only-fallbacks", action="store_true")
    ap.add_argument("--size-matched", action="store_true",
                    help="probe the SIZE_MATCHED_THIRD candidate list "
                         "(non-Llama, non-Qwen 7-9B for F_C replacement)")
    ap.add_argument("--write-ok", action="store_true",
                    help="rewrite config.yaml families[*].model with first OK id")
    args = ap.parse_args()

    try:
        from openai import OpenAI
    except ImportError:
        print("pip install openai", file=sys.stderr)
        return 2

    key = os.environ.get(args.api_key_env)
    if not key:
        print(f"ERR: ${args.api_key_env} is not set", file=sys.stderr)
        return 2

    client = OpenAI(base_url=args.base_url, api_key=key, timeout=30.0)

    # --- single-model mode ---
    if args.model:
        ok, msg = _probe_one(client, args.model)
        print(f"{'OK ' if ok else 'ERR'} {args.model}  ->  {msg}")
        return 0 if ok else 1

    # --- assemble probe list ---
    cfg = None
    cfg_models: List[str] = []
    if not args.only_fallbacks:
        try:
            cfg = _load_config(args.config)
            cfg_models = [fam["model"] for fam in cfg.get("families", [])]
        except FileNotFoundError:
            print(f"(warn) {args.config} not found; skipping config models")

    fallback_models: List[str] = []
    if not args.only_config:
        for ids in FALLBACKS.values():
            fallback_models.extend(ids)
    if args.size_matched:
        fallback_models.extend(SIZE_MATCHED_THIRD)

    # dedupe while preserving order
    seen = set()
    probe_list: List[str] = []
    for mid in cfg_models + fallback_models:
        if mid in seen:
            continue
        seen.add(mid)
        probe_list.append(mid)

    if not probe_list:
        print("nothing to probe")
        return 0

    # --- run probes ---
    print(f"probing {len(probe_list)} model id(s) via {args.base_url} ...\n")
    results: List[Tuple[str, bool, str]] = []
    for mid in probe_list:
        t0 = time.time()
        ok, msg = _probe_one(client, mid)
        dt = time.time() - t0
        tag = "OK " if ok else "ERR"
        print(f"{tag} [{dt:5.2f}s] {mid}\n       -> {msg}")
        results.append((mid, ok, msg))

    # --- summary ---
    oks = [r for r in results if r[1]]
    errs = [r for r in results if not r[1]]
    print(f"\nsummary: {len(oks)} OK, {len(errs)} ERR")
    if oks:
        print("  OK models:")
        for mid, _, _ in oks:
            print(f"    - {mid}")
    if errs:
        print("  ERR models:")
        for mid, _, msg in errs:
            short = msg.split("\n")[0][:80]
            print(f"    - {mid}  ({short})")

    # --- optionally rewrite config.yaml ---
    if args.write_ok and cfg is not None and oks:
        ok_set = {mid for mid, _, _ in oks}
        # For each family slot, pick: (1) current model if OK, else
        # (2) first fallback in the same family key that is OK.
        changed = False
        for fam in cfg["families"]:
            cur = fam["model"]
            if cur in ok_set:
                continue
            fkey = _family_key(cur)
            if not fkey:
                continue
            candidates = FALLBACKS.get(fkey, [])
            repl = next((m for m in candidates if m in ok_set), None)
            if repl and repl != cur:
                print(f"  rewriting {fam['family']}: {cur}  ->  {repl}")
                fam["model"] = repl
                changed = True
        if changed:
            with open(args.config, "w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
            print(f"  wrote {args.config}")
        else:
            print("  no changes needed")

    return 0 if not errs else 1


if __name__ == "__main__":
    sys.exit(main())
