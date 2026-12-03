"""
Phase 5A — Practical Few-Shot LLM Prior (`Qwen/Qwen2.5-7B-Instruct`, 7-shot balanced)
Evaluates a realistic-accuracy open LLM prior (1 representative training example per class A..G)
on GoEmotions (7 Ekman) and WOS-46985 (7 Domains) using exact single-pass next-token A..G scoring.

Resumable per dataset; saves `llm_qwen25_7b_7shot_{ds}_aux.npz` to `--out_dir`.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import env_paths  # noqa: E402, F401
from env_paths import load_pretrained_local_first  # noqa: E402

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data_loaders import load_goemotions, load_wos46985
from noise_and_graph import TextNoiseInjector
from run_phase35_hetero_and_llm import EKMAN_NAMES, WOS_L1_NAMES, llm_sanity_check, score_llm_options

LETTERS = ["A", "B", "C", "D", "E", "F", "G"]


def select_balanced_demos(texts: List[str], labels: np.ndarray, n_classes: int, max_chars: int) -> List[tuple[str, str]]:
    """Deterministically pick 1 clean median-length training example per class (A..G)."""
    demos = []
    for c in range(n_classes):
        idxs = np.where(labels == c)[0]
        cands = [(len(texts[i]), i) for i in idxs if 20 <= len(texts[i]) <= max_chars]
        if not cands:
            cands = [(len(texts[i]), i) for i in idxs]
        cands.sort()
        chosen = cands[len(cands) // 2][1]
        demos.append((texts[chosen][:max_chars].replace("\n", " ").strip(), LETTERS[c]))
    return demos


def build_fewshot_prompt_fn(tokenizer, task_desc: str, options_str: str, demos: List[tuple[str, str]], item_label: str, max_chars: int):
    demo_block = "\n".join(f"{item_label}: {txt}\nAnswer: {ans}" for txt, ans in demos)

    def make_prompt(text: str) -> str:
        t = text[:max_chars].replace("\n", " ").strip()
        user_msg = (
            f"{task_desc}\nOptions:\n{options_str}\n\n"
            f"Examples:\n{demo_block}\n\n"
            f"Now classify the following {item_label.lower()}. Respond with ONLY a single capital letter (A, B, C, D, E, F, or G).\n"
            f"{item_label}: {t}\nAnswer:"
        )
        msgs = [
            {"role": "system", "content": "You are a precise text classifier. Output ONLY a single capital letter from A to G."},
            {"role": "user", "content": user_msg},
        ]
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    return make_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--datasets", nargs="+", default=["goemotions", "wos"], choices=["goemotions", "wos"])
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "phase5"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pending = [ds for ds in args.datasets if not (out_dir / f"llm_qwen25_7b_7shot_{ds}_aux.npz").exists()]
    if not pending:
        print("[Phase 5A] All requested 7B few-shot LLM priors already exist, skipping.", flush=True)
        return

    print(f"\n=== [Phase 5A] Loading {args.model} in BF16 on {device} ===", flush=True)
    tokenizer = load_pretrained_local_first(AutoTokenizer, args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="auto" if device.type == "cuda" else None)
    model.eval()

    option_ids = [tokenizer.encode(L, add_special_tokens=False)[-1] for L in LETTERS]
    print("  Option token IDs:", list(zip(LETTERS, option_ids)), flush=True)
    injector = TextNoiseInjector(seed=2026)

    for ds_name in pending:
        t0 = time.perf_counter()
        if ds_name == "goemotions":
            (tr_x, tr_ya, _), (va_x, va_ya, _), (te_x, te_ya, _), _, _, _ = load_goemotions()
            demos = select_balanced_demos(tr_x, tr_ya, 7, max_chars=180)
            opts = "\n".join(f"{L}: {name}" for L, name in zip(LETTERS, EKMAN_NAMES))
            prompt_fn = build_fewshot_prompt_fn(
                tokenizer,
                "Classify the primary Ekman emotion of a Reddit comment into exactly one option.",
                opts, demos, "Comment", max_chars=300,
            )
            bs = args.batch_size * 2
        else:
            (tr_x, tr_ya, _), (va_x, va_ya, _), (te_x, te_ya, _), _ = load_wos46985()
            demos = select_balanced_demos(tr_x, tr_ya, 7, max_chars=420)
            opts = "\n".join(f"{L}: {name}" for L, name in zip(LETTERS, WOS_L1_NAMES))
            prompt_fn = build_fewshot_prompt_fn(
                tokenizer,
                "Classify the top-level scientific domain of a research abstract into exactly one option.",
                opts, demos, "Abstract", max_chars=750,
            )
            bs = args.batch_size

        print(f"\n--- [Phase 5A | {ds_name}] 7-shot sanity check (bs={bs}) ---", flush=True)
        llm_sanity_check(model, tokenizer, [prompt_fn(va_x[i]) for i in range(3)], option_ids, device, f"7B-{ds_name}")

        va_z = score_llm_options(model, tokenizer, va_x, prompt_fn, option_ids, bs, device)
        te_z0 = score_llm_options(model, tokenizer, te_x, prompt_fn, option_ids, bs, device)
        te_x30 = [injector.inject(t, 0.30, "en", i) for i, t in enumerate(te_x)]
        te_z30 = score_llm_options(model, tokenizer, te_x30, prompt_fn, option_ids, bs, device)

        va_acc = 100.0 * float(np.mean(np.argmax(va_z, 1) == va_ya))
        acc0 = 100.0 * float(np.mean(np.argmax(te_z0, 1) == te_ya))
        acc30 = 100.0 * float(np.mean(np.argmax(te_z30, 1) == te_ya))
        print(f"  [DONE 7B {ds_name}] val_acc={va_acc:.2f}% | te0_acc={acc0:.2f}% | te30_acc={acc30:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)

        dst = out_dir / f"llm_qwen25_7b_7shot_{ds_name}_aux.npz"
        np.savez_compressed(
            dst,
            val_za=va_z.astype(np.float32),
            te_eps_00_za=te_z0.astype(np.float32),
            te_eps_30_za=te_z30.astype(np.float32),
            y_val_aux=va_ya,
            y_test_aux=te_ya,
        )
        print(f"  Saved -> {dst}", flush=True)


if __name__ == "__main__":
    main()
