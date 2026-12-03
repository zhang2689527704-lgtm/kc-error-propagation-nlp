"""
Phase 5.7C — Matched-Precision 7B 4-bit NF4 Control (`Qwen/Qwen2.5-7B-Instruct`, 4-bit NF4, 7-shot)
Directly isolates 4-bit NF4 quantization from parameter scaling between:
  - Qwen2.5-7B-Instruct (7-shot, BF16)        [Phase 5A]
  - Qwen2.5-7B-Instruct (7-shot, 4-bit NF4)   [Phase 5.7C — THIS SCRIPT]
  - Qwen2.5-14B-Instruct (7-shot, 4-bit NF4)  [Phase 5.5B]

Uses the exact same balanced 7-shot prompt, A..G single-token logit extraction, and NF4
BitsAndBytesConfig as `run_phase55_llm_14b_7shot.py`.
Resumable per dataset; saves `llm_qwen25_7b_nf4_7shot_{ds}_aux.npz` to `--out_dir`.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import env_paths  # noqa: E402, F401
from env_paths import load_pretrained_local_first  # noqa: E402

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from data_loaders import load_goemotions, load_wos46985
from noise_and_graph import TextNoiseInjector
from run_phase35_hetero_and_llm import EKMAN_NAMES, WOS_L1_NAMES, llm_sanity_check, score_llm_options
from run_phase5_llm_fewshot import LETTERS, build_fewshot_prompt_fn, select_balanced_demos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--datasets", nargs="+", default=["goemotions", "wos"], choices=["goemotions", "wos"])
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "phase57"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pending = [ds for ds in args.datasets if not (out_dir / f"llm_qwen25_7b_nf4_7shot_{ds}_aux.npz").exists()]
    if not pending:
        print("[Phase 5.7C] All requested 7B-NF4 few-shot LLM priors already exist, skipping.", flush=True)
        return

    print(f"\n=== [Phase 5.7C] Loading {args.model} in 4-bit NF4 on {device} ===", flush=True)
    tokenizer = load_pretrained_local_first(AutoTokenizer, args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_cfg,
        device_map="auto",
    )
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

        print(f"\n--- [Phase 5.7C | {ds_name}] 7B-NF4 7-shot sanity check (bs={bs}) ---", flush=True)
        llm_sanity_check(model, tokenizer, [prompt_fn(va_x[i]) for i in range(3)], option_ids, device, f"7B-NF4-{ds_name}")

        va_z = score_llm_options(model, tokenizer, va_x, prompt_fn, option_ids, bs, device)
        te_z0 = score_llm_options(model, tokenizer, te_x, prompt_fn, option_ids, bs, device)
        te_x30 = [injector.inject(t, 0.30, "en", i) for i, t in enumerate(te_x)]
        te_z30 = score_llm_options(model, tokenizer, te_x30, prompt_fn, option_ids, bs, device)

        acc0 = 100.0 * float(np.mean(np.argmax(te_z0, 1) == te_ya))
        acc30 = 100.0 * float(np.mean(np.argmax(te_z30, 1) == te_ya))
        print(f"  [DONE 7B-NF4 7-shot {ds_name}] clean_aux_acc={acc0:.2f}% | eps30_aux_acc={acc30:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)

        dst = out_dir / f"llm_qwen25_7b_nf4_7shot_{ds_name}_aux.npz"
        np.savez_compressed(
            dst,
            val_za=va_z.astype(np.float32),
            te_eps_00_za=te_z0.astype(np.float32),
            te_eps_30_za=te_z30.astype(np.float32),
            y_val_aux=va_ya,
            y_test_aux=te_ya,
            demos=np.asarray(demos, dtype=object),
        )
    print("\n=== Phase 5.7C 7B-NF4 Matched-Precision LLM Control COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
