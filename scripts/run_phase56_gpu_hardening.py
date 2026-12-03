"""
Phase 5.6 — Complete Peer-Review Hardening GPU Suite (45 XLM-R-base Models, Colab L4 / RTX 5060)
Closes every remaining GPU alignment, mechanistic ablation, and 5-seed statistical power critique:

  - Task 5.6A (12 models): Bilingual ASR Loss-Only Baselines (`Train_SemanticLoss`, `Train_ForbiddenMass`)
    across seeds [42, 43, 44] on BOTH `Speech-MASSIVE ru-RU` and `Speech-MASSIVE de-DE`
    (exact `UnifiedMassiveBIOEncoder`, `val_entity_f1` selection, cached Whisper-small ASR JSONs).
  - Task 5.6B (9 models): Mechanistic E2E Ablations on `MASSIVE en-US` across seeds [42, 43, 44]:
      1. `Train_CHRG_TokSmooth` (Eq. 10 continuous smooth Sigmoid gate, T_s=0.05, trained E2E)
      2. `Train_CHRG_TokDetG`   (stop-gradient `g.detach() * lp`, isolating product-rule `(dg/dpi)*lp`)
      3. `Train_SemLoss_NoDet`  (un-detached `pi` in SemanticLoss, isolating `pi`-detachment confound)
  - Task 5.6C (24 models): 5-Seed Expansion (adding seeds [45, 46]) for all 4 core models
    (`NoConst`, `Train_BoundedAdd`, `Train_EntGate`, `Train_CHRG_TokOnly`) across ALL 3 BIO locales:
      - `MASSIVE en-US` (8 models, matching Phase 3/3.5/4 `comb = slot_f1 + 0.15 * int_acc` + `seed=2026`)
      - `Speech-MASSIVE ru-RU` (8 models, matching Phase 5D `val_entity_f1` + cached Russian ASR)
      - `Speech-MASSIVE de-DE` (8 models, matching Phase 5.5C `val_entity_f1` + cached German ASR)

100% resumable per model checkpoint (skips any existing `.npz` in `--out_dir`).
Saves all 45 `.npz` files cleanly to `--out_dir` (default: `results/phase56`).
"""
from __future__ import annotations

import argparse
import json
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
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from bio_causal_engine import compute_span_f1
from data_loaders import load_massive_bio
from noise_and_graph import TextNoiseInjector
from run_phase4_massive_bio_ablations import (
    BACKBONE,
    MAX_SUBWORDS,
    MassiveBIODataset,
    get_amp_config,
    make_bio_collate,
    pad_bio_gold,
    predict_word_raw_and_fused,
    set_seed,
    slot_to_bio_tensor,
)
from run_phase5_speech_massive_asr import (
    UnifiedMassiveBIOEncoder,
    bio_to_entity_values,
    compute_asr_entity_value_f1,
)
from run_phase55_speech_massive_de import load_massive_de_bio


class Phase56BIOEncoder(UnifiedMassiveBIOEncoder):
    """
    Exact superset of UnifiedMassiveBIOEncoder supporting all Phase 3/3.5/4/5/5.5/5.6 modes:
      - NoConst, Train_BoundedAdd, Train_EntGate, Train_CHRG_TokOnly
      - Train_SemanticLoss, Train_ForbiddenMass, Train_SemLoss_NoDet
      - Train_CHRG_TokSmooth (Eq. 10 continuous smooth Sigmoid T_s=0.05)
      - Train_CHRG_TokDetG   (detached gate g.detach() * lp)
    """

    def fuse_bio(self, z_int: torch.Tensor, z_tok: torch.Tensor, M_rel_t=None, V_t=None, pi_override=None) -> torch.Tensor:
        if self.mode in ("NoConst", "Train_SemanticLoss", "Train_ForbiddenMass", "Train_SemLoss_NoDet"):
            return z_tok
        if self.mode in ("Train_CHRG_TokSmooth", "Train_CHRG_TokDetG"):
            M_rel = self.M_rel_buf if M_rel_t is None else M_rel_t
            V = self.V_buf if V_t is None else V_t
            pi = F.softmax(z_int, dim=-1) if pi_override is None else pi_override
            rel_sup = (pi @ M_rel).clamp(min=1e-3, max=1.0)
            lp_bio = slot_to_bio_tensor(torch.log(rel_sup), o_val=0.0).unsqueeze(1)

            p_tok = F.softmax(z_tok.detach(), dim=-1)
            q_slot = p_tok[:, :, 1::2] + p_tok[:, :, 2::2]
            q_ent = (1.0 - p_tok[:, :, 0]).clamp(min=0.0, max=1.0)
            sup_V = (pi @ V).clamp(min=0.0, max=1.0)
            r_t = (torch.einsum("bts,bs->bt", q_slot, sup_V) / q_ent.clamp(min=1e-6)).clamp(0.0, 1.0)

            if self.mode == "Train_CHRG_TokSmooth":
                w_t = torch.sigmoid((q_ent - 0.20) / 0.05)
                g_tok = (1.0 - w_t) + w_t * r_t
                return z_tok + g_tok.unsqueeze(-1) * lp_bio
            else:  # Train_CHRG_TokDetG
                g_tok = torch.where(q_ent < 0.20, torch.ones_like(r_t), r_t)
                return z_tok + g_tok.detach().unsqueeze(-1) * lp_bio
        return super().fuse_bio(z_int, z_tok, M_rel_t=M_rel_t, V_t=V_t, pi_override=pi_override)

    def compute_loss(self, z_int: torch.Tensor, z_tok: torch.Tensor, y_int: torch.Tensor, y_bio_tok: torch.Tensor) -> torch.Tensor:
        if self.mode == "Train_SemLoss_NoDet":
            ce_bio = F.cross_entropy(z_tok.reshape(-1, z_tok.size(-1)), y_bio_tok.reshape(-1), ignore_index=-100)
            ce_int = F.cross_entropy(z_int, y_int)
            loss = ce_bio + 0.6 * ce_int
            valid_tok = (y_bio_tok != -100)
            if valid_tok.any():
                # Intentionally DO NOT detach z_int -> isolates pi-detachment confound!
                pi = F.softmax(z_int, dim=-1)
                sup_V_bio = slot_to_bio_tensor((pi @ self.V_buf).clamp(0.0, 1.0), o_val=1.0).unsqueeze(1)
                p_tok = F.softmax(z_tok, dim=-1)
                valid_mass = (p_tok * sup_V_bio).sum(dim=-1)[valid_tok].clamp(min=1e-6, max=1.0)
                loss = loss + 0.35 * (-torch.log(valid_mass).mean())
            return loss
        return super().compute_loss(z_int, z_tok, y_int, y_bio_tok)


def train_one_massive_en(mode: str, seed: int, pack, tokenizer, injector, device, args, out_dir: Path):
    npz_path = out_dir / f"massive_en_bio_{mode.lower()}_s{seed}.npz"
    if npz_path.exists():
        print(f"[SKIP] {npz_path.name} already exists.", flush=True)
        return

    (tr_w, tr_yi, tr_yb, _), (va_w, va_yi, va_yb, _), (te_w, te_yi, te_yb, _), M_is, intents, _, bio_tags = pack
    n_intents, n_bio = len(intents), len(bio_tags)
    max_w_va, max_w_te = max(len(w) for w in va_w), max(len(w) for w in te_w)
    va_y_arr, va_lens = pad_bio_gold(va_yb, max_w_va)
    te_y_arr, te_lens = pad_bio_gold(te_yb, max_w_te)

    amp_enabled, amp_dtype, use_scaler = get_amp_config(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    print(f"\n=== [Phase 5.6 | MASSIVE en-US | {mode} | s{seed}] ===", flush=True)
    set_seed(seed)
    model = Phase56BIOEncoder(BACKBONE, n_intents=n_intents, n_bio_tags=n_bio, mode=mode, M_is=M_is).to(device)
    ds = MassiveBIODataset(tr_w, tr_yi, tr_yb)
    g = torch.Generator(); g.manual_seed(seed)
    dl = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, generator=g,
        collate_fn=make_bio_collate(tokenizer, MAX_SUBWORDS),
        num_workers=args.num_workers if sys.platform != "win32" else 0,
        pin_memory=(device.type == "cuda"),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, int(0.1 * len(dl) * args.epochs), len(dl) * args.epochs)

    best_score, best_state = -1.0, None
    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for batch in dl:
            ids = batch["input_ids"].to(device, non_blocking=True)
            attn = batch["attention_mask"].to(device, non_blocking=True)
            yi = batch["y_intent"].to(device, non_blocking=True)
            yb = batch["y_bio_tok"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                zi, zt = model.raw_heads(ids, attn)
                loss = model.compute_loss(zi, zt, yi, yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in MASSIVE en {mode} s{seed} ep={ep}")
            if use_scaler:
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            tot_loss += float(loss.item())

        va_zi, _, va_zf = predict_word_raw_and_fused(model, va_w, tokenizer, n_bio, max_w_va, 128, device, amp_enabled, amp_dtype)
        int_acc = 100.0 * float(np.mean(np.argmax(va_zi, 1) == va_yi))
        slot_f1, _ = compute_span_f1(np.argmax(va_zf, -1), va_y_arr, va_lens, bio_tags)
        comb = slot_f1 + 0.15 * int_acc  # exact match with Phase 3/3.5/4 MASSIVE en-US!
        print(f"  [Ep {ep}/{args.epochs}] loss={tot_loss/len(dl):.4f} | val_int={int_acc:.2f}% val_F1={slot_f1:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
        if comb > best_score:
            best_score = comb
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    te_w30 = [injector.inject_words(w, 0.30, lang="en", sample_idx=i) for i, w in enumerate(te_w)]
    z0_a, z0_r, z0_f = predict_word_raw_and_fused(model, te_w, tokenizer, n_bio, max_w_te, 128, device, amp_enabled, amp_dtype)
    z3_a, z3_r, z3_f = predict_word_raw_and_fused(model, te_w30, tokenizer, n_bio, max_w_te, 128, device, amp_enabled, amp_dtype)

    f0_raw = compute_span_f1(np.argmax(z0_r, -1), te_y_arr, te_lens, bio_tags)[0]
    f0_fus = compute_span_f1(np.argmax(z0_f, -1), te_y_arr, te_lens, bio_tags)[0]
    f3_fus = compute_span_f1(np.argmax(z3_f, -1), te_y_arr, te_lens, bio_tags)[0]
    print(f"  [DONE EN {mode} s{seed}] clean_raw={f0_raw:.2f}% clean_fus={f0_fus:.2f}% | eps30_fus={f3_fus:.2f}%", flush=True)

    np.savez_compressed(
        npz_path,
        M_clean=M_is.astype(np.float32),
        bio_tags=np.asarray(bio_tags, dtype=object),
        y_test_aux=te_yi, y_test_bio=te_y_arr, test_lens=te_lens,
        te_eps_00_za=z0_a.astype(np.float32), te_eps_00_zbio_raw=z0_r.astype(np.float16), te_eps_00_zbio_fus=z0_f.astype(np.float16),
        te_eps_30_za=z3_a.astype(np.float32), te_eps_30_zbio_raw=z3_r.astype(np.float16), te_eps_30_zbio_fus=z3_f.astype(np.float16),
    )
    del model
    torch.cuda.empty_cache()


def train_one_speech_massive(locale_short: str, mode: str, seed: int, pack, asr_cache: dict, tokenizer, device, args, out_dir: Path):
    npz_path = out_dir / f"speech_massive_{locale_short}_{mode.lower()}_s{seed}.npz"
    if npz_path.exists():
        print(f"[SKIP] {npz_path.name} already exists.", flush=True)
        return

    (tr_w, tr_yi, tr_yb, _), (va_w, va_yi, va_yb, _), (te_w, te_yi, te_yb, _), M_is, _, _, bio_tags = pack
    n_intents, n_bio = int(M_is.shape[0]), len(bio_tags)
    max_w_va, max_w_te = max(len(w) for w in va_w), max(len(w) for w in te_w)
    y_vb_pad, v_lens = pad_bio_gold(va_yb, max_w_va)
    y_tb_pad, t_lens = pad_bio_gold(te_yb, max_w_te)

    m_idxs = np.asarray(asr_cache["matched_massive_test_indices"], dtype=np.int64)
    asr_words = asr_cache["asr_words"]
    asr_lens = np.asarray([len(w) for w in asr_words], dtype=np.int16)
    max_w_asr = max(int(asr_lens.max()), 1)
    gold_bags_asr = [bio_to_entity_values(te_w[i], np.asarray(te_yb[i], dtype=np.int64), bio_tags) for i in m_idxs]
    y_asr_int = te_yi[m_idxs]

    amp_enabled, amp_dtype, use_scaler = get_amp_config(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    print(f"\n=== [Phase 5.6 | Speech-MASSIVE {locale_short} | {mode} | s{seed}] ===", flush=True)
    set_seed(seed)
    model = Phase56BIOEncoder(BACKBONE, n_intents=n_intents, n_bio_tags=n_bio, mode=mode, M_is=M_is).to(device)
    ds = MassiveBIODataset(tr_w, tr_yi, tr_yb)
    g = torch.Generator(); g.manual_seed(seed)
    dl = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, generator=g,
        collate_fn=make_bio_collate(tokenizer, MAX_SUBWORDS),
        num_workers=args.num_workers if sys.platform != "win32" else 0,
        pin_memory=(device.type == "cuda"),
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, int(0.1 * len(dl) * args.epochs), len(dl) * args.epochs)

    best_f1, best_state = -1.0, None
    t0 = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for batch in dl:
            ids = batch["input_ids"].to(device, non_blocking=True)
            attn = batch["attention_mask"].to(device, non_blocking=True)
            yi = batch["y_intent"].to(device, non_blocking=True)
            yb = batch["y_bio_tok"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                zi, zt = model.raw_heads(ids, attn)
                loss = model.compute_loss(zi, zt, yi, yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in Speech-MASSIVE {locale_short} {mode} s{seed} ep={ep}")
            if use_scaler:
                scaler.scale(loss).backward(); scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            tot_loss += float(loss.item())

        _, _, va_zf = predict_word_raw_and_fused(model, va_w, tokenizer, n_bio, max_w_va, args.batch_size * 2, device, amp_enabled, amp_dtype)
        vf1, _ = compute_span_f1(np.argmax(va_zf, -1), y_vb_pad, v_lens, bio_tags)
        print(f"  [Ep {ep}/{args.epochs}] loss={tot_loss/len(dl):.4f} | val_F1={vf1:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
        if vf1 > best_f1:  # exact match with Phase 5D ru-RU & Phase 5.5C de-DE!
            best_f1 = vf1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    te_za, te_raw, te_fus = predict_word_raw_and_fused(model, te_w, tokenizer, n_bio, max_w_te, args.batch_size * 2, device, amp_enabled, amp_dtype)
    asr_za, asr_raw, asr_fus = predict_word_raw_and_fused(model, asr_words, tokenizer, n_bio, max_w_asr, args.batch_size * 2, device, amp_enabled, amp_dtype)

    cln_f1 = compute_span_f1(np.argmax(te_fus, -1), y_tb_pad, t_lens, bio_tags)[0]
    asr_raw_f1 = compute_asr_entity_value_f1(asr_words, np.argmax(asr_raw, -1), gold_bags_asr, bio_tags)
    asr_f1 = compute_asr_entity_value_f1(asr_words, np.argmax(asr_fus, -1), gold_bags_asr, bio_tags)
    asr_int = 100.0 * float(np.mean(np.argmax(asr_za, 1) == y_asr_int))
    print(f"  [DONE {locale_short.upper()} {mode} s{seed}] clean={cln_f1:.2f}% | ASR_raw={asr_raw_f1:.2f}% ASR_fus={asr_f1:.2f}% | IntAcc={asr_int:.2f}%", flush=True)

    np.savez_compressed(
        npz_path,
        M_clean=M_is.astype(np.float32),
        bio_tags=np.asarray(bio_tags, dtype=object),
        te_eps_00_za=te_za.astype(np.float32), te_eps_00_zbio_raw=te_raw.astype(np.float16), te_eps_00_zbio_fus=te_fus.astype(np.float16),
        y_test_aux=te_yi, y_test_bio=y_tb_pad, test_lens=t_lens,
        asr_za=asr_za.astype(np.float32), asr_zbio_raw=asr_raw.astype(np.float16), asr_zbio_fus=asr_fus.astype(np.float16),
        asr_lens=asr_lens, y_asr_aux=y_asr_int, matched_massive_test_indices=m_idxs,
    )
    del model
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["56a", "56b", "56c"], choices=["56a", "56b", "56c"])
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--ru_asr_cache", type=str, default=str(ROOT / "results" / "phase5" / "speech_massive_ru_whisper_small.json"))
    ap.add_argument("--de_asr_cache", type=str, default=str(ROOT / "results" / "phase55" / "speech_massive_de_whisper_small.json"))
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "phase56"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"=== Phase 5.6 Hardening Suite ({args.tasks}) on {device} ===", flush=True)
    tokenizer = load_pretrained_local_first(AutoTokenizer, BACKBONE)

    pack_en = pack_ru = pack_de = None
    asr_ru = asr_de = None

    if "56a" in args.tasks or "56c" in args.tasks:
        ru_p = Path(args.ru_asr_cache)
        de_p = Path(args.de_asr_cache)
        if not ru_p.exists() or not de_p.exists():
            raise FileNotFoundError(f"Missing cached Whisper ASR JSONs: ru={ru_p.exists()} ({ru_p}), de={de_p.exists()} ({de_p})")
        asr_ru = json.loads(ru_p.read_text(encoding="utf-8"))
        asr_de = json.loads(de_p.read_text(encoding="utf-8"))
        pack_ru = load_massive_bio("ru-RU")
        pack_de = load_massive_de_bio()

    if "56b" in args.tasks or "56c" in args.tasks:
        pack_en = load_massive_bio("en-US")
        injector_en = TextNoiseInjector(seed=2026)

    # ------------------------------------------------------------------
    # Task 5.6A (12 models): Bilingual ASR Loss-Only Baselines (s42-44)
    # ------------------------------------------------------------------
    if "56a" in args.tasks:
        print("\n================ TASK 5.6A: Bilingual ASR Loss-Only Baselines (12 models) ================", flush=True)
        for mode in ["Train_SemanticLoss", "Train_ForbiddenMass"]:
            for seed in [42, 43, 44]:
                train_one_speech_massive("ru", mode, seed, pack_ru, asr_ru, tokenizer, device, args, out_dir)
                train_one_speech_massive("de", mode, seed, pack_de, asr_de, tokenizer, device, args, out_dir)

    # ------------------------------------------------------------------
    # Task 5.6B (9 models): E2E Smooth-Gate & Gradient Ablations (en-US, s42-44)
    # ------------------------------------------------------------------
    if "56b" in args.tasks:
        print("\n================ TASK 5.6B: E2E Smooth-Gate & Gradient Ablations (9 models) ================", flush=True)
        for mode in ["Train_CHRG_TokSmooth", "Train_CHRG_TokDetG", "Train_SemLoss_NoDet"]:
            for seed in [42, 43, 44]:
                train_one_massive_en(mode, seed, pack_en, tokenizer, injector_en, device, args, out_dir)

    # ------------------------------------------------------------------
    # Task 5.6C (24 models): 5-Seed Expansion (seeds 45, 46) across en/ru/de
    # ------------------------------------------------------------------
    if "56c" in args.tasks:
        print("\n================ TASK 5.6C: 5-Seed Expansion (s45, s46) across en/ru/de (24 models) ================", flush=True)
        core_modes = ["NoConst", "Train_BoundedAdd", "Train_EntGate", "Train_CHRG_TokOnly"]
        for seed in [45, 46]:
            for mode in core_modes:
                train_one_massive_en(mode, seed, pack_en, tokenizer, injector_en, device, args, out_dir)
            for mode in core_modes:
                train_one_speech_massive("ru", mode, seed, pack_ru, asr_ru, tokenizer, device, args, out_dir)
            for mode in core_modes:
                train_one_speech_massive("de", mode, seed, pack_de, asr_de, tokenizer, device, args, out_dir)

    print("\n=== PHASE 5.6 GPU HARDENING SUITE COMPLETE (ALL REQUESTED TASKS FINISHED) ===", flush=True)


if __name__ == "__main__":
    main()
