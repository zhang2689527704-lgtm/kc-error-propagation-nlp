"""
Phase 5D — Real ASR Spoken Language Understanding Evaluation (`Speech-MASSIVE` ru-RU)
Addresses real ASR word insertions/deletions/substitutions (beyond word-aligned keyboard typos):
  1. Loads `FBK-MT/Speech-MASSIVE-test` (`ru-RU`) audio and transcribes with `openai/whisper-small`
     (cached cleanly to `speech_massive_ru_whisper_small.json` so re-runs are instant).
  2. Trains 3-seed (`42, 43, 44`) `NoConst`, `Train_BoundedAdd`, `Train_EntGate`, `Train_CHRG_TokOnly`
     on `MASSIVE ru-RU` (`xlm-roberta-base`, FP32 master weights + BF16, resumable).
  3. Evaluates every model on BOTH clean `MASSIVE ru-RU` (exact CoNLL Entity-F1) AND real
     Whisper ASR transcripts of `Speech-MASSIVE ru-RU` (standard SLU spoken entity-value micro-F1
     over `(slot_type, normalized_surface_text)` robust to ASR insertions/deletions).

Resumable per (mode, seed); saves `speech_massive_ru_{mode}_s{seed}.npz` to `--out_dir`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import env_paths  # noqa: E402, F401
from env_paths import load_pretrained_local_first  # noqa: E402

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from bio_causal_engine import compute_span_f1, extract_bio_spans
from data_loaders import load_massive_bio
from run_phase4_massive_bio_ablations import (
    BACKBONE,
    ConstrainedJointIntentSlotBIOExtra,
    MAX_SUBWORDS,
    MassiveBIODataset,
    get_amp_config,
    make_bio_collate,
    pad_bio_gold,
    predict_word_raw_and_fused,
    set_seed,
    slot_to_bio_tensor,
)

MODES_5D = ["NoConst", "Train_BoundedAdd", "Train_EntGate", "Train_CHRG_TokOnly"]


def norm_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def bio_to_entity_values(words: List[str], tag_ids: np.ndarray, bio_tags: List[str]) -> Counter:
    """Convert word sequence + predicted BIO tag IDs to multiset of (slot_type, normalized_text)."""
    L = min(len(words), len(tag_ids))
    spans = extract_bio_spans(tag_ids, L, bio_tags)
    bag = Counter()
    for stype, st, en in spans:
        val = norm_text(" ".join(words[st:en]))
        if val:
            bag[(stype, val)] += 1
    return bag


def compute_asr_entity_value_f1(
    asr_words_list: List[List[str]],
    pred_bio: np.ndarray,
    gold_bags: List[Counter],
    bio_tags: List[str],
) -> float:
    """Standard Speech-MASSIVE spoken slot-value micro-F1 over (slot_type, surface_value) bags."""
    tp = fp = fn = 0
    for words, pseq, gbag in zip(asr_words_list, pred_bio, gold_bags):
        pbag = bio_to_entity_values(words, pseq, bio_tags)
        common = sum((pbag & gbag).values())
        tp += common
        fp += sum(pbag.values()) - common
        fn += sum(gbag.values()) - common
    denom = 2 * tp + fp + fn
    return 100.0 * (2.0 * tp / denom) if denom > 0 else 0.0


def build_or_load_whisper_asr_cache(out_dir: Path, massive_te_words: List[List[str]], massive_te_y_int: np.ndarray, massive_te_y_bio: List[List[int]], bio_tags: List[str], whisper_model: str, device: torch.device) -> dict:
    """Load `FBK-MT/Speech-MASSIVE-test` (`ru-RU`) and transcribe via Whisper (cached to JSON)."""
    cache_path = out_dir / "speech_massive_ru_whisper_small.json"
    if cache_path.exists():
        print(f"[Phase 5D] Loaded cached Whisper ASR transcripts -> {cache_path}", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    from datasets import Audio, load_dataset
    from transformers import pipeline
    import io, soundfile as sf
    from scipy.signal import resample_poly

    print(f"\n=== [Phase 5D] Loading FBK-MT/Speech-MASSIVE-test (ru-RU) & running {whisper_model} ===", flush=True)
    # Build text-normalized lookup from our MASSIVE ru-RU test split
    ref_lookup: Dict[str, int] = {}
    for idx, ws in enumerate(massive_te_words):
        key = norm_text(" ".join(ws))
        if key and key not in ref_lookup:
            ref_lookup[key] = idx

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or True
    ds = load_dataset("FBK-MT/Speech-MASSIVE-test", "ru-RU", split="test", token=hf_token)
    # Use decode=False so datasets>=4.0 does not require torchcodec; decode with soundfile + scipy.
    ds = ds.cast_column("audio", Audio(decode=False))

    asr = pipeline(
        "automatic-speech-recognition",
        model=whisper_model,
        device=0 if device.type == "cuda" else -1,
        dtype=torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16,
    )

    matched_indices = []
    asr_texts = []
    ref_texts = []
    audio_batch = []
    meta_batch = []

    def decode_audio_16k(aud_dict):
        raw_bytes = aud_dict.get("bytes", None)
        try:
            if raw_bytes is not None:
                arr, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
            else:
                arr, sr = sf.read(aud_dict["path"], dtype="float32")
        except Exception:
            import librosa
            src = io.BytesIO(raw_bytes) if raw_bytes is not None else aud_dict["path"]
            arr, sr = librosa.load(src, sr=16000, mono=True)
            return {"array": np.asarray(arr, dtype=np.float32), "sampling_rate": 16000}
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if sr != 16000:
            from math import gcd
            g = gcd(int(sr), 16000)
            arr = resample_poly(arr, 16000 // g, int(sr) // g).astype(np.float32)
            sr = 16000
        return {"array": np.asarray(arr, dtype=np.float32), "sampling_rate": int(sr)}

    def flush_batch():
        if not audio_batch:
            return
        outs = asr(
            audio_batch,
            batch_size=16,
            generate_kwargs={"language": "russian", "task": "transcribe"},
        )
        for o, (m_idx, r_txt) in zip(outs, meta_batch):
            matched_indices.append(m_idx)
            ref_texts.append(r_txt)
            asr_texts.append(o["text"].strip())
        audio_batch.clear()
        meta_batch.clear()

    t0 = time.perf_counter()
    for row in ds:
        r_txt = str(row.get("utt", row.get("text", "")))
        m_idx = ref_lookup.get(norm_text(r_txt))
        if m_idx is None:
            continue
        audio_batch.append(decode_audio_16k(row["audio"]))
        meta_batch.append((m_idx, r_txt))
        if len(audio_batch) >= 64:
            flush_batch()
            if len(matched_indices) % 256 == 0:
                print(f"  Transcribed {len(matched_indices)} matched ru-RU utterances ({time.perf_counter()-t0:.1f}s)", flush=True)
    flush_batch()

    # Compute simple word error rate (WER) via Levenshtein on normalized words
    tot_err = tot_ref = 0
    asr_words_list = []
    for r_txt, a_txt in zip(ref_texts, asr_texts):
        rw = norm_text(r_txt).split()
        aw = norm_text(a_txt).split()
        asr_words_list.append(aw if aw else ["<empty>"])
        # Edit distance
        dp = list(range(len(aw) + 1))
        for i, w1 in enumerate(rw, 1):
            prev = dp[0]
            dp[0] = i
            for j, w2 in enumerate(aw, 1):
                cur = dp[j]
                dp[j] = prev if w1 == w2 else 1 + min(prev, dp[j], dp[j - 1])
                prev = cur
        tot_err += dp[-1]
        tot_ref += max(len(rw), 1)
    wer = 100.0 * tot_err / max(tot_ref, 1)
    print(f"  [DONE Whisper ASR] Matched {len(matched_indices)}/{len(ds)} Speech-MASSIVE ru-RU utterances | WER={wer:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)

    payload = {
        "whisper_model": whisper_model,
        "n_matched": len(matched_indices),
        "wer_pct": round(wer, 2),
        "matched_massive_test_indices": matched_indices,
        "ref_texts": ref_texts,
        "asr_texts": asr_texts,
        "asr_words": asr_words_list,
    }
    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    del asr
    torch.cuda.empty_cache()
    return payload


class UnifiedMassiveBIOEncoder(ConstrainedJointIntentSlotBIOExtra):
    """Supports NoConst, Train_BoundedAdd, Train_EntGate, and Train_CHRG_TokOnly cleanly."""
    def fuse_bio(self, z_int: torch.Tensor, z_tok: torch.Tensor, M_rel_t=None, V_t=None, pi_override=None) -> torch.Tensor:
        if self.mode == "NoConst":
            return z_tok
        M_rel = self.M_rel_buf if M_rel_t is None else M_rel_t
        V = self.V_buf if V_t is None else V_t
        pi = F.softmax(z_int, dim=-1) if pi_override is None else pi_override
        rel_sup = (pi @ M_rel).clamp(min=1e-3, max=1.0)
        if self.mode == "Train_BoundedAdd":
            badd = slot_to_bio_tensor(1.5 * ((pi @ M_rel) - 0.5), o_val=0.0).unsqueeze(1)
            return z_tok + badd
        lp_bio = slot_to_bio_tensor(torch.log(rel_sup), o_val=0.0).unsqueeze(1)
        if self.mode == "Train_EntGate":
            p_c = pi.clamp(min=1e-8)
            ent = -(p_c * torch.log(p_c)).sum(dim=-1, keepdim=True) / np.log(pi.size(-1))
            g_ent = (1.0 - ent).clamp(0.0, 1.0).unsqueeze(-1)
            return z_tok + g_ent * lp_bio
        return super().fuse_bio(z_int, z_tok, M_rel_t=M_rel_t, V_t=V_t, pi_override=pi_override)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=MODES_5D)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--whisper_model", type=str, default="openai/whisper-small")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "phase5"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype, use_scaler = get_amp_config(device)

    (tr_w, tr_yi, tr_yb, _), (va_w, va_yi, va_yb, _), (te_w, te_yi, te_yb, _), M_is, _, _, bio_tags = load_massive_bio("ru-RU")
    n_intents = int(M_is.shape[0])
    n_bio = len(bio_tags)
    max_words_va = max(len(w) for w in va_w)
    max_words_te = max(len(w) for w in te_w)
    y_vb_pad, v_lens = pad_bio_gold(va_yb, max_words_va)
    y_tb_pad, t_lens = pad_bio_gold(te_yb, max_words_te)

    # 1. Build/load real Whisper ASR transcripts on Speech-MASSIVE ru-RU
    asr_cache = build_or_load_whisper_asr_cache(out_dir, te_w, te_yi, te_yb, bio_tags, args.whisper_model, device)
    m_idxs = np.asarray(asr_cache["matched_massive_test_indices"], dtype=np.int64)
    asr_words = asr_cache["asr_words"]
    asr_lens = np.asarray([len(w) for w in asr_words], dtype=np.int16)
    max_words_asr = max(int(asr_lens.max()), 1)
    gold_bags_asr = [bio_to_entity_values(te_w[i], np.asarray(te_yb[i], dtype=np.int64), bio_tags) for i in m_idxs]
    y_asr_int = te_yi[m_idxs]

    tokenizer = load_pretrained_local_first(AutoTokenizer, BACKBONE)

    for mode in args.modes:
        for seed in args.seeds:
            npz_path = out_dir / f"speech_massive_ru_{mode.lower()}_s{seed}.npz"
            if npz_path.exists():
                print(f"[Phase 5D {mode} s{seed}] Already exists, skipping.", flush=True)
                continue

            print(f"\n=== [Phase 5D | MASSIVE ru-RU + Speech-MASSIVE ASR | {mode} | s{seed}] ===", flush=True)
            set_seed(seed)
            model = UnifiedMassiveBIOEncoder(BACKBONE, n_intents=n_intents, n_bio_tags=n_bio, mode=mode, M_is=M_is).to(device)
            ds = MassiveBIODataset(tr_w, tr_yi, tr_yb)
            g = torch.Generator()
            g.manual_seed(seed)
            dl = DataLoader(
                ds, batch_size=args.batch_size, shuffle=True, generator=g,
                collate_fn=make_bio_collate(tokenizer, MAX_SUBWORDS),
                num_workers=args.num_workers if sys.platform != "win32" else 0,
                pin_memory=(device.type == "cuda"),
            )
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
            sched = get_cosine_schedule_with_warmup(opt, int(0.1 * len(dl) * args.epochs), len(dl) * args.epochs)
            scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

            best_f1 = -1.0
            best_state = None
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
                        raise RuntimeError(f"Non-finite loss in MASSIVE ru {mode} s{seed} ep={ep}!")
                    if use_scaler:
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    sched.step()
                    tot_loss += float(loss.item())

                _, _, va_zf = predict_word_raw_and_fused(model, va_w, tokenizer, n_bio, max_words_va, args.batch_size * 2, device, amp_enabled, amp_dtype)
                vf1, _ = compute_span_f1(np.argmax(va_zf, -1), y_vb_pad, v_lens, bio_tags)
                print(f"  [Ep {ep}/{args.epochs}] loss={tot_loss/len(dl):.4f} | val_entity_f1={vf1:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
                if vf1 > best_f1:
                    best_f1 = vf1
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            model.load_state_dict(best_state)
            te_za, te_raw, te_fus = predict_word_raw_and_fused(model, te_w, tokenizer, n_bio, max_words_te, args.batch_size * 2, device, amp_enabled, amp_dtype)
            asr_za, asr_raw, asr_fus = predict_word_raw_and_fused(model, asr_words, tokenizer, n_bio, max_words_asr, args.batch_size * 2, device, amp_enabled, amp_dtype)

            clean_f1, _ = compute_span_f1(np.argmax(te_fus, -1), y_tb_pad, t_lens, bio_tags)
            asr_f1 = compute_asr_entity_value_f1(asr_words, np.argmax(asr_fus, -1), gold_bags_asr, bio_tags)
            asr_int_acc = 100.0 * float(np.mean(np.argmax(asr_za, 1) == y_asr_int))
            print(f"  [DONE {mode} s{seed}] clean_F1={clean_f1:.2f}% | real_ASR_F1={asr_f1:.2f}% | real_ASR_IntentAcc={asr_int_acc:.2f}%", flush=True)

            np.savez_compressed(
                npz_path,
                M_clean=M_is.astype(np.float32),
                bio_tags=np.asarray(bio_tags, dtype=object),
                te_eps_00_za=te_za.astype(np.float32),
                te_eps_00_zbio_raw=te_raw.astype(np.float32),
                te_eps_00_zbio_fus=te_fus.astype(np.float32),
                y_test_aux=te_yi,
                y_test_bio=y_tb_pad,
                test_lens=t_lens,
                asr_za=asr_za.astype(np.float32),
                asr_zbio_raw=asr_raw.astype(np.float32),
                asr_zbio_fus=asr_fus.astype(np.float32),
                asr_lens=asr_lens,
                y_asr_aux=y_asr_int,
                matched_massive_test_indices=m_idxs,
            )
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
