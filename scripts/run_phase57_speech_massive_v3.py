"""
Phase 5.7B — Speech-MASSIVE Native-ID Alignment + Dual-WER (`whisper-small` vs `whisper-large-v3`)
Directly closes two reviewer critiques on bilingual spoken SLU (`ru-RU` & `de-DE`):
  1. Uses `FBK-MT/Speech-MASSIVE-test`'s native `id` column for exact 1-to-1 alignment against
     `AmazonScience/massive` test rows (ZERO normalized-text lookup collisions; also preserves
     `is_verified` metadata for the 2,969 verified vs. 2,974 full evaluation).
  2. Transcribes all 2,974 Russian + 2,974 German utterances with `openai/whisper-large-v3` (BF16)
     to establish a lower-WER gradient (~9-12% WER) alongside `openai/whisper-small` (~16-17% WER).
  3. Trains 3-seed (`42, 43, 44`) core E2E models (`NoConst`, `Train_BoundedAdd`, `Train_EntGate`,
     `Train_CHRG_TokOnly`) and evaluates EACH identical checkpoint simultaneously on:
       - Clean text
       - Native-ID `whisper-small` ASR (high WER)
       - Native-ID `whisper-large-v3` ASR (low WER)

100% resumable per Whisper JSON cache and per (locale, mode, seed) `.npz`.
"""
from __future__ import annotations

import argparse
import gc
import io
import json
import os
import sys
import time
from math import gcd
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import env_paths  # noqa: E402, F401
from env_paths import load_pretrained_local_first  # noqa: E402

import numpy as np
import torch
from scipy.signal import resample_poly
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from bio_causal_engine import compute_span_f1
from data_loaders import SPAN_RE, parse_massive_annot_utt
from run_phase4_massive_bio_ablations import (
    BACKBONE,
    MAX_SUBWORDS,
    MassiveBIODataset,
    get_amp_config,
    make_bio_collate,
    pad_bio_gold,
    predict_word_raw_and_fused,
    set_seed,
)
from run_phase5_speech_massive_asr import (
    MODES_5D,
    UnifiedMassiveBIOEncoder,
    bio_to_entity_values,
    compute_asr_entity_value_f1,
    norm_text,
)


def load_massive_with_ids(locale: str):
    """Load `AmazonScience/massive` (`ru-RU` or `de-DE`) preserving exact native `id` column."""
    from datasets import load_dataset
    from huggingface_hub import HfApi

    api = HfApi()
    repo_files = api.list_repo_files("AmazonScience/massive", repo_type="dataset", revision="refs/convert/parquet")
    data_files = {}
    for sp in ["train", "validation", "test"]:
        matches = [
            f"hf://datasets/AmazonScience/massive@refs/convert/parquet/{f}"
            for f in repo_files if f.startswith(f"{locale}/{sp}/") and f.endswith(".parquet")
        ]
        if not matches:
            matches = [
                f"hf://datasets/AmazonScience/massive@refs/convert/parquet/{f}"
                for f in repo_files if locale in f and sp in f and f.endswith(".parquet")
            ]
        data_files[sp] = matches
    ds = load_dataset("parquet", data_files=data_files)

    tr_intents, tr_annots = list(ds["train"]["intent"]), list(ds["train"]["annot_utt"])
    va_intents, va_annots = list(ds["validation"]["intent"]), list(ds["validation"]["annot_utt"])
    te_intents, te_annots = list(ds["test"]["intent"]), list(ds["test"]["annot_utt"])
    te_ids = [str(x) for x in ds["test"]["id"]]

    intents = sorted(set(tr_intents))
    i2id = {x: i for i, x in enumerate(intents)}
    slot_set = set()
    for u in tr_annots:
        for m in SPAN_RE.finditer(u):
            slot_set.add(m.group(1).strip())
    slots = sorted(slot_set)
    s2id = {s: i for i, s in enumerate(slots)}
    bio_tags = ["O"] + [t for s in slots for t in (f"B-{s}", f"I-{s}")]
    b2id = {t: i for i, t in enumerate(bio_tags)}

    def encode_split(int_list, annot_list):
        words_all: List[List[str]] = []
        y_int = np.array([i2id[x] for x in int_list], dtype=np.int64)
        y_bio: List[List[int]] = []
        y_pres = np.zeros((len(int_list), len(slots)), dtype=np.int64)
        for r, u in enumerate(annot_list):
            ws, ts = parse_massive_annot_utt(u)
            if not ws:
                ws, ts = ["<empty>"], ["O"]
            words_all.append(ws)
            bids = []
            for t in ts:
                if t in b2id:
                    bids.append(b2id[t])
                    if t.startswith("B-") and t[2:] in s2id:
                        y_pres[r, s2id[t[2:]]] = 1
                else:
                    bids.append(0)
            y_bio.append(bids)
        return words_all, y_int, y_bio, y_pres

    tr_pack = encode_split(tr_intents, tr_annots)
    va_pack = encode_split(va_intents, va_annots)
    te_pack = encode_split(te_intents, te_annots)

    M_is = np.zeros((len(intents), len(slots)), dtype=np.float64)
    for i in range(len(intents)):
        idx = (tr_pack[1] == i)
        if idx.sum() > 0:
            M_is[i] = tr_pack[3][idx].mean(axis=0)
    print(f"[MASSIVE {locale} Native-ID] train={len(tr_pack[0])} val={len(va_pack[0])} test={len(te_pack[0])} | unique_ids={len(set(te_ids))}", flush=True)
    return tr_pack, va_pack, te_pack, te_ids, M_is, intents, slots, bio_tags


def compute_wer_list(ref_texts: List[str], asr_texts: List[str]):
    tot_err = tot_ref = 0
    asr_words_list = []
    for r_txt, a_txt in zip(ref_texts, asr_texts):
        rw = norm_text(r_txt).split()
        aw = norm_text(a_txt).split()
        asr_words_list.append(aw if aw else ["<empty>"])
        dp = list(range(len(aw) + 1))
        for i, w1 in enumerate(rw, 1):
            prev = dp[0]; dp[0] = i
            for j, w2 in enumerate(aw, 1):
                cur = dp[j]
                dp[j] = prev if w1 == w2 else 1 + min(prev, dp[j], dp[j - 1])
                prev = cur
        tot_err += dp[-1]; tot_ref += max(len(rw), 1)
    wer = 100.0 * tot_err / max(tot_ref, 1)
    return wer, asr_words_list


def build_or_load_whisper_nativeid(out_dir: Path, locale: str, te_ids: List[str], whisper_model: str, tag: str, device: torch.device) -> dict:
    short = locale.split("-")[0]
    cache_path = out_dir / f"speech_massive_{short}_{tag}_nativeid.json"
    if cache_path.exists():
        print(f"[CACHE] Loaded {cache_path.name}", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    import soundfile as sf
    from datasets import Audio, load_dataset
    from transformers import pipeline

    lang_name = "russian" if short == "ru" else "german"
    print(f"\n=== [Phase 5.7B] Native-ID {whisper_model} on Speech-MASSIVE {locale} ({lang_name}) ===", flush=True)
    id_lookup: Dict[str, int] = {uid: i for i, uid in enumerate(te_ids)}

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or True
    ds = load_dataset("FBK-MT/Speech-MASSIVE-test", locale, split="test", token=hf_token)
    ds = ds.cast_column("audio", Audio(decode=False))
    print("  Speech-MASSIVE columns:", ds.column_names, flush=True)

    asr = pipeline(
        "automatic-speech-recognition",
        model=whisper_model,
        device=0 if device.type == "cuda" else -1,
        dtype=torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16,
    )

    matched_indices, row_ids, ref_texts, asr_texts, is_verified_list = [], [], [], [], []
    audio_batch, meta_batch = [], []

    def decode_16k(aud_dict):
        raw_b = aud_dict.get("bytes", None)
        try:
            arr, sr = sf.read(io.BytesIO(raw_b), dtype="float32") if raw_b is not None else sf.read(aud_dict["path"], dtype="float32")
        except Exception:
            import librosa
            arr, sr = librosa.load(io.BytesIO(raw_b) if raw_b is not None else aud_dict["path"], sr=16000, mono=True)
            return {"array": np.asarray(arr, dtype=np.float32), "sampling_rate": 16000}
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        if sr != 16000:
            g = gcd(int(sr), 16000)
            arr = resample_poly(arr, 16000 // g, int(sr) // g).astype(np.float32)
        return {"array": np.asarray(arr, dtype=np.float32), "sampling_rate": 16000}

    asr_bs = 4 if "large" in whisper_model else 16
    flush_sz = 16 if "large" in whisper_model else 64

    def flush_batch():
        if not audio_batch:
            return
        with torch.inference_mode():
            outs = asr(audio_batch, batch_size=asr_bs, generate_kwargs={"language": lang_name, "task": "transcribe", "max_new_tokens": 128})
        for o, (m_idx, uid, r_txt, ver) in zip(outs, meta_batch):
            matched_indices.append(m_idx)
            row_ids.append(uid)
            ref_texts.append(r_txt)
            asr_texts.append(o["text"].strip())
            is_verified_list.append(ver)
        audio_batch.clear()
        meta_batch.clear()
        if "large" in whisper_model:
            torch.cuda.empty_cache()

    t0 = time.perf_counter()
    for row in ds:
        uid = str(row["id"])
        m_idx = id_lookup.get(uid)
        if m_idx is None:
            continue
        r_txt = str(row.get("utt", row.get("text", "")))
        ver = bool(row.get("is_transcript_verified", row.get("verified", True)))
        audio_batch.append(decode_16k(row["audio"]))
        meta_batch.append((m_idx, uid, r_txt, ver))
        if len(audio_batch) >= flush_sz:
            flush_batch()
            if len(matched_indices) % 256 == 0:
                print(f"  [{locale} {tag}] Transcribed {len(matched_indices)}/{len(ds)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    flush_batch()

    wer, asr_words_list = compute_wer_list(ref_texts, asr_texts)
    assert len(set(matched_indices)) == len(matched_indices), "Native ID alignment must be strictly 1-to-1!"
    print(f"  [DONE {locale} {tag}] Exact 1-to-1 Native-ID matched {len(matched_indices)}/{len(ds)} | WER={wer:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)

    payload = {
        "whisper_model": whisper_model, "locale": locale, "alignment": "native_id_1to1",
        "n_matched": len(matched_indices), "n_unique_matched": len(set(matched_indices)),
        "wer_pct": round(wer, 2),
        "ids": row_ids, "matched_massive_test_indices": matched_indices,
        "is_verified": is_verified_list,
        "ref_texts": ref_texts, "asr_texts": asr_texts, "asr_words": asr_words_list,
    }
    cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    del asr
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def run_locale(locale: str, args, device: torch.device, tokenizer, out_dir: Path):
    short = locale.split("-")[0]
    tr_pack, va_pack, te_pack, te_ids, M_is, _, _, bio_tags = load_massive_with_ids(locale)
    (tr_w, tr_yi, tr_yb, _), (va_w, va_yi, va_yb, _), (te_w, te_yi, te_yb, _) = tr_pack, va_pack, te_pack
    n_intents, n_bio = int(M_is.shape[0]), len(bio_tags)
    max_w_va, max_w_te = max(len(w) for w in va_w), max(len(w) for w in te_w)
    y_vb_pad, v_lens = pad_bio_gold(va_yb, max_w_va)
    y_tb_pad, t_lens = pad_bio_gold(te_yb, max_w_te)

    # Build/load BOTH native-ID Whisper caches (large-v3 + small)
    cache_v3 = build_or_load_whisper_nativeid(out_dir, locale, te_ids, "openai/whisper-large-v3", "whisper_large_v3", device)
    cache_sm = build_or_load_whisper_nativeid(out_dir, locale, te_ids, "openai/whisper-small", "whisper_small", device)

    def prep_asr(cache):
        m_idxs = np.asarray(cache["matched_massive_test_indices"], dtype=np.int64)
        aw = cache["asr_words"]
        alens = np.asarray([len(w) for w in aw], dtype=np.int16)
        max_wa = max(int(alens.max()), 1)
        gbags = [bio_to_entity_values(te_w[i], np.asarray(te_yb[i], dtype=np.int64), bio_tags) for i in m_idxs]
        return m_idxs, aw, alens, max_wa, gbags

    m_v3, aw_v3, al_v3, mw_v3, gb_v3 = prep_asr(cache_v3)
    m_sm, aw_sm, al_sm, mw_sm, gb_sm = prep_asr(cache_sm)
    amp_enabled, amp_dtype, use_scaler = get_amp_config(device)

    for mode in args.modes:
        for seed in args.seeds:
            npz_path = out_dir / f"speech_massive_{short}_dualwer_{mode.lower()}_s{seed}.npz"
            if npz_path.exists():
                print(f"[SKIP] {npz_path.name} already exists.", flush=True)
                continue

            print(f"\n=== [Phase 5.7B Dual-WER | {locale} | {mode} | s{seed}] ===", flush=True)
            set_seed(seed)
            model = UnifiedMassiveBIOEncoder(BACKBONE, n_intents, n_bio, mode=mode, M_is=M_is).to(device)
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
                        zi, zb = model.raw_heads(ids, attn)
                        loss = model.compute_loss(zi, zb, yi, yb)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f"Non-finite loss in {locale} {mode} s{seed} ep={ep}")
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

                _, _, va_zf = predict_word_raw_and_fused(model, va_w, tokenizer, max_w_va, n_bio, 128, device, amp_enabled, amp_dtype)
                vf1, _ = compute_span_f1(np.argmax(va_zf, axis=-1), y_vb_pad, v_lens, bio_tags)
                print(f"  [Ep {ep}/{args.epochs}] loss={tot_loss/len(dl):.4f} | val_f1={vf1:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
                if vf1 > best_f1:
                    best_f1 = vf1
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            model.load_state_dict(best_state)
            te_zi, te_zr, te_zf = predict_word_raw_and_fused(model, te_w, tokenizer, max_w_te, n_bio, 128, device, amp_enabled, amp_dtype)
            sm_zi, sm_zr, sm_zf = predict_word_raw_and_fused(model, aw_sm, tokenizer, mw_sm, n_bio, 128, device, amp_enabled, amp_dtype)
            v3_zi, v3_zr, v3_zf = predict_word_raw_and_fused(model, aw_v3, tokenizer, mw_v3, n_bio, 128, device, amp_enabled, amp_dtype)

            f1_cln, _ = compute_span_f1(np.argmax(te_zf, axis=-1), y_tb_pad, t_lens, bio_tags)
            f1_sm = compute_asr_entity_value_f1(aw_sm, np.argmax(sm_zf, axis=-1), gb_sm, bio_tags)
            f1_v3 = compute_asr_entity_value_f1(aw_v3, np.argmax(v3_zf, axis=-1), gb_v3, bio_tags)
            f1_v3_raw = compute_asr_entity_value_f1(aw_v3, np.argmax(v3_zr, axis=-1), gb_v3, bio_tags)
            print(f"  [DONE {locale} {mode} s{seed}] Clean={f1_cln:.2f}% | Small(WER {cache_sm['wer_pct']}%)={f1_sm:.2f}% | LargeV3(WER {cache_v3['wer_pct']}%)={f1_v3:.2f}% (raw_z0={f1_v3_raw:.2f}%)", flush=True)

            np.savez_compressed(
                npz_path,
                locale=locale, mode=mode, seed=seed,
                M_clean=M_is, bio_tags=np.asarray(bio_tags, dtype=object),
                y_test_aux=te_yi, y_test_bio=y_tb_pad, test_lens=t_lens,
                te_clean_za=te_zi.astype(np.float32), te_clean_zraw=te_zr.astype(np.float32), te_clean_zfus=te_zf.astype(np.float32),
                sm_matched_idx=m_sm, sm_lens=al_sm, sm_wer=cache_sm["wer_pct"],
                sm_za=sm_zi.astype(np.float32), sm_zraw=sm_zr.astype(np.float32), sm_zfus=sm_zf.astype(np.float32),
                v3_matched_idx=m_v3, v3_lens=al_v3, v3_wer=cache_v3["wer_pct"],
                v3_za=v3_zi.astype(np.float32), v3_zraw=v3_zr.astype(np.float32), v3_zfus=v3_zf.astype(np.float32),
            )
            del model
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--locales", nargs="+", default=["ru-RU", "de-DE"], choices=["ru-RU", "de-DE"])
    ap.add_argument("--modes", nargs="+", default=MODES_5D)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "phase57"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_pretrained_local_first(AutoTokenizer, BACKBONE)

    for loc in args.locales:
        run_locale(loc, args, device, tokenizer, out_dir)
    print("\n=== Phase 5.7B Native-ID Dual-WER Speech-MASSIVE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
