"""
Phase 5.7 Full Statistical & Integrity Audit Script (CPU / RTX 5060)
Audits all 42 Phase 5.7 artifacts saved in `results/phase57/`:
  - NaN / Inf integrity check across all 38 `.npz` files
  - Task 5.7C: Qwen2.5-7B-Instruct (4-bit NF4, 7-shot) vs BF16 7B & NF4 14B (GoE & WOS)
  - Task 5.7B: Speech-MASSIVE Native-ID 1-to-1 Alignment + Dual-WER (whisper-small vs whisper-large-v3)
               on Russian (`ru-RU`) & German (`de-DE`), including K=10 KB drift & verified-subset check
  - Task 5.7A: BIO-CRF (`NoConst_CRF`, `Train_BoundedAdd_CRF`, `Train_EntGate_CRF`, `Train_CHRG_TokOnly_CRF`)
               on MASSIVE `en-US` with exact Viterbi decoding on Clean, Noisy, Raw-z0, and K=10 KB drift

Writes complete reproducible JSON to `results/phase57/phase57_full_audit.json`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from scipy.stats import t as student_t
from sklearn.metrics import f1_score, roc_auc_score

from bio_causal_engine import _slot_vec_to_bio_vec, compute_span_f1
from causal_engine import entropy_norm, jsd_norm
from noise_and_graph import corrupt_knowledge_matrix
from run_phase4_massive_bio_ablations import inject_aux_errors_entropy_preserving
from run_phase5_speech_massive_asr import bio_to_entity_values, compute_asr_entity_value_f1

P57_DIR = ROOT / "results" / "phase57"
P3_DIR = ROOT / "results" / "phase3"
K_KB = 10
N_BOOT = 2000


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    idx = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    rmax = 0.0
    for rank, i in enumerate(idx):
        rmax = max(rmax, min(1.0, (m - rank) * float(pvals[i])))
        adj[i] = rmax
    return [round(float(x), 5) for x in adj]


def paired_t_summary(deltas: List[float]) -> dict:
    arr = np.asarray(deltas, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else 0.0
    if se < 1e-12:
        t_stat = float("inf") if abs(mean) > 1e-12 else 0.0
        p_val = 0.0 if abs(mean) > 1e-12 else 1.0
        ci_lo = ci_hi = mean
    else:
        t_stat = mean / se
        p_val = float(2.0 * student_t.sf(abs(t_stat), df=n - 1))
        crit = float(student_t.ppf(0.975, df=n - 1))
        ci_lo, ci_hi = mean - crit * se, mean + crit * se
    return {
        "mean": round(mean, 2),
        "sd": round(sd, 2),
        "per_seed": [round(float(x), 2) for x in arr],
        "n_pos": int(np.sum(arr > 0)),
        "df": n - 1,
        "t_stat": round(t_stat, 3) if np.isfinite(t_stat) else 999.0,
        "p_t": round(p_val, 5),
        "ci_lo": round(ci_lo, 2),
        "ci_hi": round(ci_hi, 2),
    }


def fast_macro_f1_boot(y_true: np.ndarray, pred_a_list: List[np.ndarray], pred_b_list: List[np.ndarray], n_cls: int, rng) -> dict:
    N = len(y_true)
    bdiffs = np.empty(N_BOOT, dtype=np.float64)
    # Vectorized per-class confusion counts per bootstrap replicate
    def mf1(yt, yp):
        tp = np.bincount(yt[yt == yp], minlength=n_cls).astype(np.float64)
        fp = np.bincount(yp[yt != yp], minlength=n_cls).astype(np.float64)
        fn = np.bincount(yt[yt != yp], minlength=n_cls).astype(np.float64)
        denom = 2.0 * tp + fp + fn
        f1s = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1.0), 0.0)
        return 100.0 * float(f1s.mean())

    obs = float(np.mean([mf1(y_true, a) - mf1(y_true, b) for a, b in zip(pred_a_list, pred_b_list)]))
    for b in range(N_BOOT):
        idx = rng.integers(0, N, size=N)
        yt_b = y_true[idx]
        bdiffs[b] = np.mean([mf1(yt_b, a[idx]) - mf1(yt_b, b[idx]) for a, b in zip(pred_a_list, pred_b_list)])
    lo, hi = np.percentile(bdiffs, [2.5, 97.5])
    p = float(2.0 * min(np.mean(bdiffs <= 0.0), np.mean(bdiffs >= 0.0)))
    return {"diff": round(obs, 2), "ci_lo": round(float(lo), 2), "ci_hi": round(float(hi), 2), "p_raw": round(p, 5)}


def fast_bag_f1_boot(tp_a_list, fp_a_list, fn_a_list, tp_b_list, fp_b_list, fn_b_list, rng) -> dict:
    N = len(tp_a_list[0])
    M = len(tp_a_list)
    tpa = np.stack(tp_a_list); fpa = np.stack(fp_a_list); fna = np.stack(fn_a_list)
    tpb = np.stack(tp_b_list); fpb = np.stack(fp_b_list); fnb = np.stack(fn_b_list)

    def f1_vec(tp, fp, fn):
        num = 2.0 * tp.sum(axis=1)
        den = num + fp.sum(axis=1) + fn.sum(axis=1)
        return 100.0 * np.where(den > 0, num / np.maximum(den, 1.0), 0.0)

    obs = float(np.mean(f1_vec(tpa, fpa, fna) - f1_vec(tpb, fpb, fnb)))
    bdiffs = np.empty(N_BOOT, dtype=np.float64)
    for b in range(N_BOOT):
        idx = rng.integers(0, N, size=N)
        bdiffs[b] = float(np.mean(
            f1_vec(tpa[:, idx], fpa[:, idx], fna[:, idx]) - f1_vec(tpb[:, idx], fpb[:, idx], fnb[:, idx])
        ))
    lo, hi = np.percentile(bdiffs, [2.5, 97.5])
    p = float(2.0 * min(np.mean(bdiffs <= 0.0), np.mean(bdiffs >= 0.0)))
    return {"diff": round(obs, 2), "ci_lo": round(float(lo), 2), "ci_hi": round(float(hi), 2), "p_raw": round(p, 5)}


def per_utt_bag_counts(words_list, pred_bio, gold_bags, bio_tags):
    from collections import Counter
    N = len(words_list)
    tp = np.zeros(N, dtype=np.int32)
    fp = np.zeros(N, dtype=np.int32)
    fn = np.zeros(N, dtype=np.int32)
    for i in range(N):
        pb = bio_to_entity_values(words_list[i], pred_bio[i], bio_tags)
        gb = gold_bags[i]
        cp, cg = Counter(pb), Counter(gb)
        inter = sum((cp & cg).values())
        tp[i] = inter
        fp[i] = sum(cp.values()) - inter
        fn[i] = sum(cg.values()) - inter
    return tp, fp, fn


def per_utt_span_counts(pred_bio, gold_bio, lens, bio_tags):
    def get_spans(seq, L):
        spans = set()
        cur_t, cur_s = None, None
        for i in range(int(L)):
            tag = str(bio_tags[int(seq[i])])
            if tag.startswith("B-"):
                if cur_t is not None:
                    spans.add((cur_t, cur_s, i))
                cur_t, cur_s = tag[2:], i
            elif tag.startswith("I-"):
                if cur_t != tag[2:]:
                    if cur_t is not None:
                        spans.add((cur_t, cur_s, i))
                    cur_t, cur_s = tag[2:], i
            else:
                if cur_t is not None:
                    spans.add((cur_t, cur_s, i))
                cur_t, cur_s = None, None
        if cur_t is not None:
            spans.add((cur_t, cur_s, int(L)))
        return spans

    N = len(lens)
    tp = np.zeros(N, dtype=np.int32)
    fp = np.zeros(N, dtype=np.int32)
    fn = np.zeros(N, dtype=np.int32)
    for i in range(N):
        ps = get_spans(pred_bio[i], lens[i])
        gs = get_spans(gold_bio[i], lens[i])
        inter = len(ps & gs)
        tp[i] = inter
        fp[i] = len(ps) - inter
        fn[i] = len(gs) - inter
    return tp, fp, fn


def count_illegal_bio(pred_bio, lens, bio_tags) -> int:
    bad = 0
    for i in range(len(lens)):
        prev = "O"
        for t in range(int(lens[i])):
            cur = str(bio_tags[int(pred_bio[i, t])])
            if cur.startswith("I-"):
                s = cur[2:]
                if prev not in (f"B-{s}", f"I-{s}"):
                    bad += 1
            prev = cur
    return bad


def viterbi_decode_batch(emissions: np.ndarray, lens: np.ndarray, transitions: np.ndarray, start_t: np.ndarray, end_t: np.ndarray, device: torch.device) -> np.ndarray:
    """Fast GPU/CPU vectorized exact Viterbi decoding."""
    N, W, C = emissions.shape
    tr = torch.tensor(transitions, dtype=torch.float32, device=device)
    st = torch.tensor(start_t, dtype=torch.float32, device=device)
    en = torch.tensor(end_t, dtype=torch.float32, device=device)
    out = np.zeros((N, W), dtype=np.int64)
    bs = 256
    with torch.no_grad():
        for s in range(0, N, bs):
            e = min(N, s + bs)
            em = torch.tensor(emissions[s:e], dtype=torch.float32, device=device)
            B = e - s
            ls = lens[s:e]
            max_l = int(ls.max())
            em = em[:, :max_l, :]
            m = torch.zeros((B, max_l), dtype=torch.bool, device=device)
            for bi in range(B):
                m[bi, :int(ls[bi])] = True
            score = st.unsqueeze(0) + em[:, 0, :]
            bps = []
            for w in range(1, max_l):
                mw = m[:, w].unsqueeze(1)
                ns = score.unsqueeze(2) + tr.unsqueeze(0)
                best_s, best_p = ns.max(dim=1)
                score = torch.where(mw, best_s + em[:, w, :], score)
                bps.append(best_p.cpu().numpy())
            score = score + en.unsqueeze(0)
            best_last = score.argmax(dim=1).cpu().numpy()
            for bi in range(B):
                L = int(ls[bi])
                if L <= 0:
                    continue
                tag = int(best_last[bi])
                out[s + bi, L - 1] = tag
                for w in range(L - 2, -1, -1):
                    tag = int(bps[w][bi, tag])
                    out[s + bi, w] = tag
    return out


def fuse_bio_np(mode: str, z_raw: np.ndarray, pi: np.ndarray, M_use: np.ndarray, V_use: np.ndarray) -> np.ndarray:
    base_mode = mode.replace("_CRF", "")
    if base_mode == "NoConst":
        return z_raw
    rm = np.clip(M_use.max(axis=1, keepdims=True), 1e-6, None)
    M_rel = np.clip(M_use / rm, 0.0, 1.0)
    if base_mode == "Train_BoundedAdd":
        add_bio = 1.5 * _slot_vec_to_bio_vec((pi @ M_rel - 0.5).astype(np.float32), o_val=0.0)[:, None, :]
        return z_raw + add_bio
    lp_bio = _slot_vec_to_bio_vec(np.log(np.clip(pi @ M_rel, 1e-3, 1.0)).astype(np.float32), o_val=0.0)[:, None, :]
    if base_mode == "Train_EntGate":
        g = (1.0 - entropy_norm(pi)).astype(np.float32)[:, None, None]
        return z_raw + g * lp_bio
    if base_mode == "Train_CHRG_TokOnly":
        pt = softmax(z_raw.astype(np.float32), axis=-1)
        q_ent = np.clip(1.0 - pt[:, :, 0], 0.0, 1.0)
        q_slot = pt[:, :, 1::2] + pt[:, :, 2::2]
        pv = np.clip(pi @ V_use, 0.0, 1.0).astype(np.float32)
        r_t = np.clip(np.einsum("nts,ns->nt", q_slot, pv) / np.maximum(q_ent, 1e-6), 0.0, 1.0)
        g_tok = np.where(q_ent < 0.20, 1.0, r_t).astype(np.float32)
        return z_raw + g_tok[:, :, None] * lp_bio
    raise ValueError(mode)


def fit_T_uncapped(z: np.ndarray, y: np.ndarray) -> float:
    def nll(lt):
        p = np.clip(softmax(z / np.exp(lt), axis=1), 1e-12, 1.0)
        return -float(np.mean(np.log(p[np.arange(len(y)), y])))
    return float(np.exp(minimize_scalar(nll, bounds=(np.log(0.1), np.log(500.0)), method="bounded").x))


def audit_nan() -> dict:
    npzs = sorted(P57_DIR.glob("*.npz"))
    bad = []
    for p in npzs:
        d = np.load(p, allow_pickle=True)
        for k in d.files:
            arr = d[k]
            if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
                bad.append(f"{p.name}:{k}")
    print(f"[NaN Audit] Checked {len(npzs)} Phase 5.7 .npz files -> {len(bad)} non-finite arrays.", flush=True)
    return {"n_npz": len(npzs), "non_finite": bad}


def audit_57c_qwen7b_nf4() -> dict:
    print("\n=== Task 5.7C: Qwen2.5-7B-Instruct (4-bit NF4, 7-Shot) ===", flush=True)
    out = {}
    rng = np.random.default_rng(2026057)
    for ds, n_cls, base_fmt, llm_name in [
        ("GoE", 28, "goemotions_noconst_s{s}.npz", "llm_qwen25_7b_nf4_7shot_goemotions_aux.npz"),
        ("WOS", 134, "wos_roberta_s{s}.npz", "llm_qwen25_7b_nf4_7shot_wos_aux.npz"),
    ]:
        dl = np.load(P57_DIR / llm_name, allow_pickle=True)
        va_za, va_ya = dl["val_za"].astype(np.float64), dl["y_val_aux"]
        te0_za, te30_za, te_ya = dl["te_eps_00_za"].astype(np.float64), dl["te_eps_30_za"].astype(np.float64), dl["y_test_aux"]
        T = fit_T_uncapped(va_za, va_ya)
        pi0, pi30 = softmax(te0_za, axis=1), softmax(te30_za, axis=1)
        pi0_T, pi30_T = softmax(te0_za / T, axis=1), softmax(te30_za / T, axis=1)
        ok0 = (pi0.argmax(1) == te_ya)
        acc0 = round(100.0 * float(ok0.mean()), 2)
        hc80 = round(100.0 * float((pi0[~ok0].max(1) >= 0.80).mean()), 1)

        sh_errs, f_ent, f_hyb = [], [], []
        regs = {"eps00": {}, "eps30": {}, "wrong40": {}}
        for rk in regs:
            for m in ["NoConst", "EntGate", "Temp_Ent", "CHRG_Hybrid", "CoCoA_Renyi"]:
                regs[rk][m] = []
        preds_store = {rk: {m: [] for m in ["NoConst", "EntGate", "Temp_Ent", "CHRG_Hybrid", "CoCoA_Renyi"]} for rk in regs}
        ym_ref = None

        for s in [42, 43, 44]:
            db = np.load(P3_DIR / base_fmt.format(s=s), allow_pickle=True)
            ym = db["y_test_main"]; ym_ref = ym
            M = db["M_clean"].astype(np.float64); V = (M > 0).astype(np.float64)
            z0 = db["te_eps_00_zm"].astype(np.float64)
            z30 = db["te_eps_30_zm"].astype(np.float64)
            m_err = (z0.argmax(1) != ym)
            sh_errs.append(100.0 * float((~ok0[m_err]).mean()))

            # Flip-AUROC on ungated clean
            lp_u = np.log(np.clip(pi0 @ M, 1e-6, 1.0))
            p_base = z0.argmax(1); p_ung = (z0 + lp_u).argmax(1)
            b_ok = (p_base == ym); u_ok = (p_ung == ym)
            fl = (p_ung != p_base) & (b_ok != u_ok)
            y_fl = (u_ok & (~b_ok))[fl].astype(int)
            pm0 = softmax(z0, axis=1)
            q0 = np.clip(pi0 @ M, 1e-6, 1.0); q0 /= q0.sum(1, keepdims=True)
            s_ent = 1.0 - entropy_norm(pi0)
            s_hyb = np.sum(pm0 * (pi0 @ V), 1) * (0.5 + 0.5 * (1.0 - jsd_norm(pm0, q0)))
            f_ent.append(float(roc_auc_score(y_fl, s_ent[fl])))
            f_hyb.append(float(roc_auc_score(y_fl, s_hyb[fl])))

            def run_one(z_cur, pi_cur, piT_cur, Mk, Vk):
                pm = softmax(z_cur, axis=1)
                lp = np.log(np.clip(pi_cur @ Mk, 1e-6, 1.0))
                lpT = np.log(np.clip(piT_cur @ Mk, 1e-6, 1.0))
                q = np.clip(pi_cur @ Mk, 1e-6, 1.0); q /= q.sum(1, keepdims=True)
                ge = (1.0 - entropy_norm(pi_cur))[:, None]
                gt = (1.0 - entropy_norm(piT_cur))[:, None]
                gh = (np.sum(pm * (pi_cur @ Vk), 1) * (0.5 + 0.5 * (1.0 - jsd_norm(pm, q))))[:, None]
                d05 = -2.0 * np.log(np.clip(np.sum(np.sqrt(np.clip(pm, 1e-12, 1.0) * np.clip(q, 1e-12, 1.0)), 1), 1e-12, 1.0))
                gc = (1.0 / (1.0 + np.exp(-2.0 * (entropy_norm(pm) - entropy_norm(pi_cur)))) * np.exp(-d05))[:, None]
                return {
                    "NoConst": z_cur.argmax(1),
                    "EntGate": (z_cur + ge * lp).argmax(1),
                    "Temp_Ent": (z_cur + gt * lpT).argmax(1),
                    "CHRG_Hybrid": (z_cur + gh * lp).argmax(1),
                    "CoCoA_Renyi": (z_cur + gc * lp).argmax(1),
                }

            for rk, zc, pic, pitc in [("eps00", z0, pi0, pi0_T), ("eps30", z30, pi30, pi30_T)]:
                ps = run_one(zc, pic, pitc, M, V)
                for m, pr in ps.items():
                    regs[rk][m].append(100.0 * float(f1_score(ym, pr, average="macro", zero_division=0)))
                    preds_store[rk][m].append(pr)

            w_acc = {m: [] for m in regs["wrong40"]}
            for dr in range(K_KB):
                Mk, Vk = corrupt_knowledge_matrix(M, "wrong_rows", 0.40, seed=s + dr * 100, row_normalize=True)
                ps = run_one(z0, pi0, pi0_T, Mk, Vk)
                for m, pr in ps.items():
                    w_acc[m].append(100.0 * float(f1_score(ym, pr, average="macro", zero_division=0)))
                    preds_store["wrong40"][m].append(pr)
            for m in w_acc:
                regs["wrong40"][m].append(float(np.mean(w_acc[m])))

        # m=3 Holm bootstraps for Hyb - TempE
        boots = {}
        raw_ps = []
        for rk in ["eps00", "eps30", "wrong40"]:
            b = fast_macro_f1_boot(ym_ref, preds_store[rk]["CHRG_Hybrid"], preds_store[rk]["Temp_Ent"], n_cls, rng)
            boots[rk] = b
            raw_ps.append(b["p_raw"])
        adj_ps = holm_adjust(raw_ps)
        for rk, ap in zip(["eps00", "eps30", "wrong40"], adj_ps):
            boots[rk]["p_holm"] = ap

        summary = {
            "aux_acc": acc0, "sh_err": round(float(np.mean(sh_errs)), 1), "hc80": hc80,
            "T_uncapped": round(T, 2),
            "flip_auroc_ent": round(float(np.mean(f_ent)), 3),
            "flip_auroc_hyb": round(float(np.mean(f_hyb)), 3),
            "macro_f1_ddof1": {
                rk: {m: {"mean": round(float(np.mean(v)), 2), "sd": round(float(np.std(v, ddof=1)), 2)} for m, v in regs[rk].items()}
                for rk in regs
            },
            "hyb_vs_tempe_boot_m3": boots,
        }
        out[ds] = summary
        w_hyb = summary["macro_f1_ddof1"]["wrong40"]["CHRG_Hybrid"]["mean"]
        w_tmp = summary["macro_f1_ddof1"]["wrong40"]["Temp_Ent"]["mean"]
        print(f"  [{ds} 7B-NF4] AuxAcc={acc0:.2f}%, ShErr={summary['sh_err']:.1f}%, HC80={hc80:.1f}%, T={T:.2f}, FlipAUC Ent={summary['flip_auroc_ent']:.3f}/Hyb={summary['flip_auroc_hyb']:.3f} | Wr40 Hyb={w_hyb:.2f} vs TempE={w_tmp:.2f} ({boots['wrong40']['diff']:+.2f}, p_holm={boots['wrong40']['p_holm']})", flush=True)
    return out


def audit_57b_speech_dualwer() -> dict:
    print("\n=== Task 5.7B: Speech-MASSIVE Native-ID Dual-WER (whisper-small vs whisper-large-v3) ===", flush=True)
    from data_loaders import SPAN_RE, parse_massive_annot_utt
    from datasets import load_dataset
    from huggingface_hub import HfApi

    out = {}
    rng = np.random.default_rng(2026058)
    modes = ["NoConst", "Train_BoundedAdd", "Train_EntGate", "Train_CHRG_TokOnly"]
    api = HfApi()
    repo_files = api.list_repo_files("AmazonScience/massive", repo_type="dataset", revision="refs/convert/parquet")

    for locale, short in [("ru-RU", "ru"), ("de-DE", "de")]:
        c_sm = json.loads((P57_DIR / f"speech_massive_{short}_whisper_small_nativeid.json").read_text(encoding="utf-8"))
        c_v3 = json.loads((P57_DIR / f"speech_massive_{short}_whisper_large_v3_nativeid.json").read_text(encoding="utf-8"))
        ver_mask_sm = np.asarray(c_sm["is_verified"], dtype=bool)
        ver_mask_v3 = np.asarray(c_v3["is_verified"], dtype=bool)

        # Load test words + gold BIO to compute exact gold slot-value bags
        matches = [f"hf://datasets/AmazonScience/massive@refs/convert/parquet/{f}" for f in repo_files if f.startswith(f"{locale}/test/") and f.endswith(".parquet")]
        ds_te = load_dataset("parquet", data_files={"test": matches})["test"]
        tr_matches = [f"hf://datasets/AmazonScience/massive@refs/convert/parquet/{f}" for f in repo_files if f.startswith(f"{locale}/train/") and f.endswith(".parquet")]
        ds_tr = load_dataset("parquet", data_files={"train": tr_matches})["train"]
        slot_set = {m.group(1).strip() for u in ds_tr["annot_utt"] for m in SPAN_RE.finditer(u)}
        slots = sorted(slot_set)
        bio_tags = ["O"] + [t for s in slots for t in (f"B-{s}", f"I-{s}")]
        b2id = {t: i for i, t in enumerate(bio_tags)}
        te_w, te_yb = [], []
        for u in ds_te["annot_utt"]:
            ws, ts = parse_massive_annot_utt(u)
            if not ws:
                ws, ts = ["<empty>"], ["O"]
            te_w.append(ws)
            te_yb.append(np.array([b2id.get(t, 0) for t in ts], dtype=np.int64))

        gb_sm = [bio_to_entity_values(te_w[i], te_yb[i], bio_tags) for i in c_sm["matched_massive_test_indices"]]
        gb_v3 = [bio_to_entity_values(te_w[i], te_yb[i], bio_tags) for i in c_v3["matched_massive_test_indices"]]
        aw_sm, aw_v3 = c_sm["asr_words"], c_v3["asr_words"]

        loc_res = {
            "n_matched": c_v3["n_matched"],
            "n_unique": c_v3["n_unique_matched"],
            "n_verified": int(ver_mask_v3.sum()),
            "wer_small": c_sm["wer_pct"],
            "wer_large_v3": c_v3["wer_pct"],
            "models_3seed_ddof1": {},
            "tests": {},
        }
        # Store per-seed counts for exact bootstraps
        bag_counts = {wtag: {m: {rk: [] for rk in ["asr", "drop50", "wrong40", "perm"]} for m in modes} for wtag in ["small", "v3"]}
        per_seed_scores = {wtag: {m: {rk: [] for rk in ["asr", "asr_ver", "raw_z0", "int_acc", "drop50", "wrong40", "perm"]} for m in modes} for wtag in ["small", "v3"]}
        clean_scores = {m: [] for m in modes}

        for mode in modes:
            for s in [42, 43, 44]:
                d = np.load(P57_DIR / f"speech_massive_{short}_dualwer_{mode.lower()}_s{s}.npz", allow_pickle=True)
                M = d["M_clean"].astype(np.float64)
                y_aux_te = d["y_test_aux"]; y_bio_te = d["y_test_bio"]; t_lens = d["test_lens"]
                cf1, _ = compute_span_f1(np.argmax(d["te_clean_zfus"], axis=-1), y_bio_te, t_lens, bio_tags)
                clean_scores[mode].append(cf1)

                for wtag, pref, aw, gb, vmask in [
                    ("small", "sm", aw_sm, gb_sm, ver_mask_sm),
                    ("v3", "v3", aw_v3, gb_v3, ver_mask_v3),
                ]:
                    za = d[f"{pref}_za"].astype(np.float64)
                    zraw = d[f"{pref}_zraw"].astype(np.float32)
                    zfus = d[f"{pref}_zfus"].astype(np.float32)
                    midx = d[f"{pref}_matched_idx"]
                    pi = softmax(za, axis=1)
                    pf = np.argmax(zfus, axis=-1)
                    pr = np.argmax(zraw, axis=-1)
                    f1_asr = compute_asr_entity_value_f1(aw, pf, gb, bio_tags)
                    f1_raw = compute_asr_entity_value_f1(aw, pr, gb, bio_tags)
                    iacc = 100.0 * float(np.mean(np.argmax(za, 1) == y_aux_te[midx]))
                    tp, fp, fn = per_utt_bag_counts(aw, pf, gb, bio_tags)
                    bag_counts[wtag][mode]["asr"].append((tp, fp, fn))
                    # Verified-only F1
                    tp_v, fp_v, fn_v = tp[vmask].sum(), fp[vmask].sum(), fn[vmask].sum()
                    f1_ver = 100.0 * (2.0 * tp_v / max(2.0 * tp_v + fp_v + fn_v, 1.0))

                    per_seed_scores[wtag][mode]["asr"].append(f1_asr)
                    per_seed_scores[wtag][mode]["asr_ver"].append(float(f1_ver))
                    per_seed_scores[wtag][mode]["raw_z0"].append(f1_raw)
                    per_seed_scores[wtag][mode]["int_acc"].append(iacc)

                    for dr_name, kmode, rate in [("drop50", "drop", 0.50), ("wrong40", "wrong_rows", 0.40), ("perm", "permute", 1.0)]:
                        dk_f1 = []
                        for dr in range(K_KB):
                            Mk, Vk = corrupt_knowledge_matrix(M, kmode, rate, seed=s + dr * 100, row_normalize=False)
                            zk = fuse_bio_np(mode, zraw, pi, Mk, Vk)
                            pk = np.argmax(zk, axis=-1)
                            dk_f1.append(compute_asr_entity_value_f1(aw, pk, gb, bio_tags))
                            bag_counts[wtag][mode][dr_name].append(per_utt_bag_counts(aw, pk, gb, bio_tags))
                        per_seed_scores[wtag][mode][dr_name].append(float(np.mean(dk_f1)))

            loc_res["models_3seed_ddof1"][mode] = {
                "clean": {"mean": round(float(np.mean(clean_scores[mode])), 2), "sd": round(float(np.std(clean_scores[mode], ddof=1)), 2)},
                "small": {k: {"mean": round(float(np.mean(v)), 2), "sd": round(float(np.std(v, ddof=1)), 2)} for k, v in per_seed_scores["small"][mode].items()},
                "v3":    {k: {"mean": round(float(np.mean(v)), 2), "sd": round(float(np.std(v, ddof=1)), 2)} for k, v in per_seed_scores["v3"][mode].items()},
            }

        # Key paired tests for both whisper-small (native-ID) and whisper-large-v3 (native-ID)
        for wtag in ["small", "v3"]:
            loc_res["tests"][wtag] = {}
            contrasts = [
                ("Tok_vs_NoConst_asr", "Train_CHRG_TokOnly", "NoConst", "asr"),
                ("Bnd_vs_NoConst_asr", "Train_BoundedAdd", "NoConst", "asr"),
                ("Tok_vs_Bnd_asr", "Train_CHRG_TokOnly", "Train_BoundedAdd", "asr"),
                ("Tok_vs_Ent_drop50", "Train_CHRG_TokOnly", "Train_EntGate", "drop50"),
                ("Tok_vs_Ent_wrong40", "Train_CHRG_TokOnly", "Train_EntGate", "wrong40"),
                ("Tok_vs_Ent_perm", "Train_CHRG_TokOnly", "Train_EntGate", "perm"),
            ]
            raw_fix_p, raw_t_p = [], []
            for cname, ma, mb, rk in contrasts:
                ba = bag_counts[wtag][ma][rk]
                bb = bag_counts[wtag][mb][rk]
                fb = fast_bag_f1_boot([x[0] for x in ba], [x[1] for x in ba], [x[2] for x in ba],
                                      [x[0] for x in bb], [x[1] for x in bb], [x[2] for x in bb], rng)
                deltas = [a - b for a, b in zip(per_seed_scores[wtag][ma][rk], per_seed_scores[wtag][mb][rk])]
                pt = paired_t_summary(deltas)
                loc_res["tests"][wtag][cname] = {"fixed_boot": fb, "paired_t_df2": pt}
                raw_fix_p.append(fb["p_raw"])
                raw_t_p.append(pt["p_t"])
            for (cname, *_), h_fix, h_t in zip(contrasts, holm_adjust(raw_fix_p), holm_adjust(raw_t_p)):
                loc_res["tests"][wtag][cname]["fixed_boot"]["p_holm"] = h_fix
                loc_res["tests"][wtag][cname]["paired_t_df2"]["p_t_holm"] = h_t

        out[locale] = loc_res
        print(f"  [{locale}] Native-ID {loc_res['n_matched']}/{loc_res['n_unique']} unique (verified={loc_res['n_verified']}) | WER small={loc_res['wer_small']}% vs large-v3={loc_res['wer_large_v3']}%", flush=True)
        for wtag in ["small", "v3"]:
            nc = loc_res["models_3seed_ddof1"]["NoConst"][wtag]["asr"]["mean"]
            bn = loc_res["models_3seed_ddof1"]["Train_BoundedAdd"][wtag]["asr"]["mean"]
            en = loc_res["models_3seed_ddof1"]["Train_EntGate"][wtag]["asr"]["mean"]
            tk = loc_res["models_3seed_ddof1"]["Train_CHRG_TokOnly"][wtag]["asr"]["mean"]
            en_pm = loc_res["models_3seed_ddof1"]["Train_EntGate"][wtag]["perm"]["mean"]
            tk_pm = loc_res["models_3seed_ddof1"]["Train_CHRG_TokOnly"][wtag]["perm"]["mean"]
            print(f"    {wtag:5s}: NoC={nc:.2f} | Bnd={bn:.2f} | Ent={en:.2f} (Perm {en_pm:.2f}) | Tok={tk:.2f} (Perm {tk_pm:.2f})", flush=True)
    return out


def audit_57a_bio_crf(device: torch.device) -> dict:
    print(f"\n=== Task 5.7A: BIO-CRF Control on MASSIVE en-US (device={device}) ===", flush=True)
    modes = ["NoConst_CRF", "Train_BoundedAdd_CRF", "Train_EntGate_CRF", "Train_CHRG_TokOnly_CRF"]
    rng = np.random.default_rng(2026059)
    per_seed = {m: {rk: [] for rk in ["clean", "raw_z0", "noisy30", "int_acc", "illegal_bio", "err50_ep", "drop50", "wrong40", "perm"]} for m in modes}
    span_counts = {m: {rk: [] for rk in ["clean", "noisy30", "err50_ep", "drop50", "wrong40", "perm"]} for m in modes}

    for mode in modes:
        for s in [42, 43, 44]:
            d = np.load(P57_DIR / f"massive_en_bio_crf_{mode.lower()}_s{s}.npz", allow_pickle=True)
            M = d["M_clean"].astype(np.float64); V = (M > 0).astype(np.float64)
            bio_tags = list(d["bio_tags"])
            y_aux = d["y_test_aux"]; y_bio = d["y_test_bio"]; t_lens = d["test_lens"]
            tr = d["crf_transitions"]; st = d["crf_start"]; en = d["crf_end"]

            pf0 = d["te_eps_00_pred_fus"]; pr0 = d["te_eps_00_pred_raw"]
            pf30 = d["te_eps_30_pred_fus"]
            za0 = d["te_eps_00_za"].astype(np.float64); zr0 = d["te_eps_00_zbio"].astype(np.float32)

            f1_cln, _ = compute_span_f1(pf0, y_bio, t_lens, bio_tags)
            f1_raw, _ = compute_span_f1(pr0, y_bio, t_lens, bio_tags)
            f1_n30, _ = compute_span_f1(pf30, y_bio, t_lens, bio_tags)
            iacc = 100.0 * float(np.mean(np.argmax(za0, 1) == y_aux))
            bad_bio = count_illegal_bio(pf0, t_lens, bio_tags)

            per_seed[mode]["clean"].append(f1_cln)
            per_seed[mode]["raw_z0"].append(f1_raw)
            per_seed[mode]["noisy30"].append(f1_n30)
            per_seed[mode]["int_acc"].append(iacc)
            per_seed[mode]["illegal_bio"].append(bad_bio)
            span_counts[mode]["clean"].append(per_utt_span_counts(pf0, y_bio, t_lens, bio_tags))
            span_counts[mode]["noisy30"].append(per_utt_span_counts(pf30, y_bio, t_lens, bio_tags))

            # Err50(EP) exact Viterbi
            pi_ep = inject_aux_errors_entropy_preserving(za0, y_aux, 0.50, seed=s)
            z_ep = fuse_bio_np(mode, zr0, pi_ep, M, V)
            p_ep = viterbi_decode_batch(z_ep, t_lens, tr, st, en, device)
            f1_ep, _ = compute_span_f1(p_ep, y_bio, t_lens, bio_tags)
            per_seed[mode]["err50_ep"].append(f1_ep)
            span_counts[mode]["err50_ep"].append(per_utt_span_counts(p_ep, y_bio, t_lens, bio_tags))

            # K=10 KB drift exact Viterbi
            pi0 = softmax(za0, axis=1)
            for dr_name, kmode, rate in [("drop50", "drop", 0.50), ("wrong40", "wrong_rows", 0.40), ("perm", "permute", 1.0)]:
                if mode == "NoConst_CRF":
                    per_seed[mode][dr_name].append(f1_cln)
                    for _ in range(K_KB):
                        span_counts[mode][dr_name].append(per_utt_span_counts(pf0, y_bio, t_lens, bio_tags))
                    continue
                dk = []
                for dr in range(K_KB):
                    Mk, Vk = corrupt_knowledge_matrix(M, kmode, rate, seed=s + dr * 100, row_normalize=False)
                    zk = fuse_bio_np(mode, zr0, pi0, Mk, Vk)
                    pk = viterbi_decode_batch(zk, t_lens, tr, st, en, device)
                    fk, _ = compute_span_f1(pk, y_bio, t_lens, bio_tags)
                    dk.append(fk)
                    span_counts[mode][dr_name].append(per_utt_span_counts(pk, y_bio, t_lens, bio_tags))
                per_seed[mode][dr_name].append(float(np.mean(dk)))

    models_out = {
        m: {k: {"mean": round(float(np.mean(v)), 2), "sd": round(float(np.std(v, ddof=1)), 2)} for k, v in per_seed[m].items()}
        for m in modes
    }
    contrasts = [
        ("TokCRF_vs_NoConstCRF_clean", "Train_CHRG_TokOnly_CRF", "NoConst_CRF", "clean"),
        ("TokCRF_vs_NoConstCRF_noisy30", "Train_CHRG_TokOnly_CRF", "NoConst_CRF", "noisy30"),
        ("BndCRF_vs_NoConstCRF_clean", "Train_BoundedAdd_CRF", "NoConst_CRF", "clean"),
        ("BndCRF_vs_NoConstCRF_noisy30", "Train_BoundedAdd_CRF", "NoConst_CRF", "noisy30"),
        ("TokCRF_vs_BndCRF_clean", "Train_CHRG_TokOnly_CRF", "Train_BoundedAdd_CRF", "clean"),
        ("TokCRF_vs_BndCRF_noisy30", "Train_CHRG_TokOnly_CRF", "Train_BoundedAdd_CRF", "noisy30"),
        ("TokCRF_vs_EntCRF_drop50", "Train_CHRG_TokOnly_CRF", "Train_EntGate_CRF", "drop50"),
        ("TokCRF_vs_EntCRF_wrong40", "Train_CHRG_TokOnly_CRF", "Train_EntGate_CRF", "wrong40"),
        ("TokCRF_vs_EntCRF_perm", "Train_CHRG_TokOnly_CRF", "Train_EntGate_CRF", "perm"),
    ]
    tests_out = {}
    raw_fix_p, raw_t_p = [], []
    for cname, ma, mb, rk in contrasts:
        ba = span_counts[ma][rk]; bb = span_counts[mb][rk]
        fb = fast_bag_f1_boot([x[0] for x in ba], [x[1] for x in ba], [x[2] for x in ba],
                              [x[0] for x in bb], [x[1] for x in bb], [x[2] for x in bb], rng)
        pt = paired_t_summary([a - b for a, b in zip(per_seed[ma][rk], per_seed[mb][rk])])
        tests_out[cname] = {"fixed_boot": fb, "paired_t_df2": pt}
        raw_fix_p.append(fb["p_raw"]); raw_t_p.append(pt["p_t"])
    for (cname, *_), h_fix, h_t in zip(contrasts, holm_adjust(raw_fix_p), holm_adjust(raw_t_p)):
        tests_out[cname]["fixed_boot"]["p_holm"] = h_fix
        tests_out[cname]["paired_t_df2"]["p_t_holm"] = h_t

    for m in modes:
        x = models_out[m]
        print(f"  [{m:24s}] Clean={x['clean']['mean']:.2f} (z0={x['raw_z0']['mean']:.2f}, badBIO={x['illegal_bio']['mean']:.1f}) | Noisy30={x['noisy30']['mean']:.2f} | Err50={x['err50_ep']['mean']:.2f} | Dr50={x['drop50']['mean']:.2f} | Wr40={x['wrong40']['mean']:.2f} | Perm={x['perm']['mean']:.2f}", flush=True)
    return {"models_3seed_ddof1": models_out, "tests_m9": tests_out}


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {
        "nan_audit": audit_nan(),
        "task57c_qwen7b_nf4": audit_57c_qwen7b_nf4(),
        "task57b_speech_nativeid_dualwer": audit_57b_speech_dualwer(),
        "task57a_bio_crf": audit_57a_bio_crf(device),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    dst = P57_DIR / "phase57_full_audit.json"
    dst.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== Phase 5.7 Full Audit COMPLETE -> {dst} ({res['elapsed_sec']}s) ===", flush=True)


if __name__ == "__main__":
    main()
