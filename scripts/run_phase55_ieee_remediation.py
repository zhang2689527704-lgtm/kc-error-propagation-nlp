"""
Phase 5.5 — Zero-GPU IEEE Access Peer-Review Remediation Suite (CPU).

Computes all missing cells, new baselines, asymmetric capability test, hierarchical
bootstraps + per-seed paired deltas, and BIO q_ent threshold / smooth-sigmoid ablations:
  1. [Major 1] Asymmetric capability control: Noisy RoBERTa-base (eps=30%) primary head
     paired with clean 3-seed DeBERTa-v3-large (eps=0%) external auxiliary prior
     on WOS-46985 & GoEmotions (Clean KB + K=10 Wrong40, 2,000-rep bootstraps).
  2. [Major 2] E2E per-seed paired deltas (s42/s43/s44) + 2-stage Hierarchical Bootstrap
     (resampling training seeds AND test examples) across all 4 E2E benchmarks.
  3. [Major 3] Missing table cells:
       - Table 2: MASSIVE en-US & ru-RU KB Wrong 40% (K=10) across all 10 columns
       - Table 5D: Speech-MASSIVE ru-RU ASR + Wrong40 (K=10) + 2,000-rep bootstrap
       - Table 7: Zero-shot Qwen2.5-3B CHRG-Hybrid (GoE & WOS, Clean/eps30/Wrong40 K=10)
     Plus AdaCAD-style (JSD) & CoCoA-style (Renyi + entropy-gap) conflict-decoding baselines
     on WOS-46985 & GoEmotions (K=10).
  4. [Major 4] BIO q_ent hard-threshold sweep (0.05..0.50) + continuous smooth Sigmoid
     transition (Ts in {0.02, 0.05, 0.10}) on MASSIVE en-US & ru-RU (K=10).

Saves `results/phase5/phase55_ieee_remediation.json`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import env_paths  # noqa: E402, F401

from bio_causal_engine import (
    _slot_vec_to_bio_vec,
    compute_bio_chrg_signals,
    compute_bio_token_slot_probs,
    compute_span_f1,
)
from causal_engine import entropy_norm, jsd_norm
from chrg_calibrated import extract_multiclass_chrg_features
from data_loaders import load_massive_bio
from noise_and_graph import corrupt_knowledge_matrix
from run_phase4_rebuttal_suite import (
    K_KB_DRAWS,
    SEEDS,
    fit_bio_gate_custom,
    fit_multiclass_gate_custom,
    fit_temperature,
    holm_bonferroni,
    inject_aux_errors_entropy_preserving,
    mean_sd,
)
from run_phase5_speech_massive_asr import bio_to_entity_values
from run_phase5_stats_and_fig6 import (
    fast_macro_f1,
    paired_acc_boot_multi,
    paired_macro_f1_boot_multi,
    paired_span_f1_boot_from_counts,
    per_utt_asr_counts,
    per_utt_bio_counts,
)

P3_DIR = ROOT / "results" / "phase3"
P35_DIR = ROOT / "results" / "phase35"
P4_DIR = ROOT / "results" / "phase4"
P5_DIR = ROOT / "results" / "phase5"


def _mc_hybrid(pm: np.ndarray, pa: np.ndarray, M: np.ndarray, V: np.ndarray) -> np.ndarray:
    gc = (pm * (pa @ V)).sum(1)
    q = pa @ M
    q = q / np.clip(q.sum(1, keepdims=True), 1e-12, None)
    return gc * (0.5 + 0.5 * (1.0 - jsd_norm(pm, q)))


def _renyi_div_half(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Order-0.5 Renyi divergence D_{0.5}(p || q) = -2 * log(sum sqrt(p * q)) >= 0."""
    bc = np.clip(np.sum(np.sqrt(np.clip(p, 1e-12, 1.0) * np.clip(q, 1e-12, 1.0)), axis=1), 1e-12, 1.0)
    return -2.0 * np.log(bc)


# ============================================================================
# 1. [Major 1] Asymmetric Capability: Noisy RoBERTa (eps=30%) + Clean DeBERTa-L
# ============================================================================
def run_asymmetric_capability_control() -> dict:
    print("\n=== [1. Major 1] Asymmetric Capability: Noisy RoBERTa (eps=30%) + Clean DeBERTa-L (eps=0%) ===", flush=True)
    out = {}
    for ds_key, pat_main, pat_aux in [
        ("wos_46985", "wos_roberta_s{s}.npz", "hetero_deberta_large_wos_s{s}_aux.npz"),
        ("goemotions", "goemotions_noconst_s{s}.npz", "hetero_deberta_large_goemotions_s{s}_aux.npz"),
    ]:
        out[ds_key] = {}
        methods = ["NoConst", "LogBarrier", "EntGate", "Temp_Ent", "CHRG_Compat", "CHRG_Hybrid", "CHRG_Transfer"]
        f1_cln = {m: [] for m in methods}
        acc_cln = {m: [] for m in methods}
        f1_w40 = {m: [] for m in methods}
        preds_cln = {m: [] for m in methods}
        preds_w40 = {m: [] for m in methods}
        ys_cln, ys_w40 = [], []
        n_cls = None

        for s in SEEDS:
            dm = np.load(P3_DIR / pat_main.format(s=s), allow_pickle=True)
            da = np.load(P5_DIR / pat_aux.format(s=s), allow_pickle=True)
            M = dm["M_clean"].astype(np.float64)
            V = (M > 0.0).astype(np.float64)
            n_cls = int(M.shape[1])
            ym = dm["y_test_main"]

            # Fit CHRG-Transfer strictly on RoBERTa val & Temp on DeBERTa val
            sc_tr, clf_tr = fit_multiclass_gate_custom(
                dm["val_za"], dm["val_zm"], dm["y_val_aux"], dm["y_val_main"], M,
                [0, 1, 2, 3, 4, 5, 6], ["clean", "err30", "drop40", "wrong40"], seed=1000 + s
            )
            T_aux = fit_temperature(da["val_za"], da["y_val_aux"])

            # Asymmetric test inputs: noisy primary (eps=30%) + clean external aux (eps=0%)
            zm = dm["te_eps_30_zm"].astype(np.float64)
            za = da["te_eps_00_za"].astype(np.float64)
            pm = softmax(zm, 1)
            pa = softmax(za, 1)
            pa_t = softmax(za / T_aux, 1)

            def eval_one(Mu, Vu):
                lp = np.log(np.clip(pa @ Mu, 1e-6, 1.0))
                lp_t = np.log(np.clip(pa_t @ Mu, 1e-6, 1.0))
                g_ent = np.clip(1.0 - entropy_norm(pa), 0.0, 1.0)
                g_tmp = np.clip(1.0 - entropy_norm(pa_t), 0.0, 1.0)
                g_cmp = (pm * (pa @ Vu)).sum(1)
                g_hyb = _mc_hybrid(pm, pa, Mu, Vu)
                feats = extract_multiclass_chrg_features(pm, pa, Mu, Vu)
                g_tr = (clf_tr.predict_proba(sc_tr.transform(feats))[:, 1]) ** 2
                return {
                    "NoConst": np.argmax(zm, 1),
                    "LogBarrier": np.argmax(zm + lp, 1),
                    "EntGate": np.argmax(zm + g_ent[:, None] * lp, 1),
                    "Temp_Ent": np.argmax(zm + g_tmp[:, None] * lp_t, 1),
                    "CHRG_Compat": np.argmax(zm + g_cmp[:, None] * lp, 1),
                    "CHRG_Hybrid": np.argmax(zm + g_hyb[:, None] * lp, 1),
                    "CHRG_Transfer": np.argmax(zm + g_tr[:, None] * lp, 1),
                }

            pc = eval_one(M, V)
            ys_cln.append(ym)
            for m in methods:
                preds_cln[m].append(pc[m])
                f1_cln[m].append(fast_macro_f1(ym, pc[m], n_cls))
                acc_cln[m].append(float(100.0 * np.mean(pc[m] == ym)))

            for draw in range(K_KB_DRAWS):
                Mk, Vk = corrupt_knowledge_matrix(M, "wrong_rows", 0.40, seed=s + draw * 100, row_normalize=True)
                pw = eval_one(Mk, Vk)
                ys_w40.append(ym)
                for m in methods:
                    preds_w40[m].append(pw[m])
                    f1_w40[m].append(fast_macro_f1(ym, pw[m], n_cls))

        # Exact 2,000-rep paired bootstraps
        b_cln_f1 = paired_macro_f1_boot_multi(ys_cln, preds_cln["CHRG_Hybrid"], preds_cln["NoConst"], n_cls, n_boot=2000, seed=42)
        b_cln_acc = paired_acc_boot_multi(ys_cln, preds_cln["CHRG_Hybrid"], preds_cln["NoConst"], n_boot=2000, seed=43)
        b_w40_f1 = paired_macro_f1_boot_multi(ys_w40, preds_w40["CHRG_Hybrid"], preds_w40["Temp_Ent"], n_cls, n_boot=2000, seed=44)
        b_w40_nc = paired_macro_f1_boot_multi(ys_w40, preds_w40["CHRG_Hybrid"], preds_w40["NoConst"], n_cls, n_boot=2000, seed=45)

        out[ds_key] = {
            "clean_kb_macro_f1": {m: mean_sd(f1_cln[m]) for m in methods},
            "clean_kb_micro_acc": {m: mean_sd(acc_cln[m]) for m in methods},
            "wrong40_k10_macro_f1": {m: mean_sd(f1_w40[m]) for m in methods},
            "boot_clean_Hyb_vs_NoConst_f1": b_cln_f1,
            "boot_clean_Hyb_vs_NoConst_acc": b_cln_acc,
            "boot_wrong40_Hyb_vs_TempEnt_f1": b_w40_f1,
            "boot_wrong40_Hyb_vs_NoConst_f1": b_w40_nc,
        }
        print(
            f"  [{ds_key}] Clean F1: NoC={out[ds_key]['clean_kb_macro_f1']['NoConst']['mean']:.2f} "
            f"Ent={out[ds_key]['clean_kb_macro_f1']['EntGate']['mean']:.2f} "
            f"Tmp={out[ds_key]['clean_kb_macro_f1']['Temp_Ent']['mean']:.2f} "
            f"Hyb={out[ds_key]['clean_kb_macro_f1']['CHRG_Hybrid']['mean']:.2f} "
            f"(Hyb-NoC F1={b_cln_f1['diff']:+.2f} p={b_cln_f1['p_raw']:.4f}; Acc={b_cln_acc['diff']:+.2f} p={b_cln_acc['p_raw']:.4f}) | "
            f"Wr40 F1: Tmp={out[ds_key]['wrong40_k10_macro_f1']['Temp_Ent']['mean']:.2f} "
            f"Hyb={out[ds_key]['wrong40_k10_macro_f1']['CHRG_Hybrid']['mean']:.2f} "
            f"(Hyb-Tmp={b_w40_f1['diff']:+.2f} p={b_w40_f1['p_raw']:.4f})",
            flush=True,
        )
    return out


# ============================================================================
# 2. [Major 2] E2E Per-Seed Deltas & 2-Stage Hierarchical Bootstrap
# ============================================================================
def hierarchical_boot_macro_f1(ys_by_seed, pa_by_seed, pb_by_seed, n_cls: int, n_boot: int = 2000, seed: int = 42) -> dict:
    """Two-stage hierarchical bootstrap: resample training seeds AND test examples."""
    rng = np.random.default_rng(seed)
    S = len(ys_by_seed)
    N = len(ys_by_seed[0])
    per_seed = [round(fast_macro_f1(ys_by_seed[s], pa_by_seed[s], n_cls) - fast_macro_f1(ys_by_seed[s], pb_by_seed[s], n_cls), 2) for s in range(S)]
    obs = float(np.mean(per_seed))
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_idx = rng.integers(0, S, size=S)
        i_idx = rng.integers(0, N, size=N)
        diffs[b] = np.mean([
            fast_macro_f1(ys_by_seed[s][i_idx], pa_by_seed[s][i_idx], n_cls)
            - fast_macro_f1(ys_by_seed[s][i_idx], pb_by_seed[s][i_idx], n_cls)
            for s in s_idx
        ])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "mean_diff": round(obs, 2),
        "per_seed_diffs": per_seed,
        "all_seeds_positive": bool(all(d > 0 for d in per_seed)),
        "hier_ci_lo": round(float(lo), 2),
        "hier_ci_hi": round(float(hi), 2),
        "hier_p_raw": round(p, 4),
    }


def hierarchical_boot_span_counts(tp_a, fp_a, fn_a, tp_b, fp_b, fn_b, n_boot: int = 2000, seed: int = 42) -> dict:
    """Two-stage hierarchical bootstrap on (S, N) utterance-level TP/FP/FN count arrays."""
    rng = np.random.default_rng(seed)
    S, N = tp_a.shape

    def f1_vec(tp, fp, fn):
        den = 2.0 * tp + fp + fn
        return np.where(den > 0, 100.0 * (2.0 * tp) / np.maximum(den, 1e-9), 0.0)

    fa_obs = f1_vec(tp_a.sum(1), fp_a.sum(1), fn_a.sum(1))
    fb_obs = f1_vec(tp_b.sum(1), fp_b.sum(1), fn_b.sum(1))
    per_seed = [round(float(fa_obs[s] - fb_obs[s]), 2) for s in range(S)]
    obs = float(np.mean(fa_obs - fb_obs))

    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_idx = rng.integers(0, S, size=S)
        i_idx = rng.integers(0, N, size=N)
        fa = f1_vec(tp_a[s_idx][:, i_idx].sum(1), fp_a[s_idx][:, i_idx].sum(1), fn_a[s_idx][:, i_idx].sum(1))
        fb = f1_vec(tp_b[s_idx][:, i_idx].sum(1), fp_b[s_idx][:, i_idx].sum(1), fn_b[s_idx][:, i_idx].sum(1))
        diffs[b] = float(np.mean(fa - fb))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "mean_diff": round(obs, 2),
        "per_seed_diffs": per_seed,
        "all_seeds_positive": bool(all(d > 0 for d in per_seed)),
        "hier_ci_lo": round(float(lo), 2),
        "hier_ci_hi": round(float(hi), 2),
        "hier_p_raw": round(p, 4),
    }


def run_e2e_hierarchical_and_per_seed() -> dict:
    print("\n=== [2. Major 2] E2E Per-Seed Paired Deltas & 2-Stage Hierarchical Bootstrap ===", flush=True)
    out = {}

    # --- A. WOS-46985 E2E Clean ---
    ys, p_nc, p_ch, p_ba = [], [], [], []
    for s in SEEDS:
        d_nc = np.load(P3_DIR / f"wos_roberta_s{s}.npz")
        d_ch = np.load(P5_DIR / f"wos_train_chrg_s{s}.npz")
        d_ba = np.load(P5_DIR / f"wos_train_boundedadd_s{s}.npz")
        ys.append(d_nc["y_test_main"])
        p_nc.append(d_nc["te_eps_00_zm"].argmax(1))
        p_ch.append(d_ch["te_eps_00_zf"].argmax(1))
        p_ba.append(d_ba["te_eps_00_zf"].argmax(1))
    out["wos_e2e"] = {
        "clean_CHRG_vs_NoConst": hierarchical_boot_macro_f1(ys, p_ch, p_nc, 134, 2000, 42),
        "clean_BndAdd_vs_NoConst": hierarchical_boot_macro_f1(ys, p_ba, p_nc, 134, 2000, 43),
    }
    for k, v in out["wos_e2e"].items():
        print(f"  [WOS E2E {k}] {v}", flush=True)

    # --- B. MASSIVE en-US BIO E2E (Clean & eps=30%) ---
    out["massive_en_e2e"] = {}
    for eps_key, tag in [("te_eps_00", "clean"), ("te_eps_30", "eps30")]:
        cnt = {m: ([], [], []) for m in ["NoConst", "Tr_BndAdd", "Tr_EntGate", "Tr_CHRG_Tok"]}
        for s in SEEDS:
            d_nc = np.load(P3_DIR / f"massive_en_us_bio_xlmr_s{s}.npz", allow_pickle=True)
            d_ba = np.load(P35_DIR / f"massive_en_bio_train_boundedadd_s{s}.npz", allow_pickle=True)
            d_en = np.load(P35_DIR / f"massive_en_bio_train_entgate_s{s}.npz", allow_pickle=True)
            d_tk = np.load(P4_DIR / f"massive_en_bio_train_chrg_tokonly_s{s}.npz", allow_pickle=True)
            yt = d_nc["y_test_bio"]
            lens = d_nc["test_lens"]
            tags = [str(x) for x in d_nc["bio_tags"].tolist()]
            preds = {
                "NoConst": d_nc[f"{eps_key}_zbio"].argmax(-1),
                "Tr_BndAdd": d_ba[f"{eps_key}_zbio_fus"].argmax(-1),
                "Tr_EntGate": d_en[f"{eps_key}_zbio_fus"].argmax(-1),
                "Tr_CHRG_Tok": d_tk[f"{eps_key}_zbio_fus"].argmax(-1),
            }
            for m, pr in preds.items():
                tp, fp, fn = per_utt_bio_counts(pr, yt, lens, tags)
                cnt[m][0].append(tp)
                cnt[m][1].append(fp)
                cnt[m][2].append(fn)
        arr = {m: tuple(np.stack(cnt[m][i], axis=0) for i in range(3)) for m in cnt}
        for name, ma, mb, sd in [
            (f"{tag}_Tok_vs_NoConst", "Tr_CHRG_Tok", "NoConst", 50),
            (f"{tag}_Tok_vs_BndAdd", "Tr_CHRG_Tok", "Tr_BndAdd", 51),
            (f"{tag}_Tok_vs_EntGate", "Tr_CHRG_Tok", "Tr_EntGate", 52),
        ]:
            out["massive_en_e2e"][name] = hierarchical_boot_span_counts(*arr[ma], *arr[mb], 2000, sd)
            print(f"  [MASSIVE en E2E {name}] {out['massive_en_e2e'][name]}", flush=True)

    # --- C. Speech-MASSIVE ru-RU ASR E2E (Clean & Real ASR & ASR+Wrong40 K=10) ---
    asr_meta = json.loads((P5_DIR / "speech_massive_ru_whisper_small.json").read_text(encoding="utf-8"))
    asr_words = asr_meta["asr_words"]
    (_, _, te_pack, _, _, _, bio_tags) = load_massive_bio("ru-RU")
    te_words, _, te_yb, _ = te_pack
    matched_idx = np.load(P5_DIR / "speech_massive_ru_noconst_s42.npz")["matched_massive_test_indices"]
    gold_bags = [bio_to_entity_values(te_words[i], te_yb[i], bio_tags) for i in matched_idx]

    cnt_cln = {m: ([], [], []) for m in ["NoConst", "Tr_BndAdd", "Tr_EntGate", "Tr_CHRG_Tok"]}
    cnt_asr = {m: ([], [], []) for m in ["NoConst", "Tr_BndAdd", "Tr_EntGate", "Tr_CHRG_Tok"]}
    # Also compute missing ASR+Wrong40 (K=10) here!
    asr_w40_f1 = {m: [] for m in ["NoConst", "Tr_BndAdd", "Tr_EntGate", "Tr_CHRG_Tok"]}
    cnt_w40_flat = {m: ([], [], []) for m in ["NoConst", "Tr_BndAdd", "Tr_EntGate", "Tr_CHRG_Tok"]}

    fmap = {
        "NoConst": "speech_massive_ru_noconst_s{s}.npz",
        "Tr_BndAdd": "speech_massive_ru_train_boundedadd_s{s}.npz",
        "Tr_EntGate": "speech_massive_ru_train_entgate_s{s}.npz",
        "Tr_CHRG_Tok": "speech_massive_ru_train_chrg_tokonly_s{s}.npz",
    }
    for s in SEEDS:
        for m, pat in fmap.items():
            d = np.load(P5_DIR / pat.format(s=s), allow_pickle=True)
            tags = [str(x) for x in d["bio_tags"].tolist()]
            M = d["M_clean"].astype(np.float64)
            # Clean text CoNLL F1
            tp, fp, fn = per_utt_bio_counts(d["te_eps_00_zbio_fus"].argmax(-1), d["y_test_bio"], d["test_lens"], tags)
            cnt_cln[m][0].append(tp)
            cnt_cln[m][1].append(fp)
            cnt_cln[m][2].append(fn)
            # Real ASR clean KB
            tp_a, fp_a, fn_a = per_utt_asr_counts(asr_words, d["asr_zbio_fus"].argmax(-1), gold_bags, tags)
            cnt_asr[m][0].append(tp_a)
            cnt_asr[m][1].append(fp_a)
            cnt_asr[m][2].append(fn_a)

            # Real ASR + KB Wrong 40% (K=10)
            za = d["asr_za"].astype(np.float64)
            zraw = d["asr_zbio_raw"].astype(np.float32)
            lens_a = d["asr_lens"]
            pa = softmax(za, 1)
            for draw in range(K_KB_DRAWS):
                if m == "NoConst":
                    pr = zraw.argmax(-1)
                else:
                    Mk, Vk = corrupt_knowledge_matrix(M, "wrong_rows", 0.40, seed=s + draw * 100, row_normalize=False)
                    rm = np.clip(Mk.max(axis=1, keepdims=True), 1e-6, None)
                    mrel = np.clip(Mk / rm, 0.0, 1.0)
                    if m == "Tr_BndAdd":
                        add_v = _slot_vec_to_bio_vec((1.5 * ((pa @ mrel) - 0.5)).astype(np.float32), 0.0)[:, None, :]
                        pr = (zraw + add_v).argmax(-1)
                    else:
                        lp = _slot_vec_to_bio_vec(np.log(np.clip(pa @ mrel, 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
                        if m == "Tr_EntGate":
                            g = np.clip(1.0 - entropy_norm(pa), 0.0, 1.0).astype(np.float32)[:, None, None]
                        else:  # Tr_CHRG_Tok
                            qs, qe, _ = compute_bio_token_slot_probs(zraw, lens_a)
                            sig = compute_bio_chrg_signals(pa, qs, qe, Mk, Vk)
                            g = sig["g_tok_cmp"].astype(np.float32)[:, :, None]
                        pr = (zraw + g * lp).argmax(-1)
                tp_w, fp_w, fn_w = per_utt_asr_counts(asr_words, pr, gold_bags, tags)
                den = 2 * tp_w.sum() + fp_w.sum() + fn_w.sum()
                asr_w40_f1[m].append(float(100.0 * 2 * tp_w.sum() / max(den, 1)))
                cnt_w40_flat[m][0].append(tp_w)
                cnt_w40_flat[m][1].append(fp_w)
                cnt_w40_flat[m][2].append(fn_w)

    arr_c = {m: tuple(np.stack(cnt_cln[m][i], axis=0) for i in range(3)) for m in cnt_cln}
    arr_a = {m: tuple(np.stack(cnt_asr[m][i], axis=0) for i in range(3)) for m in cnt_asr}
    arr_w = {m: tuple(np.stack(cnt_w40_flat[m][i], axis=0) for i in range(3)) for m in cnt_w40_flat}

    out["speech_massive_ru_e2e"] = {
        "clean_Tok_vs_NoConst": hierarchical_boot_span_counts(*arr_c["Tr_CHRG_Tok"], *arr_c["NoConst"], 2000, 60),
        "asr_Tok_vs_NoConst": hierarchical_boot_span_counts(*arr_a["Tr_CHRG_Tok"], *arr_a["NoConst"], 2000, 61),
        "asr_Tok_vs_BndAdd": hierarchical_boot_span_counts(*arr_a["Tr_CHRG_Tok"], *arr_a["Tr_BndAdd"], 2000, 62),
        "asr_Tok_vs_EntGate": hierarchical_boot_span_counts(*arr_a["Tr_CHRG_Tok"], *arr_a["Tr_EntGate"], 2000, 63),
        "asr_wrong40_k10_summary": {m: mean_sd(asr_w40_f1[m]) for m in asr_w40_f1},
        "asr_wrong40_Tok_vs_EntGate_boot": paired_span_f1_boot_from_counts(*arr_w["Tr_CHRG_Tok"], *arr_w["Tr_EntGate"], 2000, 64),
        "asr_wrong40_Tok_vs_NoConst_boot": paired_span_f1_boot_from_counts(*arr_w["Tr_CHRG_Tok"], *arr_w["NoConst"], 2000, 65),
    }
    for k, v in out["speech_massive_ru_e2e"].items():
        print(f"  [Speech-MASSIVE ru {k}] {v}", flush=True)
    return out


# ============================================================================
# 3. [Major 3] Missing Table Cells (MASSIVE Wr40, Qwen3B Hyb) + AdaCAD/CoCoA
# ============================================================================
def run_missing_cells_and_conflict_baselines() -> dict:
    print("\n=== [3. Major 3] Missing Cells (MASSIVE Wr40, Qwen3B Hyb) + AdaCAD & CoCoA Baselines ===", flush=True)
    out = {"massive_table2_wrong40": {}, "qwen3b_chrg_hybrid": {}, "adacad_cocoa_baselines": {}}

    # --- 3A. Table 2 MASSIVE en/ru KB Wrong 40% (K=10) across ALL 10 columns ---
    for ds_key, pat in [("massive_en", "massive_en_us_bio_xlmr_s{s}.npz"), ("massive_ru", "massive_ru_ru_bio_xlmr_s{s}.npz")]:
        cols = ["NoConst", "BndAdd", "EntGate", "Temp_Ent", "ConstGate", "MainAn", "CHRG_TokCompat", "CHRG_Hybrid", "CHRG_LOSO", "CHRG_Calib"]
        acc = {c: [] for c in cols}
        for s in SEEDS:
            d = np.load(P3_DIR / pat.format(s=s), allow_pickle=True)
            M = d["M_clean"].astype(np.float64)
            tags = [str(x) for x in d["bio_tags"].tolist()]
            T_aux = fit_temperature(d["val_za"], d["y_val_aux"])
            sc_f, clf_f = fit_bio_gate_custom(d["val_za"], d["val_zbio"], d["y_val_aux"], d["y_val_bio"], d["val_lens"], M, [0, 1, 2, 3, 4, 5], ["clean", "err30", "drop40", "wrong40"], seed=1000 + s)
            sc_l, clf_l = fit_bio_gate_custom(d["val_za"], d["val_zbio"], d["y_val_aux"], d["y_val_bio"], d["val_lens"], M, [0, 1, 2, 3, 4, 5], ["clean", "err30", "drop40"], seed=1000 + s)

            # Entity-candidate ConstGate from clean val
            p_va = softmax(d["val_za"].astype(np.float64), 1)
            zv = d["val_zbio"].astype(np.float32)
            qsv, qev, valv = compute_bio_token_slot_probs(zv, d["val_lens"])
            sig_v = compute_bio_chrg_signals(p_va, qsv, qev, M, (M > 0).astype(np.float64))
            gt_v, gu_v, uc_v = sig_v["g_tok_cmp"], sig_v["g_compat"][:, 0], sig_v["g_cosine"][:, 0]
            ent_v = valv & (qev >= 0.2)
            # Build val features
            p_max_v = np.maximum(1.0 - qev, qsv.max(-1))
            ae_v = np.broadcast_to(np.clip(1.0 - entropy_norm(p_va), 0.0, 1.0)[:, None], gt_v.shape)
            Xv = np.stack([gt_v, np.broadcast_to(gu_v[:, None], gt_v.shape), np.broadcast_to(uc_v[:, None], gt_v.shape), ae_v, qev, p_max_v], -1)
            g_cal_v = (clf_f.predict_proba(sc_f.transform(Xv[ent_v]))[:, 1]) ** 2
            c_ent = float(np.mean(g_cal_v))

            za = d["te_eps_00_za"].astype(np.float64)
            z0 = d["te_eps_00_zbio"].astype(np.float32)
            yt = d["y_test_bio"]
            lens = d["test_lens"]
            pa = softmax(za, 1)
            pa_t = softmax(za / T_aux, 1)
            qs, qe, _ = compute_bio_token_slot_probs(z0, lens)
            p_max = np.maximum(1.0 - qe, qs.max(-1))
            ae = np.broadcast_to(np.clip(1.0 - entropy_norm(pa), 0.0, 1.0)[:, None], qe.shape)
            g_ent = np.clip(1.0 - entropy_norm(pa), 0.0, 1.0).astype(np.float32)[:, None, None]
            g_tmp = np.clip(1.0 - entropy_norm(pa_t), 0.0, 1.0).astype(np.float32)[:, None, None]
            g_ma = (1.0 - p_max).astype(np.float32)[:, :, None]

            seed_f1 = {c: [] for c in cols}
            for draw in range(K_KB_DRAWS):
                Mk, Vk = corrupt_knowledge_matrix(M, "wrong_rows", 0.40, seed=s + draw * 100, row_normalize=False)
                rm = np.clip(Mk.max(axis=1, keepdims=True), 1e-6, None)
                mrel = np.clip(Mk / rm, 0.0, 1.0)
                lp = _slot_vec_to_bio_vec(np.log(np.clip(pa @ mrel, 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
                lp_t = _slot_vec_to_bio_vec(np.log(np.clip(pa_t @ mrel, 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
                add_v = _slot_vec_to_bio_vec((1.5 * ((pa @ mrel) - 0.5)).astype(np.float32), 0.0)[:, None, :]
                sig = compute_bio_chrg_signals(pa, qs, qe, Mk, Vk)
                g_tok, g_utt, u_cos = sig["g_tok_cmp"], sig["g_compat"][:, 0], sig["g_cosine"][:, 0]
                g_hyb = sig["g_hybrid"].astype(np.float32)[:, :, None]
                X = np.stack([g_tok, np.broadcast_to(g_utt[:, None], g_tok.shape), np.broadcast_to(u_cos[:, None], g_tok.shape), ae, qe, p_max], -1)
                shp = g_tok.shape
                g_cal = ((clf_f.predict_proba(sc_f.transform(X.reshape(-1, 6)))[:, 1]) ** 2).reshape(shp).astype(np.float32)[:, :, None]
                g_loso = ((clf_l.predict_proba(sc_l.transform(X.reshape(-1, 6)))[:, 1]) ** 2).reshape(shp).astype(np.float32)[:, :, None]

                preds = {
                    "NoConst": z0.argmax(-1),
                    "BndAdd": (z0 + add_v).argmax(-1),
                    "EntGate": (z0 + g_ent * lp).argmax(-1),
                    "Temp_Ent": (z0 + g_tmp * lp_t).argmax(-1),
                    "ConstGate": (z0 + np.float32(c_ent) * lp).argmax(-1),
                    "MainAn": (z0 + g_ma * lp).argmax(-1),
                    "CHRG_TokCompat": (z0 + g_tok.astype(np.float32)[:, :, None] * lp).argmax(-1),
                    "CHRG_Hybrid": (z0 + g_hyb * lp).argmax(-1),
                    "CHRG_LOSO": (z0 + g_loso * lp).argmax(-1),
                    "CHRG_Calib": (z0 + g_cal * lp).argmax(-1),
                }
                for c, pr in preds.items():
                    seed_f1[c].append(compute_span_f1(pr, yt, lens, tags)[0])
            for c in cols:
                acc[c].append(float(np.mean(seed_f1[c])))
        out["massive_table2_wrong40"][ds_key] = {c: mean_sd(acc[c]) for c in cols}
        print(f"  [Table2 Wrong40 {ds_key}] " + " | ".join(f"{c}={out['massive_table2_wrong40'][ds_key][c]['mean']:.2f}" for c in cols), flush=True)

    # --- 3B. Table 7 Qwen2.5-3B CHRG-Hybrid (Clean, eps30, Wrong40 K=10) ---
    for ds_key, pat_m, fn_q in [
        ("goemotions", "goemotions_noconst_s{s}.npz", "llm_qwen25_3b_goemotions_aux.npz"),
        ("wos_46985", "wos_roberta_s{s}.npz", "llm_qwen25_3b_wos_aux.npz"),
    ]:
        dq = np.load(P35_DIR / fn_q, allow_pickle=True)
        T_q = fit_temperature(dq["val_za"], dq["y_val_aux"])
        pa0 = softmax(dq["te_eps_00_za"].astype(np.float64), 1)
        pa0_t = softmax(dq["te_eps_00_za"].astype(np.float64) / T_q, 1)
        pa3 = softmax(dq["te_eps_30_za"].astype(np.float64), 1)
        pa3_t = softmax(dq["te_eps_30_za"].astype(np.float64) / T_q, 1)

        res = {"clean": [], "eps30": [], "wrong40": []}
        ys_c, ph_c, pt_c = [], [], []
        ys_w, ph_w, pt_w = [], [], []
        n_cls = None
        for s in SEEDS:
            dm = np.load(P3_DIR / pat_m.format(s=s), allow_pickle=True)
            M = dm["M_clean"].astype(np.float64)
            V = (M > 0.0).astype(np.float64)
            n_cls = int(M.shape[1])
            ym = dm["y_test_main"]

            for tag, zm_k, pa_u, pa_tu in [
                ("clean", dm["te_eps_00_zm"].astype(np.float64), pa0, pa0_t),
                ("eps30", dm["te_eps_30_zm"].astype(np.float64), pa3, pa3_t),
            ]:
                pm = softmax(zm_k, 1)
                lp = np.log(np.clip(pa_u @ M, 1e-6, 1.0))
                lp_t = np.log(np.clip(pa_tu @ M, 1e-6, 1.0))
                gh = _mc_hybrid(pm, pa_u, M, V)
                gt = np.clip(1.0 - entropy_norm(pa_tu), 0.0, 1.0)
                ph = np.argmax(zm_k + gh[:, None] * lp, 1)
                pt = np.argmax(zm_k + gt[:, None] * lp_t, 1)
                res[tag].append(fast_macro_f1(ym, ph, n_cls))
                if tag == "clean":
                    ys_c.append(ym); ph_c.append(ph); pt_c.append(pt)

            zm0 = dm["te_eps_00_zm"].astype(np.float64)
            pm0 = softmax(zm0, 1)
            sf1 = []
            for draw in range(K_KB_DRAWS):
                Mk, Vk = corrupt_knowledge_matrix(M, "wrong_rows", 0.40, seed=s + draw * 100, row_normalize=True)
                lp = np.log(np.clip(pa0 @ Mk, 1e-6, 1.0))
                lp_t = np.log(np.clip(pa0_t @ Mk, 1e-6, 1.0))
                gh = _mc_hybrid(pm0, pa0, Mk, Vk)
                gt = np.clip(1.0 - entropy_norm(pa0_t), 0.0, 1.0)
                ph = np.argmax(zm0 + gh[:, None] * lp, 1)
                pt = np.argmax(zm0 + gt[:, None] * lp_t, 1)
                sf1.append(fast_macro_f1(ym, ph, n_cls))
                ys_w.append(ym); ph_w.append(ph); pt_w.append(pt)
            res["wrong40"].append(float(np.mean(sf1)))

        out["qwen3b_chrg_hybrid"][ds_key] = {
            "clean": mean_sd(res["clean"]),
            "eps30": mean_sd(res["eps30"]),
            "wrong40": mean_sd(res["wrong40"]),
            "boot_clean_Hyb_vs_TempE": paired_macro_f1_boot_multi(ys_c, ph_c, pt_c, n_cls, 2000, 70),
            "boot_wrong40_Hyb_vs_TempE": paired_macro_f1_boot_multi(ys_w, ph_w, pt_w, n_cls, 2000, 71),
        }
        print(f"  [Qwen3B Hyb {ds_key}] {out['qwen3b_chrg_hybrid'][ds_key]}", flush=True)

    # --- 3C. AdaCAD-Style (JSD) & CoCoA-Style (Renyi + Entropy Gap) Conflict Baselines ---
    for ds_key, pat in [("wos_46985", "wos_roberta_s{s}.npz"), ("goemotions", "goemotions_noconst_s{s}.npz")]:
        regs = ["clean", "err50", "drop50", "wrong40", "perm"]
        mnames = ["AdaCAD_RawJSD", "AdaCAD_RevJSD", "CoCoA_RenyiEnt", "CHRG_Compat", "CHRG_Hybrid"]
        acc = {r: {m: [] for m in mnames} for r in regs}
        for s in SEEDS:
            d = np.load(P3_DIR / pat.format(s=s), allow_pickle=True)
            M = d["M_clean"].astype(np.float64)
            V = (M > 0.0).astype(np.float64)
            n_cls = int(M.shape[1])
            zm = d["te_eps_00_zm"].astype(np.float64)
            za = d["te_eps_00_za"].astype(np.float64)
            ya = d["y_test_aux"]
            ym = d["y_test_main"]
            pm = softmax(zm, 1)
            pa_c = softmax(za, 1)
            pa_e = inject_aux_errors_entropy_preserving(za, ya, 0.50, seed=s)

            def eval_conflict(pi_u, Mu, Vu):
                lp = np.log(np.clip(pi_u @ Mu, 1e-6, 1.0))
                q = pi_u @ Mu
                q = q / np.clip(q.sum(1, keepdims=True), 1e-12, None)
                jsd = jsd_norm(pm, q)
                g_raw_jsd = jsd  # Original RAG AdaCAD direction: higher conflict -> stronger context weight
                g_rev_jsd = 1.0 - jsd  # Conflict-attenuating JSD gate
                # CoCoA-style: Renyi divergence attenuation * sigmoid(2 * (H_main - H_aux))
                dh = entropy_norm(pm) - entropy_norm(pi_u)
                rdiv = _renyi_div_half(pm, q)
                g_cocoa = expit(2.0 * dh) * np.exp(-rdiv)
                g_cmp = (pm * (pi_u @ Vu)).sum(1)
                g_hyb = g_cmp * (0.5 + 0.5 * g_rev_jsd)
                return {
                    "AdaCAD_RawJSD": fast_macro_f1(ym, np.argmax(zm + g_raw_jsd[:, None] * lp, 1), n_cls),
                    "AdaCAD_RevJSD": fast_macro_f1(ym, np.argmax(zm + g_rev_jsd[:, None] * lp, 1), n_cls),
                    "CoCoA_RenyiEnt": fast_macro_f1(ym, np.argmax(zm + g_cocoa[:, None] * lp, 1), n_cls),
                    "CHRG_Compat": fast_macro_f1(ym, np.argmax(zm + g_cmp[:, None] * lp, 1), n_cls),
                    "CHRG_Hybrid": fast_macro_f1(ym, np.argmax(zm + g_hyb[:, None] * lp, 1), n_cls),
                }

            for rname, pi_u in [("clean", pa_c), ("err50", pa_e)]:
                rv = eval_conflict(pi_u, M, V)
                for m in mnames:
                    acc[rname][m].append(rv[m])
            for rname, kmode, rate in [("drop50", "drop", 0.50), ("wrong40", "wrong_rows", 0.40), ("perm", "permute", 1.0)]:
                tmp = {m: [] for m in mnames}
                for draw in range(K_KB_DRAWS):
                    Mk, Vk = corrupt_knowledge_matrix(M, kmode, rate, seed=s + draw * 100, row_normalize=True)
                    rv = eval_conflict(pa_c, Mk, Vk)
                    for m in mnames:
                        tmp[m].append(rv[m])
                for m in mnames:
                    acc[rname][m].append(float(np.mean(tmp[m])))

        out["adacad_cocoa_baselines"][ds_key] = {r: {m: mean_sd(acc[r][m]) for m in mnames} for r in regs}
        print(f"  [Conflict Baselines {ds_key}]")
        for r in regs:
            row_s = " | ".join(f"{m}={out['adacad_cocoa_baselines'][ds_key][r][m]['mean']:.2f}" for m in mnames)
            print(f"    {r:8s}: {row_s}", flush=True)
    return out


# ============================================================================
# 4. [Major 4] BIO q_ent Threshold Sweep & Continuous Smooth Sigmoid Ablation
# ============================================================================
def run_bio_qent_threshold_and_smooth_ablation() -> dict:
    print("\n=== [4. Major 4] BIO q_ent Threshold Sweep & Smooth Sigmoid Transition Ablation (K=10) ===", flush=True)
    out = {}
    hard_taus = [0.05, 0.10, 0.20, 0.30, 0.50]
    smooth_ts = [0.02, 0.05, 0.10]
    variants = [f"hard_{t:.2f}" for t in hard_taus] + [f"smooth_T{ts:.2f}" for ts in smooth_ts]
    regs = ["clean", "err50", "drop50", "wrong40", "perm"]

    for ds_key, pat in [("massive_en", "massive_en_us_bio_xlmr_s{s}.npz"), ("massive_ru", "massive_ru_ru_bio_xlmr_s{s}.npz")]:
        acc = {v: {r: [] for r in regs} for v in variants}
        for s in SEEDS:
            d = np.load(P3_DIR / pat.format(s=s), allow_pickle=True)
            M = d["M_clean"].astype(np.float64)
            V = (M > 0.0).astype(np.float64)
            tags = [str(x) for x in d["bio_tags"].tolist()]
            za = d["te_eps_00_za"].astype(np.float64)
            z0 = d["te_eps_00_zbio"].astype(np.float32)
            ya = d["y_test_aux"]
            yt = d["y_test_bio"]
            lens = d["test_lens"]
            pa_c = softmax(za, 1)
            pa_e = inject_aux_errors_entropy_preserving(za, ya, 0.50, seed=s)
            qs, qe, _ = compute_bio_token_slot_probs(z0, lens)

            def eval_variants(pi_u, Mu, Vu):
                rm = np.clip(Mu.max(axis=1, keepdims=True), 1e-6, None)
                mrel = np.clip(Mu / rm, 0.0, 1.0)
                lp = _slot_vec_to_bio_vec(np.log(np.clip(pi_u @ mrel, 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
                sV = (pi_u @ Vu)[:, None, :]  # (N, 1, S)
                ratio = np.clip(np.sum(qs * sV, axis=-1) / (qe + 1e-6), 0.0, 1.0)
                res = {}
                for tau in hard_taus:
                    g = np.where(qe < tau, 1.0, ratio).astype(np.float32)[:, :, None]
                    res[f"hard_{tau:.2f}"] = compute_span_f1((z0 + g * lp).argmax(-1), yt, lens, tags)[0]
                for ts in smooth_ts:
                    w = expit((qe - 0.20) / ts)
                    g = ((1.0 - w) * 1.0 + w * ratio).astype(np.float32)[:, :, None]
                    res[f"smooth_T{ts:.2f}"] = compute_span_f1((z0 + g * lp).argmax(-1), yt, lens, tags)[0]
                return res

            for rname, pi_u in [("clean", pa_c), ("err50", pa_e)]:
                rv = eval_variants(pi_u, M, V)
                for v in variants:
                    acc[v][rname].append(rv[v])
            for rname, kmode, rate in [("drop50", "drop", 0.50), ("wrong40", "wrong_rows", 0.40), ("perm", "permute", 1.0)]:
                tmp = {v: [] for v in variants}
                for draw in range(K_KB_DRAWS):
                    Mk, Vk = corrupt_knowledge_matrix(M, kmode, rate, seed=s + draw * 100, row_normalize=False)
                    rv = eval_variants(pa_c, Mk, Vk)
                    for v in variants:
                        tmp[v].append(rv[v])
                for v in variants:
                    acc[v][rname].append(float(np.mean(tmp[v])))

        out[ds_key] = {v: {r: mean_sd(acc[v][r]) for r in regs} for v in variants}
        print(f"  [BIO q_ent Ablation {ds_key}]")
        for v in variants:
            row_s = " | ".join(f"{r}={out[ds_key][v][r]['mean']:.2f}" for r in regs)
            print(f"    {v:12s}: {row_s}", flush=True)
    return out


def main() -> None:
    t0 = time.time()
    report = {
        "asymmetric_capability": run_asymmetric_capability_control(),
        "e2e_hierarchical_and_per_seed": run_e2e_hierarchical_and_per_seed(),
        "missing_cells_and_conflict_baselines": run_missing_cells_and_conflict_baselines(),
        "bio_qent_ablation": run_bio_qent_threshold_and_smooth_ablation(),
    }
    out_path = P5_DIR / "phase55_ieee_remediation.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nALL IEEE REMEDIATION CPU COMPUTATIONS DONE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
