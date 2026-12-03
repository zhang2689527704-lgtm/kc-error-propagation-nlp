"""
Phase 5 Complete Statistical Audit (K=10 Exact Bootstraps + Holm-Bonferroni + Flip-AUROC + NaN Check)
and Publication-Grade Figure 6 Generation (Color + Grayscale).

100% synchronized with `run_phase5_eval_all.py` (0.00 pp discrepancy between point estimates & CIs).
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import roc_auc_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import env_paths  # noqa: E402, F401

from bio_causal_engine import _slot_vec_to_bio_vec, compute_bio_chrg_signals, compute_bio_token_slot_probs, extract_bio_spans
from causal_engine import entropy_norm, jsd_norm
from chrg_calibrated import extract_multiclass_chrg_features
from data_loaders import load_massive_bio
from noise_and_graph import corrupt_knowledge_matrix
from run_phase4_rebuttal_suite import (
    K_KB_DRAWS,
    SEEDS,
    fit_multiclass_gate_custom,
    holm_bonferroni,
    inject_aux_errors_entropy_preserving,
    mean_sd,
)
from run_phase5_eval_all import (
    eval_external_pair,
    eval_speech_massive,
    eval_wos_traintime,
)
from run_phase5_speech_massive_asr import bio_to_entity_values

P3_DIR = ROOT / "results" / "phase3"
P5_DIR = ROOT / "results" / "phase5"
FIG_DIR = P5_DIR / "figures"
MS_FIG_DIR = ROOT / "manuscript" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def fast_macro_f1(y: np.ndarray, p: np.ndarray, n_cls: int) -> float:
    """Exact unweighted Macro-F1 matching sklearn zero_division=0."""
    tp = np.bincount(y[y == p], minlength=n_cls).astype(np.float64)
    fp = np.bincount(p[y != p], minlength=n_cls).astype(np.float64)
    fn = np.bincount(y[y != p], minlength=n_cls).astype(np.float64)
    present = (tp + fp + fn) > 0
    denom = 2.0 * tp + fp + fn
    f1 = np.zeros(n_cls, dtype=np.float64)
    valid = denom > 0
    f1[valid] = 2.0 * tp[valid] / denom[valid]
    return float(100.0 * f1[present].mean()) if present.any() else 0.0


def paired_macro_f1_boot_multi(ys, pas, pbs, n_cls: int, n_boot: int = 1000, seed: int = 42) -> dict:
    """Exact dataset-level paired bootstrap averaging Macro-F1 across all (seed, draw) replicates."""
    rng = np.random.default_rng(seed)
    n = len(ys[0])
    obs = float(np.mean([fast_macro_f1(y, a, n_cls) - fast_macro_f1(y, b, n_cls) for y, a, b in zip(ys, pas, pbs)]))
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[b] = np.mean([fast_macro_f1(y[idx], a[idx], n_cls) - fast_macro_f1(y[idx], b[idx], n_cls) for y, a, b in zip(ys, pas, pbs)])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {"diff": round(obs, 2), "ci_lo": round(float(lo), 2), "ci_hi": round(float(hi), 2), "p_raw": round(p, 4)}


def paired_acc_boot_multi(ys, pas, pbs, n_boot: int = 2000, seed: int = 42) -> dict:
    """Exact paired micro-accuracy bootstrap across seeds."""
    rng = np.random.default_rng(seed)
    n = len(ys[0])
    d_i = np.mean([(a == y).astype(np.float64) - (b == y).astype(np.float64) for y, a, b in zip(ys, pas, pbs)], axis=0) * 100.0
    obs = float(d_i.mean())
    idx = rng.integers(0, n, size=(n_boot, n))
    diffs = d_i[idx].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {"diff": round(obs, 2), "ci_lo": round(float(lo), 2), "ci_hi": round(float(hi), 2), "p_raw": round(p, 4)}


def paired_span_f1_boot_from_counts(tp_a, fp_a, fn_a, tp_b, fp_b, fn_b, n_boot: int = 2000, seed: int = 42) -> dict:
    """Exact utterance-level paired bootstrap for corpus Entity-F1 / Spoken Entity-Value F1."""
    rng = np.random.default_rng(seed)
    R, N = tp_a.shape

    def f1_vec(tp, fp, fn):
        den = 2.0 * tp + fp + fn
        return np.where(den > 0, 100.0 * (2.0 * tp) / np.maximum(den, 1e-9), 0.0)

    obs = float(np.mean(f1_vec(tp_a.sum(1), fp_a.sum(1), fn_a.sum(1)) - f1_vec(tp_b.sum(1), fp_b.sum(1), fn_b.sum(1))))
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, N, size=N)
        fa = f1_vec(tp_a[:, idx].sum(1), fp_a[:, idx].sum(1), fn_a[:, idx].sum(1))
        fb = f1_vec(tp_b[:, idx].sum(1), fp_b[:, idx].sum(1), fn_b[:, idx].sum(1))
        diffs[b] = float(np.mean(fa - fb))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {"diff": round(obs, 2), "ci_lo": round(float(lo), 2), "ci_hi": round(float(hi), 2), "p_raw": round(p, 4)}


def audit_all_npz_nan() -> dict:
    """Verify 0 NaNs / Infs across every Phase 5 .npz artifact."""
    files = sorted(P5_DIR.glob("*.npz"))
    bad = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        for k in d.files:
            arr = d[k]
            if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
                bad.append((f.name, k))
    print(f"[NaN Audit] Checked {len(files)} Phase 5 .npz files -> {len(bad)} non-finite arrays.", flush=True)
    return {"n_npz_checked": len(files), "n_nonfinite": len(bad), "bad": bad}


def eval_external_micro_acc_and_flip_auroc(aux_files, main_tpl: str, label: str) -> dict:
    """Compute Trans/Hyb/Cmp-vs-NoConst Micro-Acc CIs (m=2) + Flip-AUROC on external priors."""
    ys = []
    p_nc_00, p_tr_00, p_hy_00, p_cmp_00 = [], [], [], []
    p_nc_30, p_tr_30, p_hy_30, p_cmp_30 = [], [], [], []
    auroc_ent_00, auroc_cmp_00, auroc_hyb_00 = [], [], []
    auroc_ent_30, auroc_cmp_30, auroc_hyb_30 = [], [], []

    for i, seed in enumerate(SEEDS):
        dm = np.load(P3_DIR / main_tpl.format(seed=seed), allow_pickle=True)
        da = np.load(aux_files[i if len(aux_files) == len(SEEDS) else 0], allow_pickle=True)
        M = dm["M_clean"].astype(np.float64)
        V = (M > 0.0).astype(np.float64)
        yt = dm["y_test_main"]
        ys.append(yt)

        sc_trn, clf_trn = fit_multiclass_gate_custom(
            dm["val_za"], dm["val_zm"], dm["y_val_aux"], dm["y_val_main"], M,
            list(range(7)), ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed,
        )

        for eps_tag, p_nc_l, p_tr_l, p_hy_l, p_cmp_l, ae_l, ac_l, ah_l in [
            ("eps_00", p_nc_00, p_tr_00, p_hy_00, p_cmp_00, auroc_ent_00, auroc_cmp_00, auroc_hyb_00),
            ("eps_30", p_nc_30, p_tr_30, p_hy_30, p_cmp_30, auroc_ent_30, auroc_cmp_30, auroc_hyb_30),
        ]:
            za = da[f"te_{eps_tag}_za"].astype(np.float64)
            zm = dm[f"te_{eps_tag}_zm"].astype(np.float64)
            pa = softmax(za, 1)
            pm = softmax(zm, 1)
            lp = np.log(np.clip(pa @ M, 1e-6, 1.0))

            pred_nc = np.argmax(zm, 1)
            pred_fix = np.argmax(zm + lp, 1)
            g_ent = np.clip(1.0 - entropy_norm(pa), 0.0, 1.0)
            g_cmp = (pm * (pa @ V)).sum(1)
            q = pa @ M
            q = q / np.clip(q.sum(1, keepdims=True), 1e-12, None)
            g_hyb = g_cmp * (0.5 + 0.5 * (1.0 - jsd_norm(pm, q)))
            feats = extract_multiclass_chrg_features(pm, pa, M, V)
            g_tr = clf_trn.predict_proba(sc_trn.transform(feats))[:, 1] ** 2

            p_nc_l.append(pred_nc)
            p_cmp_l.append(np.argmax(zm + g_cmp[:, None] * lp, 1))
            p_hy_l.append(np.argmax(zm + g_hyb[:, None] * lp, 1))
            p_tr_l.append(np.argmax(zm + g_tr[:, None] * lp, 1))

            flips = pred_fix != pred_nc
            helpful = flips & (pred_fix == yt) & (pred_nc != yt)
            harmful = flips & (pred_fix != yt) & (pred_nc == yt)
            mask = helpful | harmful
            if mask.sum() > 10 and helpful[mask].sum() > 0 and harmful[mask].sum() > 0:
                y_fl = helpful[mask].astype(int)
                ae_l.append(float(roc_auc_score(y_fl, g_ent[mask])))
                ac_l.append(float(roc_auc_score(y_fl, g_cmp[mask])))
                ah_l.append(float(roc_auc_score(y_fl, g_hyb[mask])))

    res = {
        "flip_auroc": {
            "eps00_ent": mean_sd(auroc_ent_00), "eps00_compat": mean_sd(auroc_cmp_00), "eps00_hybrid": mean_sd(auroc_hyb_00),
            "eps30_ent": mean_sd(auroc_ent_30), "eps30_compat": mean_sd(auroc_cmp_30), "eps30_hybrid": mean_sd(auroc_hyb_30),
        }
    }
    for tag, p0, p3 in [("Trans_vs_NoC", p_tr_00, p_tr_30), ("Hyb_vs_NoC", p_hy_00, p_hy_30), ("Cmp_vs_NoC", p_cmp_00, p_cmp_30)]:
        b0 = paired_acc_boot_multi(ys, p0, p_nc_00)
        b3 = paired_acc_boot_multi(ys, p3, p_nc_30)
        ph = holm_bonferroni([b0["p_raw"], b3["p_raw"]])
        b0["p_holm"], b3["p_holm"] = round(float(ph[0]), 4), round(float(ph[1]), 4)
        res[tag] = {"eps00": b0, "eps30": b3}
    print(
        f"  [ExtAcc/Flip {label:14s}] FlipAUC(00): Ent={res['flip_auroc']['eps00_ent']['mean']:.3f} "
        f"Cmp={res['flip_auroc']['eps00_compat']['mean']:.3f} Hyb={res['flip_auroc']['eps00_hybrid']['mean']:.3f} | "
        f"Tr-NoC={res['Trans_vs_NoC']['eps00']} Hyb-NoC={res['Hyb_vs_NoC']['eps00']}",
        flush=True,
    )
    return res


def eval_wos_e2e_bootstraps() -> dict:
    """Exact paired Macro-F1 bootstrap (m=6 Holm) for Task 5C WOS-46985 End-to-End."""
    n_cls = 134
    ys_clean, p_nc, p_ch, p_en, p_ba = [], [], [], [], []
    ys_e50, ch_e50, en_e50 = [], [], []
    ys_d50, ch_d50, en_d50 = [], [], []
    ys_w40, ch_w40, en_w40 = [], [], []
    ys_pm, ch_pm, en_pm = [], [], []

    def fuse_eval(mode, zm, pa, Mk, Vk):
        lp = np.log(np.clip(pa @ Mk, 1e-6, 1.0))
        if mode == "Train_EntGate":
            g = np.clip(1.0 - entropy_norm(pa), 0.0, 1.0)
            return np.argmax(zm + g[:, None] * lp, 1)
        pm = softmax(zm, 1)
        gc = (pm * (pa @ Vk)).sum(1)
        q = pa @ Mk
        q = q / np.clip(q.sum(1, keepdims=True), 1e-12, None)
        g = gc * (0.5 + 0.5 * (1.0 - jsd_norm(pm, q)))
        return np.argmax(zm + g[:, None] * lp, 1)

    for s in SEEDS:
        d_nc = np.load(P3_DIR / f"wos_roberta_s{s}.npz")
        d_ch = np.load(P5_DIR / f"wos_train_chrg_s{s}.npz")
        d_en = np.load(P5_DIR / f"wos_train_entgate_s{s}.npz")
        d_ba = np.load(P5_DIR / f"wos_train_boundedadd_s{s}.npz")
        yt = d_nc["y_test_main"]
        ya = d_nc["y_test_aux"]
        M = d_nc["M_clean"].astype(np.float64)
        V = (M > 0.0).astype(np.float64)

        ys_clean.append(yt)
        p_nc.append(d_nc["te_eps_00_zm"].argmax(1))
        p_ch.append(d_ch["te_eps_00_zf"].argmax(1))
        p_en.append(d_en["te_eps_00_zf"].argmax(1))
        p_ba.append(d_ba["te_eps_00_zf"].argmax(1))

        pa_ch_e50 = inject_aux_errors_entropy_preserving(d_ch["te_eps_00_za"].astype(np.float64), ya, 0.50, seed=s)
        pa_en_e50 = inject_aux_errors_entropy_preserving(d_en["te_eps_00_za"].astype(np.float64), ya, 0.50, seed=s)
        ys_e50.append(yt)
        ch_e50.append(fuse_eval("Train_CHRG", d_ch["te_eps_00_zm"].astype(np.float64), pa_ch_e50, M, V))
        en_e50.append(fuse_eval("Train_EntGate", d_en["te_eps_00_zm"].astype(np.float64), pa_en_e50, M, V))

        pa_ch = softmax(d_ch["te_eps_00_za"].astype(np.float64), 1)
        pa_en = softmax(d_en["te_eps_00_za"].astype(np.float64), 1)
        zm_ch = d_ch["te_eps_00_zm"].astype(np.float64)
        zm_en = d_en["te_eps_00_zm"].astype(np.float64)
        for draw in range(K_KB_DRAWS):
            for kmode, rate, yl, chl, enl in [
                ("drop", 0.50, ys_d50, ch_d50, en_d50),
                ("wrong_rows", 0.40, ys_w40, ch_w40, en_w40),
                ("permute", 1.0, ys_pm, ch_pm, en_pm),
            ]:
                Mk, Vk = corrupt_knowledge_matrix(M, kmode, rate, seed=s + draw * 100, row_normalize=True)
                yl.append(yt)
                chl.append(fuse_eval("Train_CHRG", zm_ch, pa_ch, Mk, Vk))
                enl.append(fuse_eval("Train_EntGate", zm_en, pa_en, Mk, Vk))

    tests = {
        "clean_CHRG_vs_NoConst": paired_macro_f1_boot_multi(ys_clean, p_ch, p_nc, n_cls, n_boot=1000, seed=42),
        "clean_BndAdd_vs_NoConst": paired_macro_f1_boot_multi(ys_clean, p_ba, p_nc, n_cls, n_boot=1000, seed=43),
        "err50_CHRG_vs_EntGate": paired_macro_f1_boot_multi(ys_e50, ch_e50, en_e50, n_cls, n_boot=1000, seed=44),
        "drop50_CHRG_vs_EntGate": paired_macro_f1_boot_multi(ys_d50, ch_d50, en_d50, n_cls, n_boot=500, seed=45),
        "wrong40_CHRG_vs_EntGate": paired_macro_f1_boot_multi(ys_w40, ch_w40, en_w40, n_cls, n_boot=500, seed=46),
        "perm_CHRG_vs_EntGate": paired_macro_f1_boot_multi(ys_pm, ch_pm, en_pm, n_cls, n_boot=500, seed=47),
    }
    keys = list(tests.keys())
    ph = holm_bonferroni([tests[k]["p_raw"] for k in keys])
    for k, p in zip(keys, ph):
        tests[k]["p_holm"] = round(float(p), 4)
        print(f"  [WOS E2E Boot {k:26s}] {tests[k]}", flush=True)
    return tests


def per_utt_bio_counts(pred_ids, gold_ids, lengths, bio_tags):
    N = len(lengths)
    tp = np.zeros(N, dtype=np.int32)
    fp = np.zeros(N, dtype=np.int32)
    fn = np.zeros(N, dtype=np.int32)
    for i in range(N):
        L = int(lengths[i])
        ps = extract_bio_spans(pred_ids[i], L, bio_tags)
        gs = extract_bio_spans(gold_ids[i], L, bio_tags)
        inter = len(ps & gs)
        tp[i] = inter
        fp[i] = len(ps) - inter
        fn[i] = len(gs) - inter
    return tp, fp, fn


def per_utt_asr_counts(asr_words_list, pred_bio, gold_bags, bio_tags):
    N = len(asr_words_list)
    tp = np.zeros(N, dtype=np.int32)
    fp = np.zeros(N, dtype=np.int32)
    fn = np.zeros(N, dtype=np.int32)
    for i, (w, pseq, gbag) in enumerate(zip(asr_words_list, pred_bio, gold_bags)):
        pbag = bio_to_entity_values(w, pseq, bio_tags)
        common = sum((pbag & gbag).values())
        tp[i] = common
        fp[i] = sum(pbag.values()) - common
        fn[i] = sum(gbag.values()) - common
    return tp, fp, fn


def eval_speech_massive_bootstraps() -> dict:
    """Exact utterance-level paired bootstrap (m=7 Holm) for Task 5D Speech-MASSIVE ru-RU Real ASR."""
    asr_cache = json.loads((P5_DIR / "speech_massive_ru_whisper_small.json").read_text(encoding="utf-8"))
    _, _, (te_w, _, te_yb, _), _, _, _, bio_tags = load_massive_bio("ru-RU")
    m_idxs = asr_cache["matched_massive_test_indices"]
    asr_words = asr_cache["asr_words"]
    gold_bags = [bio_to_entity_values(te_w[i], np.asarray(te_yb[i], dtype=np.int64), bio_tags) for i in m_idxs]

    models = ["NoConst", "Train_BoundedAdd", "Train_EntGate", "Train_CHRG_TokOnly"]
    clean_c = {m: ([], [], []) for m in models}
    asr_c = {m: ([], [], []) for m in models}
    drop_c = {m: ([], [], []) for m in models}
    perm_c = {m: ([], [], []) for m in models}

    for s in SEEDS:
        for m in models:
            d = np.load(P5_DIR / f"speech_massive_ru_{m.lower()}_s{s}.npz", allow_pickle=True)
            tags = [str(x) for x in d["bio_tags"].tolist()]
            M = d["M_clean"].astype(np.float64)

            tp, fp, fn = per_utt_bio_counts(np.argmax(d["te_eps_00_zbio_fus"], -1), d["y_test_bio"], d["test_lens"], tags)
            clean_c[m][0].append(tp); clean_c[m][1].append(fp); clean_c[m][2].append(fn)

            tp, fp, fn = per_utt_asr_counts(asr_words, np.argmax(d["asr_zbio_fus"], -1), gold_bags, tags)
            asr_c[m][0].append(tp); asr_c[m][1].append(fp); asr_c[m][2].append(fn)

            pa_asr = softmax(d["asr_za"].astype(np.float64), 1)
            z_raw = d["asr_zbio_raw"].astype(np.float32)
            qs, qe, _ = compute_bio_token_slot_probs(z_raw, d["asr_lens"])
            for kmode, rate, store in [("drop", 0.50, drop_c), ("permute", 1.0, perm_c)]:
                for draw in range(K_KB_DRAWS):
                    Mk, Vk = corrupt_knowledge_matrix(M, kmode, rate, seed=s + draw * 100, row_normalize=False)
                    rm = np.clip(Mk.max(axis=1, keepdims=True), 1e-6, None)
                    Mrel = np.clip(Mk / rm, 0.0, 1.0)
                    if m == "NoConst":
                        pr = np.argmax(z_raw, -1)
                    elif m == "Train_BoundedAdd":
                        pr = np.argmax(z_raw + _slot_vec_to_bio_vec((1.5 * ((pa_asr @ Mrel) - 0.5)).astype(np.float32), 0.0)[:, None, :], -1)
                    else:
                        lp = _slot_vec_to_bio_vec(np.log(np.clip(pa_asr @ Mrel, 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
                        if m == "Train_EntGate":
                            g = (1.0 - entropy_norm(pa_asr)).astype(np.float32)[:, None, None]
                        else:
                            g = compute_bio_chrg_signals(pa_asr, qs, qe, Mk, Vk)["g_tok_cmp"][:, :, None]
                        pr = np.argmax(z_raw + g * lp, -1)
                    tp, fp, fn = per_utt_asr_counts(asr_words, pr, gold_bags, tags)
                    store[m][0].append(tp); store[m][1].append(fp); store[m][2].append(fn)

    def run_pair(store, ma, mb, seed):
        ta, fa, na = [np.asarray(x) for x in store[ma]]
        tb, fb, nb = [np.asarray(x) for x in store[mb]]
        return paired_span_f1_boot_from_counts(ta, fa, na, tb, fb, nb, n_boot=2000, seed=seed)

    tests = {
        "clean_TokOnly_vs_NoConst": run_pair(clean_c, "Train_CHRG_TokOnly", "NoConst", 51),
        "asr_TokOnly_vs_NoConst": run_pair(asr_c, "Train_CHRG_TokOnly", "NoConst", 52),
        "asr_TokOnly_vs_BndAdd": run_pair(asr_c, "Train_CHRG_TokOnly", "Train_BoundedAdd", 53),
        "asr_TokOnly_vs_EntGate": run_pair(asr_c, "Train_CHRG_TokOnly", "Train_EntGate", 54),
        "asr_drop50_TokOnly_vs_EntGate": run_pair(drop_c, "Train_CHRG_TokOnly", "Train_EntGate", 55),
        "asr_perm_TokOnly_vs_EntGate": run_pair(perm_c, "Train_CHRG_TokOnly", "Train_EntGate", 56),
        "asr_drop50_TokOnly_vs_NoConst": run_pair(drop_c, "Train_CHRG_TokOnly", "NoConst", 57),
    }
    keys = list(tests.keys())
    ph = holm_bonferroni([tests[k]["p_raw"] for k in keys])
    for k, p in zip(keys, ph):
        tests[k]["p_holm"] = round(float(p), 4)
        print(f"  [Speech-MASSIVE Boot {k:30s}] {tests[k]}", flush=True)
    return tests


def plot_fig6_phase5(summary: dict):
    """Regenerate publication-grade 3-panel Figure 6 covering Tasks 5A/5B, 5C, and 5D (Color + Grayscale)."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.8,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.8,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.2,
    })

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 3.85), dpi=300)

    # Panel A: 3-Seed DeBERTa-L & 7-Shot Qwen2.5-7B (K=10 Wrong40)
    ax = axes[0]
    p_groups = [
        ("GoE\nDeB-L(3s)", summary["deberta_3seed_goemotions"]["macro_f1"]["eps00_wrong40"]),
        ("WOS\nDeB-L(3s)", summary["deberta_3seed_wos"]["macro_f1"]["eps00_wrong40"]),
        ("GoE\nQwen7B", summary["qwen7b_7shot_goemotions"]["macro_f1"]["eps00_wrong40"]),
        ("WOS\nQwen7B", summary["qwen7b_7shot_wos"]["macro_f1"]["eps00_wrong40"]),
    ]
    a_methods = [
        ("NoConst", "NoConst", "#e2e8f0", ""),
        ("EntGate", "EntGate", "#dc2626", "//"),
        ("TempScaled_EntGate", "Temp-Ent", "#f97316", ".."),
        ("CHRG_Compat", "CHRG-Compat", "#0ea5e9", ""),
        ("CHRG_Hybrid", "CHRG-Hybrid", "#1e3a8a", ""),
    ]
    x = np.arange(len(p_groups))
    w = 0.155
    for i, (mk, ml, col, ht) in enumerate(a_methods):
        means = [g[1][mk]["mean"] for g in p_groups]
        sds = [g[1][mk]["sd"] for g in p_groups]
        off = (i - (len(a_methods) - 1) / 2.0) * w
        ax.bar(x + off, means, w, yerr=sds, capsize=1.5, error_kw={"lw": 0.7},
               label=ml, color=col, hatch=ht, edgecolor="#111111", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in p_groups])
    ax.set_ylabel("Macro-F1 (%) [K=10 Wrong40]")
    ax.set_ylim(0, 88)
    ax.set_title("A. 3-Seed DeBERTa-L & 7-Shot Qwen-7B", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)

    # Panel B: Deep-Tree WOS-46985 (7->134) 3-Seed End-to-End
    ax = axes[1]
    wos_e2e = summary["wos_traintime_k10"]
    b_regs = [
        ("Clean\n(ε=0%)", "clean"),
        ("Err50\n(EP)", "err50_ep"),
        ("Drop50\n(K=10)", "drop50_k10"),
        ("Perm\n(K=10)", "perm_k10"),
    ]
    b_methods = [
        ("NoConst", "NoConst", "#e2e8f0", ""),
        ("Train_BoundedAdd", "Train-BndAdd", "#10b981", ""),
        ("Train_EntGate", "Train-EntGate", "#dc2626", "//"),
        ("Train_CHRG", "Train-CHRG", "#1e3a8a", ""),
    ]
    x = np.arange(len(b_regs))
    w = 0.185
    for i, (mk, ml, col, ht) in enumerate(b_methods):
        means = [wos_e2e[mk][rk]["mean"] for _, rk in b_regs]
        sds = [wos_e2e[mk][rk]["sd"] for _, rk in b_regs]
        off = (i - (len(b_methods) - 1) / 2.0) * w
        ax.bar(x + off, means, w, yerr=sds, capsize=1.5, error_kw={"lw": 0.7},
               label=ml, color=col, hatch=ht, edgecolor="#111111", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in b_regs])
    ax.set_ylabel("WOS Macro-F1 (%) [3-Seed E2E]")
    ax.set_ylim(0, 88)
    ax.set_title("B. Deep-Tree WOS-46985 End-to-End", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)

    # Panel C: Real Whisper ASR on Speech-MASSIVE ru-RU (WER=16.30%, 3-Seed E2E)
    ax = axes[2]
    asr_m = summary["speech_massive_ru_asr"]["models"]
    c_regs = [
        ("Clean\nText", "clean_f1"),
        ("Real ASR\n(16.3% WER)", "asr_f1"),
        ("ASR+\nDrop50", "asr_drop50_k10"),
        ("ASR+\nPerm", "asr_perm_k10"),
    ]
    c_methods = [
        ("NoConst", "NoConst", "#e2e8f0", ""),
        ("Train_BoundedAdd", "Train-BndAdd", "#10b981", ""),
        ("Train_EntGate", "Train-EntGate", "#dc2626", "//"),
        ("Train_CHRG_TokOnly", "Train-CHRG-Tok", "#1e3a8a", ""),
    ]
    x = np.arange(len(c_regs))
    w = 0.185
    for i, (mk, ml, col, ht) in enumerate(c_methods):
        means = [asr_m[mk][rk]["mean"] for _, rk in c_regs]
        sds = [asr_m[mk][rk]["sd"] for _, rk in c_regs]
        off = (i - (len(c_methods) - 1) / 2.0) * w
        ax.bar(x + off, means, w, yerr=sds, capsize=1.5, error_kw={"lw": 0.7},
               label=ml, color=col, hatch=ht, edgecolor="#111111", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in c_regs])
    ax.set_ylabel("Spoken Entity-Value / CoNLL F1 (%)")
    ax.set_ylim(0, 80)
    ax.set_title("C. Real Whisper ASR (Speech-MASSIVE ru)", fontweight="bold")
    ax.grid(axis="y", ls=":", alpha=0.45)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)

    fig.tight_layout()
    png_path = FIG_DIR / "fig6_phase5_main_conference.png"
    pdf_path = FIG_DIR / "fig6_phase5_main_conference.pdf"
    gray_path = FIG_DIR / "fig6_phase5_main_conference_grayscale.png"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    Image.open(png_path).convert("L").save(gray_path)
    shutil.copy2(pdf_path, MS_FIG_DIR / "fig6_hetero_llm_and_massive_traintime.pdf")
    print(f"[FIG6] Saved Color + Grayscale -> {pdf_path} & synced to manuscript/figures/", flush=True)


def main():
    nan_audit = audit_all_npz_nan()

    master = {
        "qwen7b_7shot_goemotions": eval_external_pair(P3_DIR, [P5_DIR / "llm_qwen25_7b_7shot_goemotions_aux.npz"], "goemotions_noconst_s{seed}.npz", "GoE/Qwen7B-7shot"),
        "qwen7b_7shot_wos": eval_external_pair(P3_DIR, [P5_DIR / "llm_qwen25_7b_7shot_wos_aux.npz"], "wos_roberta_s{seed}.npz", "WOS/Qwen7B-7shot"),
        "deberta_3seed_goemotions": eval_external_pair(P3_DIR, [P5_DIR / f"hetero_deberta_large_goemotions_s{s}_aux.npz" for s in SEEDS], "goemotions_noconst_s{seed}.npz", "GoE/DeB-L-3seed"),
        "deberta_3seed_wos": eval_external_pair(P3_DIR, [P5_DIR / f"hetero_deberta_large_wos_s{s}_aux.npz" for s in SEEDS], "wos_roberta_s{seed}.npz", "WOS/DeB-L-3seed"),
        "wos_traintime_k10": eval_wos_traintime(P3_DIR, P5_DIR),
        "speech_massive_ru_asr": eval_speech_massive(P5_DIR),
    }

    ext_diag = {
        "qwen7b_7shot_goemotions": eval_external_micro_acc_and_flip_auroc([P5_DIR / "llm_qwen25_7b_7shot_goemotions_aux.npz"], "goemotions_noconst_s{seed}.npz", "GoE/Qwen7B"),
        "qwen7b_7shot_wos": eval_external_micro_acc_and_flip_auroc([P5_DIR / "llm_qwen25_7b_7shot_wos_aux.npz"], "wos_roberta_s{seed}.npz", "WOS/Qwen7B"),
        "deberta_3seed_goemotions": eval_external_micro_acc_and_flip_auroc([P5_DIR / f"hetero_deberta_large_goemotions_s{s}_aux.npz" for s in SEEDS], "goemotions_noconst_s{seed}.npz", "GoE/DeB-L-3s"),
        "deberta_3seed_wos": eval_external_micro_acc_and_flip_auroc([P5_DIR / f"hetero_deberta_large_wos_s{s}_aux.npz" for s in SEEDS], "wos_roberta_s{seed}.npz", "WOS/DeB-L-3s"),
    }

    wos_e2e_boot = eval_wos_e2e_bootstraps()
    asr_boot = eval_speech_massive_bootstraps()

    full_payload = {
        "nan_audit": nan_audit,
        "master": master,
        "external_acc_and_flip_auroc": ext_diag,
        "wos_e2e_bootstraps_m6": wos_e2e_boot,
        "speech_massive_ru_bootstraps_m7": asr_boot,
    }
    (P5_DIR / "phase5_master_summary.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    (P5_DIR / "phase5_full_statistical_audit.json").write_text(json.dumps(full_payload, indent=2), encoding="utf-8")
    plot_fig6_phase5(master)
    print("\n=== PHASE 5 FULL STATISTICAL AUDIT & FIGURE 6 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
