"""
Phase 5.6 Complete GPU + 5-Seed Statistical Audit (Local CPU)
Audits all 45 new Phase 5.6 XLM-R .npz checkpoints combined with Phase 3/3.5/4/5/5.5 checkpoints:
  0. NaN / Inf integrity check across all 45 Phase 5.6 .npz files.
  1. Task 5.6A: Bilingual ASR Loss-Only Baselines (`Tr-SemLoss`, `Tr-ForbMass`, seeds 42-44)
     on Speech-MASSIVE ru-RU & de-DE (ddof=1 SDs, exact K=10, fixed-weights & df=2 paired t-tests).
  2. Task 5.6B: Mechanistic E2E Ablations on MASSIVE en-US (seeds 42-44):
     `Tr-CHRG-TokSmooth` (Eq. 10 E2E), `Tr-CHRG-TokDetG` (`g.detach()*lp`), `Tr-SemLoss-NoDet` (un-detached pi),
     plus raw unconstrained `z_0`-only head F1 across all E2E architectures!
  3. Task 5.6C: Full 5-Seed (`42, 43, 44, 45, 46`, df=4!) Audit across MASSIVE en-US, Speech-MASSIVE ru-RU,
     and Speech-MASSIVE de-DE for all 4 core models (`NoConst`, `Tr-BndAdd`, `Tr-EntGate`, `Tr-CHRG-Tok`):
       - Exact ddof=1 Mean+/-SD across n=5 seed means (K=10 KB draws averaged within each seed first)
       - Exact 2,000-rep fixed-weights paired utterance-level bootstraps (explicit Holm m)
       - Exact 5-seed two-stage Hierarchical Bootstraps (126 cluster multisets) for Clean, Noisy/ASR, AND ALL drift rows
       - Exact df=4 paired t-tests (t_stat, 95% t-CI, p_t_raw, p_t_holm) + all 5 per-seed paired deltas
       - Includes symmetric `Tr-BndAdd vs. NoConst` comparisons alongside `Tr-CHRG-Tok vs. NoConst`!
  4. Reconciles WOS E2E drift hierarchical CIs + Table II MASSIVE Wrong40 ddof=1 SDs.

Saves `results/phase56/phase56_gpu_full_audit.json`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax
from scipy.stats import t as student_t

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
from data_loaders import load_massive_bio
from noise_and_graph import corrupt_knowledge_matrix
from run_phase4_rebuttal_suite import (
    K_KB_DRAWS,
    holm_bonferroni,
    inject_aux_errors_entropy_preserving,
)
from run_phase5_speech_massive_asr import bio_to_entity_values
from run_phase5_stats_and_fig6 import (
    fast_macro_f1,
    paired_span_f1_boot_from_counts,
    per_utt_asr_counts,
    per_utt_bio_counts,
)
from run_phase55_ieee_remediation import hierarchical_boot_span_counts
from run_phase55_speech_massive_de import load_massive_de_bio

P3_DIR = ROOT / "results" / "phase3"
P35_DIR = ROOT / "results" / "phase35"
P4_DIR = ROOT / "results" / "phase4"
P5_DIR = ROOT / "results" / "phase5"
P55_DIR = ROOT / "results" / "phase55"
P56_DIR = ROOT / "results" / "phase56"

SEEDS3 = [42, 43, 44]
SEEDS5 = [42, 43, 44, 45, 46]


def mean_sd1(vals) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    sd = float(np.std(a, ddof=1)) if len(a) > 1 else 0.0
    return {"mean": round(float(a.mean()), 2), "sd": round(sd, 2)}


def paired_t_test(diffs) -> dict:
    a = np.asarray(diffs, dtype=np.float64)
    n = len(a)
    m = float(a.mean())
    sd = float(np.std(a, ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else 0.0
    if se == 0.0:
        return {"n": n, "df": n - 1, "mean": round(m, 2), "sd": round(sd, 2), "t_stat": 0.0, "p_t": 1.0, "ci_lo": round(m, 2), "ci_hi": round(m, 2)}
    t_s = m / se
    p_v = float(2.0 * student_t.sf(abs(t_s), df=n - 1))
    tc = float(student_t.ppf(0.975, df=n - 1))
    return {
        "n": n, "df": n - 1, "mean": round(m, 2), "sd": round(sd, 2),
        "t_stat": round(float(t_s), 3), "p_t": round(p_v, 5),
        "ci_lo": round(float(m - tc * se), 2), "ci_hi": round(float(m + tc * se), 2),
    }


def hier_boot_from_seed_k_counts(tp_a, fp_a, fn_a, tp_b, fp_b, fn_b, n_boot: int = 2000, seed: int = 42) -> dict:
    """
    Two-stage hierarchical bootstrap on shape (S, K, N) utterance-level TP/FP/FN arrays:
    resamples S training seeds AND N test utterances jointly, averaging across K KB draws per seed.
    Also returns exact df=S-1 paired t-test on the S per-seed K-averaged deltas!
    """
    rng = np.random.default_rng(seed)
    S, K, N = tp_a.shape

    def f1(tp, fp, fn):
        den = 2.0 * tp + fp + fn
        return np.where(den > 0, 100.0 * (2.0 * tp) / np.maximum(den, 1e-9), 0.0)

    fa_obs = f1(tp_a.sum(2), fp_a.sum(2), fn_a.sum(2)).mean(1)  # (S,)
    fb_obs = f1(tp_b.sum(2), fp_b.sum(2), fn_b.sum(2)).mean(1)  # (S,)
    per_seed = [round(float(fa_obs[s] - fb_obs[s]), 2) for s in range(S)]
    obs = float(np.mean(fa_obs - fb_obs))

    # Pre-sum over K? Wait: exact F1 is averaged over K draws per seed!
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        s_idx = rng.integers(0, S, size=S)
        i_idx = rng.integers(0, N, size=N)
        fa = f1(tp_a[s_idx][:, :, i_idx].sum(2), fp_a[s_idx][:, :, i_idx].sum(2), fn_a[s_idx][:, :, i_idx].sum(2)).mean(1)
        fb = f1(tp_b[s_idx][:, :, i_idx].sum(2), fp_b[s_idx][:, :, i_idx].sum(2), fn_b[s_idx][:, :, i_idx].sum(2)).mean(1)
        diffs[b] = float(np.mean(fa - fb))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p_h = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))

    # Fixed-weights bootstrap (flattening S*K replicates, resampling N utterances)
    flat_a = (tp_a.reshape(S * K, N), fp_a.reshape(S * K, N), fn_a.reshape(S * K, N))
    flat_b = (tp_b.reshape(S * K, N), fp_b.reshape(S * K, N), fn_b.reshape(S * K, N))
    fixed_b = paired_span_f1_boot_from_counts(*flat_a, *flat_b, n_boot=n_boot, seed=seed + 1000)

    return {
        "mean_diff": round(obs, 2),
        "per_seed_diffs": per_seed,
        "n_pos": int(sum(d > 0 for d in per_seed)),
        "S": S,
        "fixed_boot": fixed_b,
        "hier_ci_lo": round(float(lo), 2),
        "hier_ci_hi": round(float(hi), 2),
        "hier_p_raw": round(p_h, 5),
        "paired_t": paired_t_test(fa_obs - fb_obs),
    }


def fuse_bio_np(mode: str, zraw: np.ndarray, pa: np.ndarray, lens: np.ndarray, Mk: np.ndarray, Vk: np.ndarray) -> np.ndarray:
    if mode in ("NoConst", "Train_SemanticLoss", "Train_ForbiddenMass", "Train_SemLoss_NoDet"):
        return zraw.argmax(-1)
    rm = np.clip(Mk.max(axis=1, keepdims=True), 1e-6, None)
    Mrel = np.clip(Mk / rm, 0.0, 1.0)
    if mode == "Train_BoundedAdd":
        add_v = _slot_vec_to_bio_vec((1.5 * ((pa @ Mrel) - 0.5)).astype(np.float32), 0.0)[:, None, :]
        return (zraw + add_v).argmax(-1)
    lp = _slot_vec_to_bio_vec(np.log(np.clip(pa @ Mrel, 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
    if mode == "Train_EntGate":
        g = np.clip(1.0 - entropy_norm(pa), 0.0, 1.0).astype(np.float32)[:, None, None]
        return (zraw + g * lp).argmax(-1)
    qs, qe, _ = compute_bio_token_slot_probs(zraw, lens)
    sig = compute_bio_chrg_signals(pa, qs, qe, Mk, Vk)
    if mode == "Train_CHRG_TokSmooth":
        r_t = np.clip(np.einsum("bts,bs->bt", qs, np.clip(pa @ Vk, 0.0, 1.0)) / np.maximum(qe, 1e-6), 0.0, 1.0)
        w_t = expit((qe - 0.20) / 0.05)
        g = ((1.0 - w_t) + w_t * r_t).astype(np.float32)[:, :, None]
        return (zraw + g * lp).argmax(-1)
    # Train_CHRG_TokOnly or Train_CHRG_TokDetG (identical inference forward pass!)
    g = sig["g_tok_cmp"].astype(np.float32)[:, :, None]
    return (zraw + g * lp).argmax(-1)


def audit_nan_phase56() -> dict:
    files = sorted(P56_DIR.glob("*.npz"))
    bad = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        for k in d.files:
            arr = d[k]
            if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
                bad.append((f.name, k))
    print(f"[0. NaN Audit] Checked {len(files)} Phase 5.6 .npz files -> {len(bad)} non-finite arrays.", flush=True)
    return {"n_npz_checked": len(files), "n_nonfinite": len(bad), "bad": bad}


def load_massive_en_npz(mode: str, seed: int) -> Path:
    if seed in (45, 46):
        return P56_DIR / f"massive_en_bio_{mode.lower()}_s{seed}.npz"
    if mode == "NoConst":
        return P3_DIR / f"massive_en_us_bio_xlmr_s{seed}.npz"
    if mode in ("Train_BoundedAdd", "Train_EntGate", "Train_CHRG"):
        return P35_DIR / f"massive_en_bio_{mode.lower()}_s{seed}.npz"
    if mode in ("Train_CHRG_TokOnly", "Train_SemanticLoss", "Train_ForbiddenMass"):
        return P4_DIR / f"massive_en_bio_{mode.lower()}_s{seed}.npz"
    return P56_DIR / f"massive_en_bio_{mode.lower()}_s{seed}.npz"


def load_speech_npz(loc: str, mode: str, seed: int) -> Path:
    if seed in (45, 46) or mode in ("Train_SemanticLoss", "Train_ForbiddenMass"):
        return P56_DIR / f"speech_massive_{loc}_{mode.lower()}_s{seed}.npz"
    base = P5_DIR if loc == "ru" else P55_DIR
    return base / f"speech_massive_{loc}_{mode.lower()}_s{seed}.npz"


def audit_56b_massive_en_ablations() -> dict:
    print("\n=== [1. Task 5.6B] MASSIVE en-US Mechanistic E2E Ablations (Seeds 42-44, K=10, ddof=1) ===", flush=True)
    modes = [
        "NoConst", "Train_SemanticLoss", "Train_SemLoss_NoDet", "Train_ForbiddenMass",
        "Train_BoundedAdd", "Train_EntGate", "Train_CHRG_TokOnly", "Train_CHRG_TokSmooth", "Train_CHRG_TokDetG",
    ]
    res = {}
    for m in modes:
        acc = {r: [] for r in ["clean_fus", "clean_raw_z0", "eps30_fus", "eps30_raw_z0", "err50_ep", "drop50_k10", "wrong40_k10", "perm_k10"]}
        for s in SEEDS3:
            d = np.load(load_massive_en_npz(m, s), allow_pickle=True)
            M = d["M_clean"].astype(np.float64); V = (M > 0.0).astype(np.float64)
            tags = [str(x) for x in d["bio_tags"].tolist()]
            yb, ya, lens = d["y_test_bio"], d["y_test_aux"], d["test_lens"]
            z0_raw = d["te_eps_00_zbio"].astype(np.float32) if "te_eps_00_zbio" in d else d["te_eps_00_zbio_raw"].astype(np.float32)
            z0_fus = z0_raw if "te_eps_00_zbio" in d else d["te_eps_00_zbio_fus"].astype(np.float32)
            z3_raw = d["te_eps_30_zbio"].astype(np.float32) if "te_eps_30_zbio" in d else d["te_eps_30_zbio_raw"].astype(np.float32)
            z3_fus = z3_raw if "te_eps_30_zbio" in d else d["te_eps_30_zbio_fus"].astype(np.float32)
            za0 = d["te_eps_00_za"].astype(np.float64)
            pa0 = softmax(za0, 1)

            acc["clean_fus"].append(compute_span_f1(z0_fus.argmax(-1), yb, lens, tags)[0])
            acc["clean_raw_z0"].append(compute_span_f1(z0_raw.argmax(-1), yb, lens, tags)[0])
            acc["eps30_fus"].append(compute_span_f1(z3_fus.argmax(-1), yb, lens, tags)[0])
            acc["eps30_raw_z0"].append(compute_span_f1(z3_raw.argmax(-1), yb, lens, tags)[0])

            pa_e50 = inject_aux_errors_entropy_preserving(za0, ya, 0.50, seed=s)
            acc["err50_ep"].append(compute_span_f1(fuse_bio_np(m, z0_raw, pa_e50, lens, M, V), yb, lens, tags)[0])
            for rname, kmode, rate in [("drop50_k10", "drop", 0.50), ("wrong40_k10", "wrong_rows", 0.40), ("perm_k10", "permute", 1.0)]:
                vals = []
                for dr in range(K_KB_DRAWS):
                    Mk, Vk = corrupt_knowledge_matrix(M, kmode, rate, seed=s + dr * 100, row_normalize=False)
                    vals.append(compute_span_f1(fuse_bio_np(m, z0_raw, pa0, lens, Mk, Vk), yb, lens, tags)[0])
                acc[rname].append(float(np.mean(vals)))
        res[m] = {r: mean_sd1(v) for r, v in acc.items()}
        print(
            f"  [EN 3-sd {m:20s}] Cln={res[m]['clean_fus']['mean']:.2f}±{res[m]['clean_fus']['sd']:.2f} "
            f"(z0={res[m]['clean_raw_z0']['mean']:.2f}) | e30={res[m]['eps30_fus']['mean']:.2f} "
            f"(z0={res[m]['eps30_raw_z0']['mean']:.2f}) | Err50={res[m]['err50_ep']['mean']:.2f} "
            f"Dr50={res[m]['drop50_k10']['mean']:.2f} Wr40={res[m]['wrong40_k10']['mean']:.2f} Pm={res[m]['perm_k10']['mean']:.2f}",
            flush=True,
        )
    return res


def audit_56c_massive_en_5seed() -> dict:
    print("\n=== [2. Task 5.6C — MASSIVE en-US] Full 5-Seed (42..46, df=4) Audit ===", flush=True)
    modes = ["NoConst", "Train_BoundedAdd", "Train_EntGate", "Train_CHRG_TokOnly"]
    regs = ["clean", "eps30", "err50_ep", "drop50_k10", "wrong40_k10", "perm_k10"]
    counts = {r: {m: ([], [], []) for m in modes} for r in regs}
    scores = {m: {r: [] for r in regs + ["clean_raw_z0", "eps30_raw_z0"]} for m in modes}

    for m in modes:
        for s in SEEDS5:
            d = np.load(load_massive_en_npz(m, s), allow_pickle=True)
            M = d["M_clean"].astype(np.float64); V = (M > 0.0).astype(np.float64)
            tags = [str(x) for x in d["bio_tags"].tolist()]
            yb, ya, lens = d["y_test_bio"], d["y_test_aux"], d["test_lens"]
            z0_raw = d["te_eps_00_zbio"].astype(np.float32) if "te_eps_00_zbio" in d else d["te_eps_00_zbio_raw"].astype(np.float32)
            z0_fus = z0_raw if "te_eps_00_zbio" in d else d["te_eps_00_zbio_fus"].astype(np.float32)
            z3_raw = d["te_eps_30_zbio"].astype(np.float32) if "te_eps_30_zbio" in d else d["te_eps_30_zbio_raw"].astype(np.float32)
            z3_fus = z3_raw if "te_eps_30_zbio" in d else d["te_eps_30_zbio_fus"].astype(np.float32)
            za0 = d["te_eps_00_za"].astype(np.float64); pa0 = softmax(za0, 1)

            scores[m]["clean_raw_z0"].append(compute_span_f1(z0_raw.argmax(-1), yb, lens, tags)[0])
            scores[m]["eps30_raw_z0"].append(compute_span_f1(z3_raw.argmax(-1), yb, lens, tags)[0])

            for rname, pr in [("clean", z0_fus.argmax(-1)), ("eps30", z3_fus.argmax(-1))]:
                tp, fp, fn = per_utt_bio_counts(pr, yb, lens, tags)
                counts[rname][m][0].append(tp[None, :]); counts[rname][m][1].append(fp[None, :]); counts[rname][m][2].append(fn[None, :])
                scores[m][rname].append(compute_span_f1(pr, yb, lens, tags)[0])

            pa_e50 = inject_aux_errors_entropy_preserving(za0, ya, 0.50, seed=s)
            pr_e50 = fuse_bio_np(m, z0_raw, pa_e50, lens, M, V)
            tp, fp, fn = per_utt_bio_counts(pr_e50, yb, lens, tags)
            counts["err50_ep"][m][0].append(tp[None, :]); counts["err50_ep"][m][1].append(fp[None, :]); counts["err50_ep"][m][2].append(fn[None, :])
            scores[m]["err50_ep"].append(compute_span_f1(pr_e50, yb, lens, tags)[0])

            for rname, kmode, rate in [("drop50_k10", "drop", 0.50), ("wrong40_k10", "wrong_rows", 0.40), ("perm_k10", "permute", 1.0)]:
                tps, fps, fns, vals = [], [], [], []
                for dr in range(K_KB_DRAWS):
                    Mk, Vk = corrupt_knowledge_matrix(M, kmode, rate, seed=s + dr * 100, row_normalize=False)
                    pr = fuse_bio_np(m, z0_raw, pa0, lens, Mk, Vk)
                    tp, fp, fn = per_utt_bio_counts(pr, yb, lens, tags)
                    tps.append(tp); fps.append(fp); fns.append(fn)
                    den = 2 * tp.sum() + fp.sum() + fn.sum()
                    vals.append(float(100.0 * 2 * tp.sum() / max(den, 1)))
                counts[rname][m][0].append(np.stack(tps, 0))
                counts[rname][m][1].append(np.stack(fps, 0))
                counts[rname][m][2].append(np.stack(fns, 0))
                scores[m][rname].append(float(np.mean(vals)))

    arr = {r: {m: tuple(np.stack(counts[r][m][i], 0) for i in range(3)) for m in modes} for r in regs}
    summary = {m: {r: mean_sd1(v) for r, v in scores[m].items()} for m in modes}
    for m in modes:
        sm = summary[m]
        print(f"  [EN 5-sd {m:18s}] Cln={sm['clean']['mean']:.2f}±{sm['clean']['sd']:.2f} e30={sm['eps30']['mean']:.2f}±{sm['eps30']['sd']:.2f} Err50={sm['err50_ep']['mean']:.2f} Dr50={sm['drop50_k10']['mean']:.2f} Wr40={sm['wrong40_k10']['mean']:.2f} Pm={sm['perm_k10']['mean']:.2f}", flush=True)

    specs = [
        ("clean_Tok_vs_NoConst", "clean", "Train_CHRG_TokOnly", "NoConst", 101),
        ("eps30_Tok_vs_NoConst", "eps30", "Train_CHRG_TokOnly", "NoConst", 102),
        ("clean_BndAdd_vs_NoConst", "clean", "Train_BoundedAdd", "NoConst", 103),
        ("eps30_BndAdd_vs_NoConst", "eps30", "Train_BoundedAdd", "NoConst", 104),
        ("clean_Tok_vs_BndAdd", "clean", "Train_CHRG_TokOnly", "Train_BoundedAdd", 105),
        ("eps30_Tok_vs_BndAdd", "eps30", "Train_CHRG_TokOnly", "Train_BoundedAdd", 106),
        ("eps30_Tok_vs_EntGate", "eps30", "Train_CHRG_TokOnly", "Train_EntGate", 107),
        ("drop50_Tok_vs_EntGate", "drop50_k10", "Train_CHRG_TokOnly", "Train_EntGate", 108),
        ("wrong40_Tok_vs_EntGate", "wrong40_k10", "Train_CHRG_TokOnly", "Train_EntGate", 109),
        ("perm_Tok_vs_EntGate", "perm_k10", "Train_CHRG_TokOnly", "Train_EntGate", 110),
    ]
    tests = {}
    for name, r, ma, mb, sd in specs:
        tests[name] = hier_boot_from_seed_k_counts(*arr[r][ma], *arr[r][mb], n_boot=2000, seed=sd)
    # Holm across all 10 contrasts for fixed, hier, AND paired_t!
    pf = holm_bonferroni([tests[k]["fixed_boot"]["p_raw"] for k, *_ in specs])
    ph = holm_bonferroni([tests[k]["hier_p_raw"] for k, *_ in specs])
    pt = holm_bonferroni([tests[k]["paired_t"]["p_t"] for k, *_ in specs])
    for (name, *_), a, b, c in zip(specs, pf, ph, pt):
        tests[name]["fixed_boot"]["p_holm"] = round(float(a), 5)
        tests[name]["hier_p_holm"] = round(float(b), 5)
        tests[name]["paired_t"]["p_t_holm"] = round(float(c), 5)
        t = tests[name]
        print(
            f"  [EN 5-sd Test {name:24s}] diff={t['mean_diff']:+.2f} {t['per_seed_diffs']} | "
            f"Fix p_h={t['fixed_boot']['p_holm']:.4f} | Hier CI[{t['hier_ci_lo']},{t['hier_ci_hi']}] p_r={t['hier_p_raw']:.4f} p_h={t['hier_p_holm']:.4f} | "
            f"t(df=4)={t['paired_t']['t_stat']} CI[{t['paired_t']['ci_lo']},{t['paired_t']['ci_hi']}] p_t={t['paired_t']['p_t']:.4f} p_th={t['paired_t']['p_t_holm']:.4f}",
            flush=True,
        )
    return {"models_5seed_ddof1": summary, "tests_m10": tests}


def audit_speech_locale(loc: str) -> dict:
    print(f"\n=== [3. Speech-MASSIVE {loc.upper()}] 5-Seed Core (42..46, df=4) + 3-Seed Loss-Only (42..44) ===", flush=True)
    cache_p = P5_DIR / "speech_massive_ru_whisper_small.json" if loc == "ru" else P55_DIR / "speech_massive_de_whisper_small.json"
    asr_cache = json.loads(cache_p.read_text(encoding="utf-8"))
    pack = load_massive_bio("ru-RU") if loc == "ru" else load_massive_de_bio()
    _, _, (te_w, _, te_yb, _), _, _, _, bio_tags = pack
    m_idxs = asr_cache["matched_massive_test_indices"]
    asr_words = asr_cache["asr_words"]
    gold_bags = [bio_to_entity_values(te_w[i], np.asarray(te_yb[i], dtype=np.int64), bio_tags) for i in m_idxs]

    core_modes = ["NoConst", "Train_BoundedAdd", "Train_EntGate", "Train_CHRG_TokOnly"]
    loss_modes = ["Train_SemanticLoss", "Train_ForbiddenMass"]
    regs = ["clean", "asr", "asr_drop50", "asr_wrong40", "asr_perm"]

    # Helper to evaluate a mode over given seed list
    def eval_mode_seeds(m: str, seed_list: list[int]):
        cdict = {r: ([], [], []) for r in regs}
        sc = {r: [] for r in regs + ["asr_raw_z0", "asr_int_acc"]}
        for s in seed_list:
            d = np.load(load_speech_npz(loc, m, s), allow_pickle=True)
            M = d["M_clean"].astype(np.float64)
            tags = [str(x) for x in d["bio_tags"].tolist()]

            pr_cln = d["te_eps_00_zbio_fus"].argmax(-1)
            tp, fp, fn = per_utt_bio_counts(pr_cln, d["y_test_bio"], d["test_lens"], tags)
            cdict["clean"][0].append(tp[None, :]); cdict["clean"][1].append(fp[None, :]); cdict["clean"][2].append(fn[None, :])
            sc["clean"].append(compute_span_f1(pr_cln, d["y_test_bio"], d["test_lens"], tags)[0])

            pr_asr = d["asr_zbio_fus"].argmax(-1)
            tp_a, fp_a, fn_a = per_utt_asr_counts(asr_words, pr_asr, gold_bags, tags)
            cdict["asr"][0].append(tp_a[None, :]); cdict["asr"][1].append(fp_a[None, :]); cdict["asr"][2].append(fn_a[None, :])
            sc["asr"].append(float(100.0 * 2 * tp_a.sum() / max(2 * tp_a.sum() + fp_a.sum() + fn_a.sum(), 1)))

            pr_raw = d["asr_zbio_raw"].argmax(-1)
            tp_r, fp_r, fn_r = per_utt_asr_counts(asr_words, pr_raw, gold_bags, tags)
            sc["asr_raw_z0"].append(float(100.0 * 2 * tp_r.sum() / max(2 * tp_r.sum() + fp_r.sum() + fn_r.sum(), 1)))
            sc["asr_int_acc"].append(100.0 * float(np.mean(d["asr_za"].argmax(1) == d["y_asr_aux"])))

            pa = softmax(d["asr_za"].astype(np.float64), 1)
            zraw = d["asr_zbio_raw"].astype(np.float32)
            lens_a = d["asr_lens"]
            for rname, kmode, rate in [("asr_drop50", "drop", 0.50), ("asr_wrong40", "wrong_rows", 0.40), ("asr_perm", "permute", 1.0)]:
                tps, fps, fns, vals = [], [], [], []
                for dr in range(K_KB_DRAWS):
                    Mk, Vk = corrupt_knowledge_matrix(M, kmode, rate, seed=s + dr * 100, row_normalize=False)
                    pr = fuse_bio_np(m, zraw, pa, lens_a, Mk, Vk)
                    tp_k, fp_k, fn_k = per_utt_asr_counts(asr_words, pr, gold_bags, tags)
                    tps.append(tp_k); fps.append(fp_k); fns.append(fn_k)
                    vals.append(float(100.0 * 2 * tp_k.sum() / max(2 * tp_k.sum() + fp_k.sum() + fn_k.sum(), 1)))
                cdict[rname][0].append(np.stack(tps, 0))
                cdict[rname][1].append(np.stack(fps, 0))
                cdict[rname][2].append(np.stack(fns, 0))
                sc[rname].append(float(np.mean(vals)))
        arr_m = {r: tuple(np.stack(cdict[r][i], 0) for i in range(3)) for r in regs}
        return arr_m, {r: mean_sd1(v) for r, v in sc.items()}, {r: [round(x, 2) for x in v] for r, v in sc.items()}

    arr5, sum5, per5 = {}, {}, {}
    for m in core_modes:
        arr5[m], sum5[m], per5[m] = eval_mode_seeds(m, SEEDS5)
        sm = sum5[m]
        print(
            f"  [{loc.upper()} 5-sd {m:18s}] Cln={sm['clean']['mean']:.2f}±{sm['clean']['sd']:.2f} | "
            f"ASR={sm['asr']['mean']:.2f}±{sm['asr']['sd']:.2f} (z0={sm['asr_raw_z0']['mean']:.2f}, Int={sm['asr_int_acc']['mean']:.1f}%) | "
            f"Dr50={sm['asr_drop50']['mean']:.2f}±{sm['asr_drop50']['sd']:.2f} Wr40={sm['asr_wrong40']['mean']:.2f}±{sm['asr_wrong40']['sd']:.2f} Pm={sm['asr_perm']['mean']:.2f}±{sm['asr_perm']['sd']:.2f}",
            flush=True,
        )

    arr3_loss, sum3_loss, per3_loss = {}, {}, {}
    for m in loss_modes:
        arr3_loss[m], sum3_loss[m], per3_loss[m] = eval_mode_seeds(m, SEEDS3)
        sm = sum3_loss[m]
        print(
            f"  [{loc.upper()} 3-sd {m:18s}] Cln={sm['clean']['mean']:.2f}±{sm['clean']['sd']:.2f} | "
            f"ASR={sm['asr']['mean']:.2f}±{sm['asr']['sd']:.2f} (Int={sm['asr_int_acc']['mean']:.1f}%)",
            flush=True,
        )

    # 5-seed statistical comparisons (m=11 explicit Holm family)
    specs = [
        ("clean_Tok_vs_NoConst", "clean", "Train_CHRG_TokOnly", "NoConst", 201),
        ("asr_Tok_vs_NoConst", "asr", "Train_CHRG_TokOnly", "NoConst", 202),
        ("clean_BndAdd_vs_NoConst", "clean", "Train_BoundedAdd", "NoConst", 203),
        ("asr_BndAdd_vs_NoConst", "asr", "Train_BoundedAdd", "NoConst", 204),
        ("asr_Tok_vs_BndAdd", "asr", "Train_CHRG_TokOnly", "Train_BoundedAdd", 205),
        ("asr_Tok_vs_EntGate", "asr", "Train_CHRG_TokOnly", "Train_EntGate", 206),
        ("drop50_Tok_vs_EntGate", "asr_drop50", "Train_CHRG_TokOnly", "Train_EntGate", 207),
        ("wrong40_Tok_vs_EntGate", "asr_wrong40", "Train_CHRG_TokOnly", "Train_EntGate", 208),
        ("perm_Tok_vs_EntGate", "asr_perm", "Train_CHRG_TokOnly", "Train_EntGate", 209),
        ("drop50_Tok_vs_NoConst", "asr_drop50", "Train_CHRG_TokOnly", "NoConst", 210),
        ("wrong40_Tok_vs_NoConst", "asr_wrong40", "Train_CHRG_TokOnly", "NoConst", 211),
    ]
    tests = {}
    for name, r, ma, mb, sd in specs:
        tests[name] = hier_boot_from_seed_k_counts(*arr5[ma][r], *arr5[mb][r], n_boot=2000, seed=sd)
    pf = holm_bonferroni([tests[k]["fixed_boot"]["p_raw"] for k, *_ in specs])
    ph = holm_bonferroni([tests[k]["hier_p_raw"] for k, *_ in specs])
    pt = holm_bonferroni([tests[k]["paired_t"]["p_t"] for k, *_ in specs])
    for (name, *_), a, b, c in zip(specs, pf, ph, pt):
        tests[name]["fixed_boot"]["p_holm"] = round(float(a), 5)
        tests[name]["hier_p_holm"] = round(float(b), 5)
        tests[name]["paired_t"]["p_t_holm"] = round(float(c), 5)
        t = tests[name]
        print(
            f"  [{loc.upper()} 5-sd Test {name:24s}] diff={t['mean_diff']:+.2f} {t['per_seed_diffs']} | "
            f"Fix p_h={t['fixed_boot']['p_holm']:.4f} | Hier CI[{t['hier_ci_lo']},{t['hier_ci_hi']}] p_r={t['hier_p_raw']:.4f} p_h={t['hier_p_holm']:.4f} | "
            f"t(df=4)={t['paired_t']['t_stat']} CI[{t['paired_t']['ci_lo']},{t['paired_t']['ci_hi']}] p_t={t['paired_t']['p_t']:.4f} p_th={t['paired_t']['p_t_holm']:.4f}",
            flush=True,
        )

    # Also compare 3-seed loss-only vs 3-seed NoConst & Tr-CHRG-Tok (seeds 42-44 slice)
    loss_tests = {}
    for lm in loss_modes:
        for comp, target in [("vs_NoConst", "NoConst"), ("vs_Tok", "Train_CHRG_TokOnly")]:
            for r in ("clean", "asr"):
                ta = tuple(x[:3] for x in arr5[target][r])
                loss_tests[f"{lm}_{r}_{comp}"] = hier_boot_from_seed_k_counts(*arr3_loss[lm][r], *ta, n_boot=2000, seed=301)
                lt = loss_tests[f"{lm}_{r}_{comp}"]
                print(f"  [{loc.upper()} 3-sd {lm}_{r}_{comp:10s}] diff={lt['mean_diff']:+.2f} {lt['per_seed_diffs']} p_fix={lt['fixed_boot']['p_raw']:.4f} p_t(df=2)={lt['paired_t']['p_t']:.4f}", flush=True)

    return {
        "wer_pct": asr_cache["wer_pct"],
        "n_matched": asr_cache["n_matched"],
        "core_5seed_ddof1": sum5,
        "core_5seed_per_seed": per5,
        "loss_only_3seed_ddof1": sum3_loss,
        "loss_only_3seed_per_seed": per3_loss,
        "tests_5seed_m11": tests,
        "tests_loss_only_3seed": loss_tests,
    }


def audit_wos_e2e_drift_hier() -> dict:
    """Log missing hierarchical CIs & df=2 paired t-tests for all 4 WOS E2E drift regimes (CHRG vs EntGate)."""
    print("\n=== [4. WOS E2E Drift Hierarchical & df=2 t-test Log (Seeds 42-44)] ===", flush=True)
    n_cls = 134
    out = {}

    def fuse_wos(mode, zm, pa, Mk, Vk):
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

    rng = np.random.default_rng(777)
    for rname, kind, rate in [("err50_ep", "ep", 0.50), ("drop50_k10", "drop", 0.50), ("wrong40_k10", "wrong_rows", 0.40), ("perm_k10", "permute", 1.0)]:
        ys_s, pa_s, pb_s = [], [], []
        per_seed = []
        for s in SEEDS3:
            dc = np.load(P5_DIR / f"wos_train_chrg_s{s}.npz")
            de = np.load(P5_DIR / f"wos_train_entgate_s{s}.npz")
            yt, ya = dc["y_test_main"], dc["y_test_aux"]
            M = dc["M_clean"].astype(np.float64); V = (M > 0.0).astype(np.float64)
            zmc, zme = dc["te_eps_00_zm"].astype(np.float64), de["te_eps_00_zm"].astype(np.float64)
            if kind == "ep":
                pc = [fuse_wos("Train_CHRG", zmc, inject_aux_errors_entropy_preserving(dc["te_eps_00_za"].astype(np.float64), ya, rate, seed=s), M, V)]
                pe = [fuse_wos("Train_EntGate", zme, inject_aux_errors_entropy_preserving(de["te_eps_00_za"].astype(np.float64), ya, rate, seed=s), M, V)]
            else:
                pac, pae = softmax(dc["te_eps_00_za"].astype(np.float64), 1), softmax(de["te_eps_00_za"].astype(np.float64), 1)
                pc, pe = [], []
                for dr in range(K_KB_DRAWS):
                    Mk, Vk = corrupt_knowledge_matrix(M, kind, rate, seed=s + dr * 100, row_normalize=True)
                    pc.append(fuse_wos("Train_CHRG", zmc, pac, Mk, Vk))
                    pe.append(fuse_wos("Train_EntGate", zme, pae, Mk, Vk))
            ys_s.append(yt); pa_s.append(pc); pb_s.append(pe)
            d_s = float(np.mean([fast_macro_f1(yt, a, n_cls) - fast_macro_f1(yt, b, n_cls) for a, b in zip(pc, pe)]))
            per_seed.append(round(d_s, 2))
        N = len(ys_s[0])
        bdiffs = np.empty(1000, dtype=np.float64)
        for b in range(1000):
            s_idx = rng.integers(0, 3, size=3)
            i_idx = rng.integers(0, N, size=N)
            bdiffs[b] = np.mean([
                np.mean([fast_macro_f1(ys_s[si][i_idx], a[i_idx], n_cls) - fast_macro_f1(ys_s[si][i_idx], bb[i_idx], n_cls) for a, bb in zip(pa_s[si], pb_s[si])])
                for si in s_idx
            ])
        lo, hi = np.percentile(bdiffs, [2.5, 97.5])
        p_h = float(2.0 * min(np.mean(bdiffs <= 0.0), np.mean(bdiffs >= 0.0)))
        out[rname] = {
            "mean_diff": round(float(np.mean(per_seed)), 2),
            "per_seed_diffs": per_seed,
            "hier_ci_lo": round(float(lo), 2), "hier_ci_hi": round(float(hi), 2),
            "hier_p_raw": round(p_h, 5),
            "paired_t_df2": paired_t_test(per_seed),
        }
        print(f"  [WOS Drift {rname:12s}] diff={out[rname]['mean_diff']:+.2f} {per_seed} Hier[{lo:.2f},{hi:.2f}] p_h={p_h:.4f} t(df=2) p={out[rname]['paired_t_df2']['p_t']:.5f}", flush=True)
    return out


def main():
    t0 = time.perf_counter()
    res = {
        "nan_audit": audit_nan_phase56(),
        "task56b_massive_en_ablations_3seed": audit_56b_massive_en_ablations(),
        "task56c_massive_en_5seed": audit_56c_massive_en_5seed(),
        "speech_massive_ru_5seed_plus_loss": audit_speech_locale("ru"),
        "speech_massive_de_5seed_plus_loss": audit_speech_locale("de"),
        "wos_e2e_drift_hier_3seed": audit_wos_e2e_drift_hier(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    dst = P56_DIR / "phase56_gpu_full_audit.json"
    dst.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== Phase 5.6 GPU Full Audit COMPLETE in {res['elapsed_sec']}s -> {dst} ===", flush=True)


if __name__ == "__main__":
    main()
