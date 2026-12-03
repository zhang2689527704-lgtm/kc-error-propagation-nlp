"""
Phase 5.5 Complete Statistical & Integrity Audit (Local CPU)
Audits all 18 Phase 5.5 Colab L4 artifacts in `results/phase55/`:
  0. NaN / Inf integrity audit across all 17 .npz files.
  1. Task 5.5A — Exact Noise-Seed Alignment for WOS-46985 End-to-End (`NoConst` s42-44 on seed=2026 & seed=2055):
     Compares exact matched `seed=2055` `NoConst` against all 5 Phase 5C constrained WOS models on Clean & eps=30%
     with 2,000-rep fixed-weights paired Macro-F1 bootstrap (Holm m=5) AND 2-stage Hierarchical Bootstrap + per-seed deltas.
  2. Task 5.5B — 14B 7-Shot LLM Scaling (`Qwen/Qwen2.5-14B-Instruct`, 4-bit NF4, 7-shot balanced on GoE & WOS):
     Computes AuxAcc, ShErr, HC80, T_aux, Flip-AUROC (EntGate vs CHRG-Compat/Hybrid), Clean/eps30/Wrong40(K=10)
     Macro-F1 & Micro-Acc, plus 2,000-rep paired bootstraps & Holm-Bonferroni correction.
  3. Task 5.5C — Second Authentic ASR Locale (`Speech-MASSIVE de-DE` German `Whisper-small` + 12 XLM-R 3-seed models):
     Computes exact WER, matched utterances, 3-seed Mean+/-SD on Clean CoNLL F1, Real-ASR Entity-Value F1,
     ASR Intent Acc, ASR+Drop50 (K=10), ASR+Wrong40 (K=10), ASR+Perm (K=10), plus 2,000-rep fixed-weights Holm
     bootstraps AND 2-stage Hierarchical Bootstraps + per-seed deltas.

Saves `results/phase55/phase55_full_audit.json`.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import softmax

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
from causal_engine import entropy_norm
from noise_and_graph import corrupt_knowledge_matrix
from run_phase4_rebuttal_suite import K_KB_DRAWS, SEEDS, holm_bonferroni, mean_sd
from run_phase5_eval_all import eval_external_pair
from run_phase5_speech_massive_asr import bio_to_entity_values, compute_asr_entity_value_f1
from run_phase5_stats_and_fig6 import (
    eval_external_micro_acc_and_flip_auroc,
    fast_macro_f1,
    paired_macro_f1_boot_multi,
    paired_span_f1_boot_from_counts,
    per_utt_asr_counts,
    per_utt_bio_counts,
)
from run_phase55_ieee_remediation import (
    hierarchical_boot_macro_f1,
    hierarchical_boot_span_counts,
)
from run_phase55_speech_massive_de import load_massive_de_bio

P3_DIR = ROOT / "results" / "phase3"
P5_DIR = ROOT / "results" / "phase5"
P55_DIR = ROOT / "results" / "phase55"


def audit_phase55_nan() -> dict:
    files = sorted(P55_DIR.glob("*.npz"))
    bad = []
    for f in files:
        d = np.load(f, allow_pickle=True)
        for k in d.files:
            arr = d[k]
            if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
                bad.append((f.name, k))
    print(f"[0. NaN Audit] Checked {len(files)} Phase 5.5 .npz files -> {len(bad)} non-finite arrays.", flush=True)
    return {"n_npz_checked": len(files), "n_nonfinite": len(bad), "bad": bad}


def audit_task55a_wos_aligned() -> dict:
    print("\n=== [1. Task 5.5A] WOS-46985 Aligned NoConst (seed=2026 & seed=2055) vs. 5 Phase 5C Constrained Models ===", flush=True)
    n_cls = 134
    modes = {
        "NoConst_P3_s2026": (P3_DIR / "wos_roberta_s{s}.npz", "te_eps_00_zm", "te_eps_30_zm"),
        "NoConst_Aligned_2026": (P55_DIR / "wos_noconst_aligned_s{s}.npz", "te_eps_00_zm", "te_eps_30_2026_zm"),
        "NoConst_Aligned_2055": (P55_DIR / "wos_noconst_aligned_s{s}.npz", "te_eps_00_zm", "te_eps_30_2055_zm"),
        "Tr_SemLoss": (P5_DIR / "wos_train_semanticloss_s{s}.npz", "te_eps_00_zf", "te_eps_30_zf"),
        "Tr_ForbMass": (P5_DIR / "wos_train_forbiddenmass_s{s}.npz", "te_eps_00_zf", "te_eps_30_zf"),
        "Tr_BndAdd": (P5_DIR / "wos_train_boundedadd_s{s}.npz", "te_eps_00_zf", "te_eps_30_zf"),
        "Tr_EntGate": (P5_DIR / "wos_train_entgate_s{s}.npz", "te_eps_00_zf", "te_eps_30_zf"),
        "Tr_CHRG": (P5_DIR / "wos_train_chrg_s{s}.npz", "te_eps_00_zf", "te_eps_30_zf"),
    }

    ys = []
    preds_clean = {m: [] for m in modes}
    preds_eps30 = {m: [] for m in modes}
    f1_clean = {m: [] for m in modes}
    f1_eps30 = {m: [] for m in modes}

    for s in SEEDS:
        yt_ref = None
        for m, (pat, k0, k30) in modes.items():
            d = np.load(str(pat).format(s=s), allow_pickle=True)
            yt = d["y_test_main"]
            if yt_ref is None:
                yt_ref = yt
                ys.append(yt)
            p0 = d[k0].argmax(1)
            p30 = d[k30].argmax(1)
            preds_clean[m].append(p0)
            preds_eps30[m].append(p30)
            f1_clean[m].append(fast_macro_f1(yt, p0, n_cls))
            f1_eps30[m].append(fast_macro_f1(yt, p30, n_cls))

    summary = {
        m: {
            "clean": mean_sd(f1_clean[m]),
            "eps30": mean_sd(f1_eps30[m]),
            "clean_per_seed": [round(x, 2) for x in f1_clean[m]],
            "eps30_per_seed": [round(x, 2) for x in f1_eps30[m]],
        }
        for m in modes
    }
    for m, v in summary.items():
        print(f"  [WOS {m:21s}] clean={v['clean']['mean']:.2f}+/-{v['clean']['sd']:.2f} {v['clean_per_seed']} | eps30={v['eps30']['mean']:.2f}+/-{v['eps30']['sd']:.2f} {v['eps30_per_seed']}", flush=True)

    # Compare all 5 constrained models against NoConst_Aligned_2055 (100% matched!) on Clean & eps30(seed=2055)
    constrained = ["Tr_SemLoss", "Tr_ForbMass", "Tr_BndAdd", "Tr_EntGate", "Tr_CHRG"]
    comp_clean, comp_eps30 = {}, {}
    p_raw_c, p_raw_30 = [], []
    for i, m in enumerate(constrained):
        bc = paired_macro_f1_boot_multi(ys, preds_clean[m], preds_clean["NoConst_Aligned_2055"], n_cls, n_boot=2000, seed=100 + i)
        hc = hierarchical_boot_macro_f1(ys, preds_clean[m], preds_clean["NoConst_Aligned_2055"], n_cls, n_boot=2000, seed=200 + i)
        b30 = paired_macro_f1_boot_multi(ys, preds_eps30[m], preds_eps30["NoConst_Aligned_2055"], n_cls, n_boot=2000, seed=300 + i)
        h30 = hierarchical_boot_macro_f1(ys, preds_eps30[m], preds_eps30["NoConst_Aligned_2055"], n_cls, n_boot=2000, seed=400 + i)
        comp_clean[m] = {"fixed_boot": bc, "hier_boot": hc}
        comp_eps30[m] = {"fixed_boot": b30, "hier_boot": h30}
        p_raw_c.append(bc["p_raw"])
        p_raw_30.append(b30["p_raw"])

    ph_c = holm_bonferroni(p_raw_c)
    ph_30 = holm_bonferroni(p_raw_30)
    for m, pc, p30 in zip(constrained, ph_c, ph_30):
        comp_clean[m]["fixed_boot"]["p_holm"] = round(float(pc), 4)
        comp_eps30[m]["fixed_boot"]["p_holm"] = round(float(p30), 4)
        print(
            f"  [Matched vs NoConst_Aligned_2055 | {m:12s}] "
            f"Clean: {comp_clean[m]['fixed_boot']['diff']:+.2f} CI[{comp_clean[m]['fixed_boot']['ci_lo']},{comp_clean[m]['fixed_boot']['ci_hi']}] p_h={pc:.4f} | "
            f"hier={comp_clean[m]['hier_boot']['per_seed_diffs']} p_hier={comp_clean[m]['hier_boot']['hier_p_raw']:.4f} || "
            f"eps30(2055): {comp_eps30[m]['fixed_boot']['diff']:+.2f} CI[{comp_eps30[m]['fixed_boot']['ci_lo']},{comp_eps30[m]['fixed_boot']['ci_hi']}] p_h={p30:.4f} | "
            f"hier={comp_eps30[m]['hier_boot']['per_seed_diffs']} p_hier={comp_eps30[m]['hier_boot']['hier_p_raw']:.4f}",
            flush=True,
        )

    # Also compare NoConst_Aligned_2055 vs NoConst_Aligned_2026 directly on eps30 to measure exact typo-seed gap
    seed_gap = paired_macro_f1_boot_multi(ys, preds_eps30["NoConst_Aligned_2055"], preds_eps30["NoConst_Aligned_2026"], n_cls, n_boot=2000, seed=500)
    print(f"  [Typo-Seed Gap (2055 - 2026) on identical NoConst_Aligned models]: {seed_gap}", flush=True)
    return {
        "summary": summary,
        "matched_clean_vs_noconst_aligned": comp_clean,
        "matched_eps30_2055_vs_noconst_aligned": comp_eps30,
        "typo_seed_gap_2055_minus_2026": seed_gap,
    }


def audit_task55b_qwen14b() -> dict:
    print("\n=== [2. Task 5.5B] Qwen2.5-14B-Instruct (4-bit NF4, 7-Shot Balanced) on GoEmotions & WOS-46985 ===", flush=True)
    out = {}
    for ds_key, npz_name, base_pat, tag in [
        ("goemotions", "llm_qwen25_14b_7shot_goemotions_aux.npz", "goemotions_noconst_s{seed}.npz", "GoE/Qwen14B-7shot"),
        ("wos_46985", "llm_qwen25_14b_7shot_wos_aux.npz", "wos_roberta_s{seed}.npz", "WOS/Qwen14B-7shot"),
    ]:
        fp = P55_DIR / npz_name
        ev = eval_external_pair(P3_DIR, [fp], base_pat, tag)
        acc_flip = eval_external_micro_acc_and_flip_auroc([fp], base_pat, tag)
        out[ds_key] = {"eval_k10": ev, "acc_and_flip_auroc": acc_flip}
    return out


def audit_task55c_speech_massive_de() -> dict:
    print("\n=== [3. Task 5.5C] Speech-MASSIVE de-DE (German Whisper-small ASR + 12 XLM-R 3-Seed Models) ===", flush=True)
    cache_path = P55_DIR / "speech_massive_de_whisper_small.json"
    asr_cache = json.loads(cache_path.read_text(encoding="utf-8"))
    _, _, (te_w, _, te_yb, _), _, _, _, bio_tags = load_massive_de_bio()
    m_idxs = asr_cache["matched_massive_test_indices"]
    asr_words = asr_cache["asr_words"]
    gold_bags_asr = [bio_to_entity_values(te_w[i], np.asarray(te_yb[i], dtype=np.int64), bio_tags) for i in m_idxs]

    models = ["NoConst", "Train_BoundedAdd", "Train_EntGate", "Train_CHRG_TokOnly"]
    out = {
        "wer_pct": asr_cache["wer_pct"],
        "n_matched": asr_cache["n_matched"],
        "n_clean_test": len(te_w),
        "models": {},
        "bootstraps_fixed": {},
        "bootstraps_hier": {},
    }

    cnt_cln = {m: ([], [], []) for m in models}
    cnt_asr = {m: ([], [], []) for m in models}
    cnt_d50 = {m: ([], [], []) for m in models}
    cnt_w40 = {m: ([], [], []) for m in models}
    cnt_prm = {m: ([], [], []) for m in models}
    # Also keep per-seed draw-averaged counts for hierarchical bootstrap on K=10 stress? Better: keep (S, N) for clean & real ASR,
    # and exact (S*K, N) fixed-weights bootstrap for K=10 stress regimes!
    per_seed_scores = {m: {r: [] for r in ["clean_f1", "asr_f1", "asr_int_acc", "asr_drop50_k10", "asr_wrong40_k10", "asr_perm_k10"]} for m in models}

    for m in models:
        for seed in SEEDS:
            fp = P55_DIR / f"speech_massive_de_{m.lower()}_s{seed}.npz"
            d = np.load(fp, allow_pickle=True)
            M = d["M_clean"].astype(np.float64)
            tags = [str(x) for x in d["bio_tags"].tolist()]

            # Clean CoNLL F1
            pr_cln = np.argmax(d["te_eps_00_zbio_fus"], -1)
            tp, fp_c, fn = per_utt_bio_counts(pr_cln, d["y_test_bio"], d["test_lens"], tags)
            cnt_cln[m][0].append(tp); cnt_cln[m][1].append(fp_c); cnt_cln[m][2].append(fn)
            per_seed_scores[m]["clean_f1"].append(compute_span_f1(pr_cln, d["y_test_bio"], d["test_lens"], tags)[0])

            # Real ASR clean KB
            pr_asr = np.argmax(d["asr_zbio_fus"], -1)
            tp_a, fp_a, fn_a = per_utt_asr_counts(asr_words, pr_asr, gold_bags_asr, tags)
            cnt_asr[m][0].append(tp_a); cnt_asr[m][1].append(fp_a); cnt_asr[m][2].append(fn_a)
            per_seed_scores[m]["asr_f1"].append(compute_asr_entity_value_f1(asr_words, pr_asr, gold_bags_asr, tags))
            per_seed_scores[m]["asr_int_acc"].append(100.0 * float(np.mean(np.argmax(d["asr_za"], 1) == d["y_asr_aux"])))

            # Real ASR + K=10 KB stress (Drop50, Wrong40, Perm)
            pa_asr = softmax(d["asr_za"].astype(np.float64), 1)
            z_raw = d["asr_zbio_raw"].astype(np.float32)
            qs, qe, _ = compute_bio_token_slot_probs(z_raw, d["asr_lens"])

            for rname, kmode, rate, cdict in [
                ("asr_drop50_k10", "drop", 0.50, cnt_d50),
                ("asr_wrong40_k10", "wrong_rows", 0.40, cnt_w40),
                ("asr_perm_k10", "permute", 1.0, cnt_prm),
            ]:
                vals = []
                for draw in range(K_KB_DRAWS):
                    Mk, Vk = corrupt_knowledge_matrix(M, kmode, rate, seed=seed + draw * 100, row_normalize=False)
                    rm = np.clip(Mk.max(axis=1, keepdims=True), 1e-6, None)
                    Mrel = np.clip(Mk / rm, 0.0, 1.0)
                    if m == "NoConst":
                        pr = np.argmax(z_raw, -1)
                    elif m == "Train_BoundedAdd":
                        pr = np.argmax(z_raw + _slot_vec_to_bio_vec((1.5 * ((pa_asr @ Mrel) - 0.5)).astype(np.float32), 0.0)[:, None, :], -1)
                    else:
                        lp = _slot_vec_to_bio_vec(np.log(np.clip(pa_asr @ Mrel, 1e-3, 1.0)).astype(np.float32), 0.0)[:, None, :]
                        if m == "Train_EntGate":
                            g = np.clip(1.0 - entropy_norm(pa_asr), 0.0, 1.0).astype(np.float32)[:, None, None]
                        else:
                            g = compute_bio_chrg_signals(pa_asr, qs, qe, Mk, Vk)["g_tok_cmp"].astype(np.float32)[:, :, None]
                        pr = np.argmax(z_raw + g * lp, -1)
                    tp_k, fp_k, fn_k = per_utt_asr_counts(asr_words, pr, gold_bags_asr, tags)
                    cdict[m][0].append(tp_k); cdict[m][1].append(fp_k); cdict[m][2].append(fn_k)
                    den = 2 * tp_k.sum() + fp_k.sum() + fn_k.sum()
                    vals.append(float(100.0 * 2 * tp_k.sum() / max(den, 1)))
                per_seed_scores[m][rname].append(float(np.mean(vals)))

        out["models"][m] = {r: mean_sd(v) for r, v in per_seed_scores[m].items()}
        out["models"][m]["per_seed"] = {r: [round(x, 2) for x in v] for r, v in per_seed_scores[m].items()}
        md = out["models"][m]
        print(
            f"  [DE {m:18s}] Clean={md['clean_f1']['mean']:.2f}+/-{md['clean_f1']['sd']:.2f} | "
            f"ASR={md['asr_f1']['mean']:.2f}+/-{md['asr_f1']['sd']:.2f} (IntAcc={md['asr_int_acc']['mean']:.2f}%) | "
            f"Drop50={md['asr_drop50_k10']['mean']:.2f} | Wrong40={md['asr_wrong40_k10']['mean']:.2f} | Perm={md['asr_perm_k10']['mean']:.2f}",
            flush=True,
        )

    arr_c = {m: tuple(np.stack(cnt_cln[m][i], axis=0) for i in range(3)) for m in models}
    arr_a = {m: tuple(np.stack(cnt_asr[m][i], axis=0) for i in range(3)) for m in models}
    arr_d = {m: tuple(np.stack(cnt_d50[m][i], axis=0) for i in range(3)) for m in models}
    arr_w = {m: tuple(np.stack(cnt_w40[m][i], axis=0) for i in range(3)) for m in models}
    arr_p = {m: tuple(np.stack(cnt_prm[m][i], axis=0) for i in range(3)) for m in models}

    # Fixed-weights 2,000-rep utterance-level bootstrap with Holm-Bonferroni (m=8)
    fixed_specs = [
        ("clean_Tok_vs_NoConst", arr_c, "Train_CHRG_TokOnly", "NoConst", 601),
        ("asr_Tok_vs_NoConst", arr_a, "Train_CHRG_TokOnly", "NoConst", 602),
        ("asr_Tok_vs_BndAdd", arr_a, "Train_CHRG_TokOnly", "Train_BoundedAdd", 603),
        ("asr_Tok_vs_EntGate", arr_a, "Train_CHRG_TokOnly", "Train_EntGate", 604),
        ("drop50_Tok_vs_EntGate", arr_d, "Train_CHRG_TokOnly", "Train_EntGate", 605),
        ("drop50_Tok_vs_NoConst", arr_d, "Train_CHRG_TokOnly", "NoConst", 606),
        ("wrong40_Tok_vs_EntGate", arr_w, "Train_CHRG_TokOnly", "Train_EntGate", 607),
        ("perm_Tok_vs_EntGate", arr_p, "Train_CHRG_TokOnly", "Train_EntGate", 608),
    ]
    raw_ps = []
    for name, ad, ma, mb, sd in fixed_specs:
        b = paired_span_f1_boot_from_counts(*ad[ma], *ad[mb], n_boot=2000, seed=sd)
        out["bootstraps_fixed"][name] = b
        raw_ps.append(b["p_raw"])
    ph = holm_bonferroni(raw_ps)
    for (name, *_), p in zip(fixed_specs, ph):
        out["bootstraps_fixed"][name]["p_holm"] = round(float(p), 4)
        print(f"  [DE Fixed Boot {name:24s}] {out['bootstraps_fixed'][name]}", flush=True)

    # Also compute Wrong40 & Perm vs NoConst (exploratory reference)
    out["bootstraps_fixed"]["wrong40_Tok_vs_NoConst"] = paired_span_f1_boot_from_counts(*arr_w["Train_CHRG_TokOnly"], *arr_w["NoConst"], n_boot=2000, seed=609)
    out["bootstraps_fixed"]["perm_Tok_vs_NoConst"] = paired_span_f1_boot_from_counts(*arr_p["Train_CHRG_TokOnly"], *arr_p["NoConst"], n_boot=2000, seed=610)

    # Two-stage Hierarchical Bootstrap on Clean & Real ASR (and Clean vs BndAdd)
    hier_specs = [
        ("clean_Tok_vs_NoConst", arr_c, "Train_CHRG_TokOnly", "NoConst", 701),
        ("clean_Tok_vs_BndAdd", arr_c, "Train_CHRG_TokOnly", "Train_BoundedAdd", 702),
        ("asr_Tok_vs_NoConst", arr_a, "Train_CHRG_TokOnly", "NoConst", 703),
        ("asr_Tok_vs_BndAdd", arr_a, "Train_CHRG_TokOnly", "Train_BoundedAdd", 704),
        ("asr_Tok_vs_EntGate", arr_a, "Train_CHRG_TokOnly", "Train_EntGate", 705),
    ]
    for name, ad, ma, mb, sd in hier_specs:
        h = hierarchical_boot_span_counts(*ad[ma], *ad[mb], n_boot=2000, seed=sd)
        out["bootstraps_hier"][name] = h
        print(f"  [DE Hier  Boot {name:24s}] {h}", flush=True)

    return out


def main():
    t0 = time.perf_counter()
    res = {
        "nan_audit": audit_phase55_nan(),
        "task55a_wos_aligned": audit_task55a_wos_aligned(),
        "task55b_qwen14b": audit_task55b_qwen14b(),
        "task55c_speech_massive_de": audit_task55c_speech_massive_de(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    dst = P55_DIR / "phase55_full_audit.json"
    dst.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== Phase 5.5 Full Audit COMPLETE in {res['elapsed_sec']}s -> {dst} ===", flush=True)


if __name__ == "__main__":
    main()
