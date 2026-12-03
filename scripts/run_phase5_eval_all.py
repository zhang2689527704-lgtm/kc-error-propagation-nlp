"""
Phase 5 Unified K=10 Evaluation & Paired Bootstrap Aggregator
Evaluates all Phase 5 GPU outputs (5A Qwen2.5-7B 7-shot, 5B 3-seed DeBERTa-v3-large,
5C 3-seed WOS-46985 end-to-end, 5D Speech-MASSIVE ru-RU real ASR) with exact K=10 KB draws,
exact dataset-level Macro-F1 / Entity-F1 paired bootstraps, and Holm-Bonferroni correction.

Saves `phase5_master_summary.json` to `--p5_dir`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import env_paths  # noqa: E402, F401

import numpy as np
from scipy.special import softmax
from sklearn.metrics import f1_score

from bio_causal_engine import _slot_vec_to_bio_vec, compute_bio_chrg_signals, compute_bio_token_slot_probs, compute_span_f1
from causal_engine import entropy_norm, jsd_norm
from chrg_calibrated import extract_multiclass_chrg_features
from data_loaders import load_massive_bio
from noise_and_graph import corrupt_knowledge_matrix
from run_phase4_rebuttal_suite import (
    K_KB_DRAWS,
    SEEDS,
    fit_multiclass_gate_custom,
    fit_temperature,
    holm_bonferroni,
    inject_aux_errors_entropy_preserving,
    mean_sd,
)
from run_phase45_final_sync import paired_bootstrap_macro_f1_nested_k
from run_phase5_speech_massive_asr import bio_to_entity_values, compute_asr_entity_value_f1


def eval_external_pair(p3_dir: Path, ext_npzs: list[Path], base_pat: str, tag: str) -> dict:
    """Evaluate external prior (either 1 shared LLM npz or 3 seed-matched DeBERTa npzs) paired with 3-seed RoBERTa."""
    if not all(p.exists() for p in ext_npzs):
        return {"status": "missing_files"}
    regimes = ["eps00_real", "eps30_real", "eps00_wrong40"]
    methods = ["NoConst", "EntGate", "TempScaled_EntGate", "CHRG_Compat", "CHRG_Hybrid", "CHRG_Calib_Transfer", "CHRG_Calib_Refit"]
    f1_acc = {r: {m: [] for m in methods} for r in regimes}
    acc_acc = {r: {m: [] for m in methods} for r in ["eps00_real", "eps30_real"]}
    pred_n = {r: {m: [] for m in methods} for r in regimes}
    aux_accs, sh_errs, hc80s, temps = [], [], [], []
    y_tm_ref = n_cls = None

    for idx, seed in enumerate(SEEDS):
        db = np.load(p3_dir / base_pat.format(seed=seed), allow_pickle=True)
        de = np.load(ext_npzs[idx if len(ext_npzs) == len(SEEDS) else 0], allow_pickle=True)
        M = db["M_clean"].astype(np.float64)
        V = (M > 0.0).astype(np.float64)
        y_va, y_vm = db["y_val_aux"], db["y_val_main"]
        y_ta, y_tm = db["y_test_aux"], db["y_test_main"]
        y_tm_ref, n_cls = y_tm, int(M.shape[1])

        T_ext = fit_temperature(de["val_za"], y_va)
        temps.append(T_ext)
        sc_trn, clf_trn = fit_multiclass_gate_custom(db["val_za"], db["val_zm"], y_va, y_vm, M, list(range(7)), ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)
        sc_ref, clf_ref = fit_multiclass_gate_custom(de["val_za"], db["val_zm"], y_va, y_vm, M, list(range(7)), ["clean", "err30", "drop40", "wrong40"], seed=1000 + seed)

        pa_e0 = softmax(de["te_eps_00_za"].astype(np.float64), 1)
        pa_e30 = softmax(de["te_eps_30_za"].astype(np.float64), 1)
        zm0, zm30 = db["te_eps_00_zm"].astype(np.float64), db["te_eps_30_zm"].astype(np.float64)
        pm0, pm30 = softmax(zm0, 1), softmax(zm30, 1)

        aux_err = (np.argmax(pa_e0, 1) != y_ta)
        main_err = (np.argmax(zm0, 1) != y_tm)
        aux_accs.append(100.0 * float((~aux_err).mean()))
        sh_errs.append(100.0 * float((aux_err & main_err).sum() / max(aux_err.sum(), 1)))
        hc80s.append(100.0 * float((pa_e0.max(1)[aux_err] >= 0.80).mean()) if aux_err.sum() > 0 else 0.0)

        def run_one(z0, pm, za_e, pi_e, Mu, Vu):
            lp = np.log(np.clip(pi_e @ Mu, 1e-6, 1.0))
            pi_t = softmax(za_e.astype(np.float64) / T_ext, 1)
            lp_t = np.log(np.clip(pi_t @ Mu, 1e-6, 1.0))
            ge = 1.0 - entropy_norm(pi_e)
            gt = 1.0 - entropy_norm(pi_t)
            gc = (pm * (pi_e @ Vu)).sum(1)
            q = pi_e @ Mu
            q = q / np.clip(q.sum(1, keepdims=True), 1e-12, None)
            gh = gc * (0.5 + 0.5 * (1.0 - jsd_norm(pm, q)))
            feats = extract_multiclass_chrg_features(pm, pi_e, Mu, Vu)
            gtrn = clf_trn.predict_proba(sc_trn.transform(feats))[:, 1] ** 2
            gref = clf_ref.predict_proba(sc_ref.transform(feats))[:, 1] ** 2
            return {
                "NoConst": np.argmax(z0, 1),
                "EntGate": np.argmax(z0 + ge[:, None] * lp, 1),
                "TempScaled_EntGate": np.argmax(z0 + gt[:, None] * lp_t, 1),
                "CHRG_Compat": np.argmax(z0 + gc[:, None] * lp, 1),
                "CHRG_Hybrid": np.argmax(z0 + gh[:, None] * lp, 1),
                "CHRG_Calib_Transfer": np.argmax(z0 + gtrn[:, None] * lp, 1),
                "CHRG_Calib_Refit": np.argmax(z0 + gref[:, None] * lp, 1),
            }

        for rname, z0, pm, za_e, pi_e in [("eps00_real", zm0, pm0, de["te_eps_00_za"], pa_e0), ("eps30_real", zm30, pm30, de["te_eps_30_za"], pa_e30)]:
            pr = run_one(z0, pm, za_e, pi_e, M, V)
            for m, p in pr.items():
                f1_acc[rname][m].append(100.0 * f1_score(y_tm, p, average="macro", zero_division=0))
                acc_acc[rname][m].append(100.0 * float(np.mean(p == y_tm)))
                pred_n[rname][m].append([p])

        kf1 = {m: [] for m in methods}
        kp = {m: [] for m in methods}
        for draw in range(K_KB_DRAWS):
            Mk, Vk = corrupt_knowledge_matrix(M, "wrong_rows", 0.40, seed=seed + draw * 100, row_normalize=True)
            pr = run_one(zm0, pm0, de["te_eps_00_za"], pa_e0, Mk, Vk)
            for m, p in pr.items():
                kf1[m].append(100.0 * f1_score(y_tm, p, average="macro", zero_division=0))
                kp[m].append(p)
        for m in methods:
            f1_acc["eps00_wrong40"][m].append(float(np.mean(kf1[m])))
            pred_n["eps00_wrong40"][m].append(kp[m])

    # Paired bootstrap Cmp vs TempE and Hyb vs TempE
    boot = {}
    for cname, ma, mb in [("Cmp_vs_TempE", "CHRG_Compat", "TempScaled_EntGate"), ("Hyb_vs_TempE", "CHRG_Hybrid", "TempScaled_EntGate"), ("Trans_vs_EntG", "CHRG_Calib_Transfer", "EntGate")]:
        raw = {r: paired_bootstrap_macro_f1_nested_k(pred_n[r][ma], pred_n[r][mb], y_tm_ref, n_cls) for r in regimes}
        pa = holm_bonferroni([raw[r]["p_raw"] for r in regimes])
        for r, p in zip(regimes, pa):
            raw[r]["p_holm"] = round(float(p), 5)
        boot[cname] = raw

    print(f"  [{tag}] AuxAcc={np.mean(aux_accs):.2f}% HC80={np.mean(hc80s):.1f}% T={np.mean(temps):.2f} | Wrong40(K=10): TempE={mean_sd(f1_acc['eps00_wrong40']['TempScaled_EntGate'])} vs Cmp={mean_sd(f1_acc['eps00_wrong40']['CHRG_Compat'])} Hyb={mean_sd(f1_acc['eps00_wrong40']['CHRG_Hybrid'])}", flush=True)
    return {
        "aux_acc": mean_sd(aux_accs), "shared_err": mean_sd(sh_errs), "hc80": mean_sd(hc80s), "T_mean": round(float(np.mean(temps)), 3),
        "macro_f1": {r: {m: mean_sd(v) for m, v in md.items()} for r, md in f1_acc.items()},
        "micro_acc": {r: {m: mean_sd(v) for m, v in md.items()} for r, md in acc_acc.items()},
        "bootstraps_k10": boot,
    }


def eval_wos_traintime(p3_dir: Path, p5_dir: Path) -> dict:
    modes = {
        "NoConst": p3_dir / "wos_roberta_s{seed}.npz",
        "Train_SemanticLoss": p5_dir / "wos_train_semanticloss_s{seed}.npz",
        "Train_ForbiddenMass": p5_dir / "wos_train_forbiddenmass_s{seed}.npz",
        "Train_BoundedAdd": p5_dir / "wos_train_boundedadd_s{seed}.npz",
        "Train_EntGate": p5_dir / "wos_train_entgate_s{seed}.npz",
        "Train_CHRG": p5_dir / "wos_train_chrg_s{seed}.npz",
    }
    res = {}
    for m, pat in modes.items():
        if not all(Path(str(pat).format(seed=s)).exists() for s in SEEDS):
            continue
        acc = {r: [] for r in ["clean", "eps30", "err50_ep", "drop50_k10", "wrong40_k10", "perm_k10"]}
        for seed in SEEDS:
            d = np.load(str(pat).format(seed=seed), allow_pickle=True)
            M = d["M_clean"].astype(np.float64)
            V = (M > 0.0).astype(np.float64)
            y_ta, y_tm = d["y_test_aux"], d["y_test_main"]
            za0, zm0 = d["te_eps_00_za"].astype(np.float64), d["te_eps_00_zm"].astype(np.float64)
            pa0 = softmax(za0, 1)
            zf0 = d["te_eps_00_zf"].astype(np.float64) if "te_eps_00_zf" in d else zm0
            zf30 = d["te_eps_30_zf"].astype(np.float64) if "te_eps_30_zf" in d else d["te_eps_30_zm"].astype(np.float64)
            acc["clean"].append(100.0 * f1_score(y_tm, np.argmax(zf0, 1), average="macro", zero_division=0))
            acc["eps30"].append(100.0 * f1_score(y_tm, np.argmax(zf30, 1), average="macro", zero_division=0))

            def fwd(pi_u, Mu, Vu):
                if m in ("NoConst", "Train_SemanticLoss", "Train_ForbiddenMass"):
                    return np.argmax(zm0, 1)
                if m == "Train_BoundedAdd":
                    return np.argmax(zm0 + 1.25 * (pi_u @ Mu), 1)
                lp = np.log(np.clip(pi_u @ Mu, 1e-6, 1.0))
                if m == "Train_EntGate":
                    return np.argmax(zm0 + (1.0 - entropy_norm(pi_u))[:, None] * lp, 1)
                pm = softmax(zm0, 1)
                gc = (pm * (pi_u @ Vu)).sum(1)
                q = pi_u @ Mu
                q = q / np.clip(q.sum(1, keepdims=True), 1e-12, None)
                g = gc * (0.5 + 0.5 * (1.0 - jsd_norm(pm, q)))
                return np.argmax(zm0 + g[:, None] * lp, 1)

            pi_e50 = inject_aux_errors_entropy_preserving(za0, y_ta, 0.50, seed=seed)
            acc["err50_ep"].append(100.0 * f1_score(y_tm, fwd(pi_e50, M, V), average="macro", zero_division=0))
            for rname, kmode, rate in [("drop50_k10", "drop", 0.50), ("wrong40_k10", "wrong_rows", 0.40), ("perm_k10", "permute", 1.0)]:
                vals = []
                for draw in range(K_KB_DRAWS):
                    Mk, Vk = corrupt_knowledge_matrix(M, kmode, rate, seed=seed + draw * 100, row_normalize=True)
                    vals.append(100.0 * f1_score(y_tm, fwd(pa0, Mk, Vk), average="macro", zero_division=0))
                acc[rname].append(float(np.mean(vals)))
        res[m] = {r: mean_sd(v) for r, v in acc.items()}
        print(f"  [WOS E2E {m:20s}] clean={res[m]['clean']} eps30={res[m]['eps30']} drop50={res[m]['drop50_k10']} perm={res[m]['perm_k10']}", flush=True)
    return res


def eval_speech_massive(p5_dir: Path) -> dict:
    cache_path = p5_dir / "speech_massive_ru_whisper_small.json"
    if not cache_path.exists():
        return {"status": "missing_asr_cache"}
    asr_cache = json.loads(cache_path.read_text(encoding="utf-8"))
    _, _, (te_w, _, te_yb, _), _, _, _, bio_tags = load_massive_bio("ru-RU")
    m_idxs = asr_cache["matched_massive_test_indices"]
    asr_words = asr_cache["asr_words"]
    gold_bags_asr = [bio_to_entity_values(te_w[i], np.asarray(te_yb[i], dtype=np.int64), bio_tags) for i in m_idxs]

    out = {"wer_pct": asr_cache["wer_pct"], "n_matched": asr_cache["n_matched"], "models": {}}
    for m in ["NoConst", "Train_BoundedAdd", "Train_EntGate", "Train_CHRG_TokOnly"]:
        files = [p5_dir / f"speech_massive_ru_{m.lower()}_s{s}.npz" for s in SEEDS]
        if not all(f.exists() for f in files):
            continue
        acc = {r: [] for r in ["clean_f1", "asr_f1", "asr_int_acc", "asr_drop50_k10", "asr_perm_k10"]}
        for seed, fp in zip(SEEDS, files):
            d = np.load(fp, allow_pickle=True)
            M = d["M_clean"].astype(np.float64)
            tags = [str(x) for x in d["bio_tags"].tolist()]
            acc["clean_f1"].append(compute_span_f1(np.argmax(d["te_eps_00_zbio_fus"], -1), d["y_test_bio"], d["test_lens"], tags)[0])
            acc["asr_f1"].append(compute_asr_entity_value_f1(asr_words, np.argmax(d["asr_zbio_fus"], -1), gold_bags_asr, tags))
            acc["asr_int_acc"].append(100.0 * float(np.mean(np.argmax(d["asr_za"], 1) == d["y_asr_aux"])))

            pa_asr = softmax(d["asr_za"].astype(np.float64), 1)
            z_raw = d["asr_zbio_raw"].astype(np.float32)
            qs, qe, _ = compute_bio_token_slot_probs(z_raw, d["asr_lens"])
            for rname, kmode, rate in [("asr_drop50_k10", "drop", 0.50), ("asr_perm_k10", "permute", 1.0)]:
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
                            g = (1.0 - entropy_norm(pa_asr)).astype(np.float32)[:, None, None]
                        else:
                            g = compute_bio_chrg_signals(pa_asr, qs, qe, Mk, Vk)["g_tok_cmp"][:, :, None]
                        pr = np.argmax(z_raw + g * lp, -1)
                    vals.append(compute_asr_entity_value_f1(asr_words, pr, gold_bags_asr, tags))
                acc[rname].append(float(np.mean(vals)))
        out["models"][m] = {r: mean_sd(v) for r, v in acc.items()}
        print(f"  [Speech-MASSIVE ru {m:18s}] clean={out['models'][m]['clean_f1']} asr={out['models'][m]['asr_f1']} asr_perm={out['models'][m]['asr_perm_k10']}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p3_dir", type=str, default=str(ROOT / "results" / "phase3"))
    ap.add_argument("--p5_dir", type=str, default=str(ROOT / "results" / "phase5"))
    args = ap.parse_args()
    p3_dir, p5_dir = Path(args.p3_dir), Path(args.p5_dir)
    p5_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "qwen7b_7shot_goemotions": eval_external_pair(p3_dir, [p5_dir / "llm_qwen25_7b_7shot_goemotions_aux.npz"], "goemotions_noconst_s{seed}.npz", "GoE/Qwen7B-7shot"),
        "qwen7b_7shot_wos": eval_external_pair(p3_dir, [p5_dir / "llm_qwen25_7b_7shot_wos_aux.npz"], "wos_roberta_s{seed}.npz", "WOS/Qwen7B-7shot"),
        "deberta_3seed_goemotions": eval_external_pair(p3_dir, [p5_dir / f"hetero_deberta_large_goemotions_s{s}_aux.npz" for s in SEEDS], "goemotions_noconst_s{seed}.npz", "GoE/DeB-L-3seed"),
        "deberta_3seed_wos": eval_external_pair(p3_dir, [p5_dir / f"hetero_deberta_large_wos_s{s}_aux.npz" for s in SEEDS], "wos_roberta_s{seed}.npz", "WOS/DeB-L-3seed"),
        "wos_traintime_k10": eval_wos_traintime(p3_dir, p5_dir),
        "speech_massive_ru_asr": eval_speech_massive(p5_dir),
    }
    dst = p5_dir / "phase5_master_summary.json"
    dst.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Phase 5 Master Summary saved -> {dst} ===", flush=True)


if __name__ == "__main__":
    main()
