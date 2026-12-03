"""
Phase 3.5 — Master Evaluation, Paired Bootstrap + Holm-Bonferroni Stats, and Publication Figure
Combines:
  - Phase 3 frozen 3-seed RoBERTa-base primary logits (`--p3_dir`)
  - Phase 3.5 heterogeneous DeBERTa-v3-large & zero-shot Qwen2.5-3B-Instruct auxiliary logits (`--p35_dir`)
  - Phase 3.5 MASSIVE en-US BIO training-time 3-seed models (`--p35_dir`)

Outputs into `--p35_dir`:
  - `phase35_master_summary.json`
  - `phase35_hetero_llm_table.csv`
  - `phase35_massive_traintime_table.csv`
  - `figures/fig6_hetero_llm_and_massive_traintime.png / .pdf / _gray.png / _gray.pdf`
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import env_paths  # noqa: E402, F401

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax
from sklearn.metrics import f1_score, roc_auc_score

from causal_engine import entropy_norm, jsd_norm
from chrg_calibrated import MulticlassCHRGCalib
from noise_and_graph import corrupt_knowledge_matrix

SEEDS = [42, 43, 44]


def mean_sd(vals: List[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {"mean": round(float(arr.mean()), 2), "sd": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 2)}


def paired_bootstrap(diff: np.ndarray, n_boot: int = 2000, seed: int = 2026) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    N = len(diff)
    obs = float(diff.mean())
    boots = diff[rng.integers(0, N, size=(n_boot, N))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = min(1.0, 2.0 * min(float(np.mean(boots <= 0.0)), float(np.mean(boots >= 0.0))))
    return {"diff": round(100.0 * obs, 3), "ci_lo": round(100.0 * float(lo), 3), "ci_hi": round(100.0 * float(hi), 3), "p_raw": round(p, 5)}


def holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m)
    rmax = 0.0
    for rank, idx in enumerate(order):
        rmax = max(rmax, min(1.0, pvals[idx] * (m - rank)))
        adj[idx] = rmax
    return [round(float(x), 5) for x in adj]


def write_csv(path: Path, rows: List[dict]):
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r.keys()))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def eval_hetero_pair(ds_name: str, aux_label: str, aux_npz_path: Path, p3_dir: Path, pat: str) -> dict | None:
    if not aux_npz_path.exists():
        print(f"  [SKIP] Missing {aux_npz_path}", flush=True)
        return None
    da = np.load(aux_npz_path)
    regimes = ["eps00_real", "eps30_real", "eps00_drop50", "eps00_wrong40", "eps00_perm"]
    store = {r: {} for r in regimes}
    boot_vs_ent = {r: [] for r in regimes}
    boot_vs_noconst = {r: [] for r in ["eps00_real", "eps30_real"]}
    boot_p1_vs_noconst = {r: [] for r in ["eps00_real", "eps30_real"]}
    diag_list = []
    diag30_list = []

    for seed in SEEDS:
        dm = np.load(p3_dir / pat.format(seed=seed))
        M = dm["M_clean"].astype(np.float64)
        V = (M > 0.0).astype(np.float64)
        y_va, y_vm = dm["y_val_aux"], dm["y_val_main"]
        y_ta, y_tm = dm["y_test_aux"], dm["y_test_main"]
        assert np.array_equal(da["y_val_aux"], y_va), f"Val aux alignment mismatch on {ds_name} s{seed}!"
        assert np.array_equal(da["y_test_aux"], y_ta), f"Test aux alignment mismatch on {ds_name} s{seed}!"

        # Fit CHRG_Calib STRICTLY on validation using the external/heterogeneous auxiliary logits!
        # (seed=1000+seed is IDENTICAL to Phase 3 so synthetic validation views match exactly)
        calib = MulticlassCHRGCalib(gamma=1.0, C=0.25, power=2.0).fit(
            da["val_za"], dm["val_zm"], y_va, y_vm, M, seed=1000 + seed
        )

        # Diagnostics at eps_00
        za0 = da["te_eps_00_za"].astype(np.float64)
        zm0 = dm["te_eps_00_zm"].astype(np.float64)
        pa0, pm0 = softmax(za0, axis=1), softmax(zm0, axis=1)
        a_ok = (np.argmax(pa0, axis=1) == y_ta)
        m_ok = (np.argmax(pm0, axis=1) == y_tm)
        shared_err = 100.0 * float(((~a_ok) & (~m_ok)).sum() / max(1, (~m_ok).sum()))
        hc80 = 100.0 * float(np.mean(np.max(pa0, axis=1)[~a_ok] >= 0.80)) if (~a_ok).sum() > 0 else 0.0

        lp0 = np.log(np.clip(pa0 @ M, 1e-6, 1.0))
        f_ok = (np.argmax(zm0 + lp0, axis=1) == y_tm)
        flips = (m_ok != f_ok)
        s_ent = 1.0 - entropy_norm(pa0)
        s_cmp = np.clip(np.sum(pm0 * (pa0 @ V), axis=1), 0.0, 1.0)
        s_cal = calib.predict_prob(pm0, pa0, M, V)
        diag_list.append({
            "aux_acc": 100.0 * float(a_ok.mean()),
            "main_f1": 100.0 * float(f1_score(y_tm, np.argmax(zm0, 1), average="macro", zero_division=0)),
            "shared_err_pct": shared_err,
            "hc80_pct": hc80,
            "aux_ent_auc": float(roc_auc_score(a_ok.astype(int), s_ent)),
            "flip_ent_auc": float(roc_auc_score(f_ok[flips].astype(int), s_ent[flips])) if flips.sum() >= 6 and len(np.unique(f_ok[flips])) == 2 else np.nan,
            "flip_cmp_auc": float(roc_auc_score(f_ok[flips].astype(int), s_cmp[flips])) if flips.sum() >= 6 and len(np.unique(f_ok[flips])) == 2 else np.nan,
            "flip_cal_auc": float(roc_auc_score(f_ok[flips].astype(int), s_cal[flips])) if flips.sum() >= 6 and len(np.unique(f_ok[flips])) == 2 else np.nan,
        })

        Md50, Vd50 = corrupt_knowledge_matrix(M, "drop", 0.50, seed=seed, row_normalize=True)
        Mw40, Vw40 = corrupt_knowledge_matrix(M, "wrong_rows", 0.40, seed=seed, row_normalize=True)
        Mp, Vp = corrupt_knowledge_matrix(M, "permute", 1.0, seed=seed, row_normalize=True)
        za30 = da["te_eps_30_za"].astype(np.float64)
        zm30 = dm["te_eps_30_zm"].astype(np.float64)
        pa30, pm30 = softmax(za30, axis=1), softmax(zm30, axis=1)
        a_ok30 = (np.argmax(pa30, axis=1) == y_ta)
        m_ok30 = (np.argmax(pm30, axis=1) == y_tm)
        f_ok30 = (np.argmax(zm30 + np.log(np.clip(pa30 @ M, 1e-6, 1.0)), axis=1) == y_tm)
        flips30 = (m_ok30 != f_ok30)
        s_ent30 = 1.0 - entropy_norm(pa30)
        s_cal30 = calib.predict_prob(pm30, pa30, M, V)
        diag30_list.append({
            "aux_acc": 100.0 * float(a_ok30.mean()),
            "main_f1": 100.0 * float(f1_score(y_tm, np.argmax(zm30, 1), average="macro", zero_division=0)),
            "shared_err_pct": 100.0 * float(((~a_ok30) & (~m_ok30)).sum() / max(1, (~m_ok30).sum())),
            "hc80_pct": 100.0 * float(np.mean(np.max(pa30, axis=1)[~a_ok30] >= 0.80)) if (~a_ok30).sum() > 0 else 0.0,
            "aux_ent_auc": float(roc_auc_score(a_ok30.astype(int), s_ent30)),
            "flip_ent_auc": float(roc_auc_score(f_ok30[flips30].astype(int), s_ent30[flips30])) if flips30.sum() >= 6 and len(np.unique(f_ok30[flips30])) == 2 else np.nan,
            "flip_cal_auc": float(roc_auc_score(f_ok30[flips30].astype(int), s_cal30[flips30])) if flips30.sum() >= 6 and len(np.unique(f_ok30[flips30])) == 2 else np.nan,
        })

        cfgs = {
            "eps00_real": (zm0, pm0, pa0, M, V),
            "eps30_real": (zm30, pm30, pa30, M, V),
            "eps00_drop50": (zm0, pm0, pa0, Md50, Vd50),
            "eps00_wrong40": (zm0, pm0, pa0, Mw40, Vw40),
            "eps00_perm": (zm0, pm0, pa0, Mp, Vp),
        }
        for rname, (z0, pm, pi, Mu, Vu) in cfgs.items():
            prior = np.clip(pi @ Mu, 1e-6, 1.0)
            lp = np.log(prior)
            z_hm = z0.copy()
            mv = Vu[np.argmax(pi, axis=1)]
            for i in range(len(z_hm)):
                if mv[i].sum() > 0:
                    z_hm[i, mv[i] == 0.0] = -1e9
            g_ent = (1.0 - entropy_norm(pi))[:, None]
            g_cmp = np.clip(np.sum(pm * (pi @ Vu), axis=1), 0.0, 1.0)[:, None]
            g_cal = calib.predict_gate(pm, pi, Mu, Vu)[:, None]
            # Also evaluate power=1 for strong heterogeneous aux (less conservative when aux is stronger!)
            g_cal_p1 = calib.predict_prob(pm, pi, Mu, Vu)[:, None]
            preds = {
                "NoConst": np.argmax(z0, 1),
                "HardMask": np.argmax(z_hm, 1),
                "LogBarrier_Fix": np.argmax(z0 + lp, 1),
                "EntGate": np.argmax(z0 + g_ent * lp, 1),
                "CHRG_Compat": np.argmax(z0 + g_cmp * lp, 1),
                "CHRG_Calib": np.argmax(z0 + g_cal * lp, 1),
                "CHRG_Calib_p1": np.argmax(z0 + g_cal_p1 * lp, 1),
            }
            for m, pr in preds.items():
                f1v = 100.0 * float(f1_score(y_tm, pr, average="macro", zero_division=0))
                store[rname].setdefault(m, []).append(f1v)
            boot_vs_ent[rname].append((preds["CHRG_Calib"] == y_tm).astype(float) - (preds["EntGate"] == y_tm).astype(float))
            if rname in boot_vs_noconst:
                boot_vs_noconst[rname].append((preds["CHRG_Calib"] == y_tm).astype(float) - (preds["NoConst"] == y_tm).astype(float))
                boot_p1_vs_noconst[rname].append((preds["CHRG_Calib_p1"] == y_tm).astype(float) - (preds["NoConst"] == y_tm).astype(float))

    diag_avg = {k: round(float(np.nanmean([x[k] for x in diag_list])), 4 if "auc" in k else 2) for k in diag_list[0]}
    diag30_avg = {k: round(float(np.nanmean([x[k] for x in diag30_list])), 4 if "auc" in k else 2) for k in diag30_list[0]}
    boot_ent_res = {r: paired_bootstrap(np.mean(np.stack(v, 0), 0)) for r, v in boot_vs_ent.items()}
    p_adj = holm([boot_ent_res[r]["p_raw"] for r in regimes])
    for r, pa in zip(regimes, p_adj):
        boot_ent_res[r]["p_holm"] = pa
    boot_nc_res = {r: paired_bootstrap(np.mean(np.stack(v, 0), 0)) for r, v in boot_vs_noconst.items()}
    boot_p1_nc_res = {r: paired_bootstrap(np.mean(np.stack(v, 0), 0)) for r, v in boot_p1_vs_noconst.items()}

    return {
        "dataset": ds_name,
        "aux_source": aux_label,
        "diagnostics_eps00": diag_avg,
        "diagnostics_eps30": diag30_avg,
        "regimes": {r: {m: mean_sd(vs) for m, vs in mv.items()} for r, mv in store.items()},
        "boot_calib_vs_ent": boot_ent_res,
        "boot_calib_vs_noconst": boot_nc_res,
        "boot_calib_p1_vs_noconst": boot_p1_nc_res,
    }


def aggregate_massive_traintime(p3_dir: Path, p35_dir: Path) -> list:
    rows = []
    # Include NoConst & PostHoc_CHRG_Calib from Phase 3 master summary
    p3_master = json.loads((p3_dir / "phase3_master_summary.json").read_text(encoding="utf-8"))
    kr = p3_master["massive_en_bio"]["key_regimes"]
    for m_name, key_m in [("NoConst", "NoConst"), ("PostHoc_CHRG_Calib", "CHRG_Calib")]:
        rows.append({
            "mode": m_name, "n_seeds": 3,
            "eps00_mean": kr["eps00_real"][key_m]["mean"], "eps00_sd": kr["eps00_real"][key_m]["sd"],
            "eps30_mean": kr["eps30_real"][key_m]["mean"], "eps30_sd": kr["eps30_real"][key_m]["sd"],
            "err50_mean": kr["eps00_err50"][key_m]["mean"], "err50_sd": kr["eps00_err50"][key_m]["sd"],
            "drop50_mean": kr["eps00_drop50"][key_m]["mean"], "drop50_sd": kr["eps00_drop50"][key_m]["sd"],
            "wrong40_mean": kr["eps00_wrong40"][key_m]["mean"], "wrong40_sd": kr["eps00_wrong40"][key_m]["sd"],
            "perm_mean": kr["eps00_perm"][key_m]["mean"], "perm_sd": kr["eps00_perm"][key_m]["sd"],
        })

    for mode in ["Train_BoundedAdd", "Train_EntGate", "Train_CHRG"]:
        audits = []
        for s in SEEDS:
            p = p35_dir / f"massive_en_bio_{mode.lower()}_s{s}_audit.json"
            if p.exists():
                audits.append(json.loads(p.read_text(encoding="utf-8")))
        if not audits:
            continue
        r = {"mode": mode, "n_seeds": len(audits)}
        for k, fn in [
            ("eps00", lambda a: a["eps"]["eps_00"]["fused_entity_f1"]),
            ("eps30", lambda a: a["eps"]["eps_30"]["fused_entity_f1"]),
            ("ora0", lambda a: a["eps"]["eps_00"]["interventions"]["aux_sweep"]["oracle_0"]),
            ("err50", lambda a: a["eps"]["eps_00"]["interventions"]["aux_sweep"]["err_50"]),
            ("drop50", lambda a: a["eps"]["eps_00"]["interventions"]["kb_sweep"]["drop_50"]),
            ("wrong40", lambda a: a["eps"]["eps_00"]["interventions"]["kb_sweep"]["wrong_rows_40"]),
            ("perm", lambda a: a["eps"]["eps_00"]["interventions"]["kb_sweep"]["permuted_M"]),
        ]:
            ms = mean_sd([fn(a) for a in audits])
            r[f"{k}_mean"], r[f"{k}_sd"] = ms["mean"], ms["sd"]
        rows.append(r)
    return rows


def plot_fig6(hetero_results: dict, massive_tt: list, fig_dir: Path, grayscale: bool = False):
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # Panel A & B: Heterogeneous DeBERTa-v3-large & Zero-Shot Qwen2.5-3B on GoEmotions & WOS (Clean Real, Drop50, Wrong40)
    bar_cols = ["#bbbbbb", "#d62728", "#ff7f0e", "#1f77b4"] if not grayscale else ["#eeeeee", "#999999", "#555555", "#111111"]
    bar_hatches = ["", "", "", ""] if not grayscale else ["", "///", "...", ""]
    meths = [("NoConst", "NoConst"), ("LogBarrier_Fix", "LogBarrier"), ("EntGate", "EntGate"), ("CHRG_Calib", "CHRG-Calib (Ours)")]

    for ax, ds_key, title in [
        (axes[0], "goemotions", "A. GoEmotions: Hetero DeBERTa-L & Qwen2.5-3B"),
        (axes[1], "wos", "B. WOS-46985: Hetero DeBERTa-L & Qwen2.5-3B"),
    ]:
        groups = []
        for tag_k, short_lbl in [
            (f"{ds_key}_deberta", "DeB-L\nClean"),
            (f"{ds_key}_deberta_w40", "DeB-L\nWrong40"),
            (f"{ds_key}_qwen", "Qwen3B\nClean"),
            (f"{ds_key}_qwen_w40", "Qwen3B\nWrong40"),
        ]:
            base_k = tag_k.replace("_w40", "")
            reg = "eps00_wrong40" if tag_k.endswith("_w40") else "eps00_real"
            if base_k in hetero_results and hetero_results[base_k]:
                groups.append((short_lbl, hetero_results[base_k]["regimes"][reg]))
        if groups:
            x = np.arange(len(groups))
            w = 0.19
            for mi, (mk, ml) in enumerate(meths):
                vals = [g[1][mk]["mean"] for g in groups]
                sds = [g[1][mk]["sd"] for g in groups]
                ax.bar(x + (mi - 1.5) * w, vals, w, yerr=sds, capsize=2, color=bar_cols[mi], edgecolor="black", hatch=bar_hatches[mi], label=ml)
            ax.set_xticks(x)
            ax.set_xticklabels([g[0] for g in groups], fontsize=8.5)
        ax.set_title(title, fontweight="bold", fontsize=9.8)
        ax.set_ylabel("Macro-F1 (%) [3-Seed Mean ± SD]")
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.11, -0.17), ncol=4, frameon=True, facecolor="white", fontsize=8.2)

    # Panel C: MASSIVE en-US BIO Training-Time vs Inference-Time
    ax = axes[2]
    reg_cols = [("eps00", "Clean"), ("eps30", "ε=30%"), ("err50", "Err50"), ("drop50", "Drop50"), ("perm", "Perm")]
    x = np.arange(len(reg_cols))
    m_styles = [
        ("NoConst", "#888888", ""),
        ("Train_BoundedAdd", "#ff7f0e", "//"),
        ("Train_EntGate", "#d62728", ".."),
        ("Train_CHRG", "#2ca02c", ""),
        ("PostHoc_CHRG_Calib", "#1f77b4", "\\\\"),
    ]
    if grayscale:
        m_styles = [
            ("NoConst", "#dddddd", ""),
            ("Train_BoundedAdd", "#aaaaaa", "//"),
            ("Train_EntGate", "#666666", ".."),
            ("Train_CHRG", "#333333", ""),
            ("PostHoc_CHRG_Calib", "#000000", "\\\\"),
        ]
    tt_map = {r["mode"]: r for r in massive_tt}
    avail = [(m, c, h) for m, c, h in m_styles if m in tt_map]
    bw = 0.80 / max(1, len(avail))
    all_vals = []
    for i, (m, col, ht) in enumerate(avail):
        r = tt_map[m]
        vals = [r[f"{rk}_mean"] for rk, _ in reg_cols]
        sds = [r[f"{rk}_sd"] for rk, _ in reg_cols]
        all_vals.extend(vals)
        ax.bar(x - 0.40 + (i + 0.5) * bw, vals, bw, yerr=sds, capsize=1.8, color=col, edgecolor="black", hatch=ht if grayscale else "", label=m)
    ax.set_xticks(x)
    ax.set_xticklabels([rl for _, rl in reg_cols], fontsize=8.5)
    ax.set_ylabel("MASSIVE en-US Entity-F1 (%)")
    ax.set_title("C. MASSIVE BIO: Training-Time vs. Plug-In", fontweight="bold", fontsize=9.8)
    if all_vals:
        ax.set_ylim(max(0.0, 5.0 * np.floor((min(all_vals) - 6.0) / 5.0)), min(100.0, max(all_vals) + 4.0))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True, facecolor="white", fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    fig.subplots_adjust(left=0.05, right=0.99, top=0.92, bottom=0.27, wspace=0.22)
    stem = "fig6_hetero_llm_and_massive_traintime_gray" if grayscale else "fig6_hetero_llm_and_massive_traintime"
    fig.savefig(fig_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(fig_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p3_dir", type=str, default=str(ROOT / "results" / "phase3"))
    parser.add_argument("--p35_dir", type=str, default=str(ROOT / "results" / "phase35"))
    args = parser.parse_args()

    p3_dir, p35_dir = Path(args.p3_dir), Path(args.p35_dir)
    fig_dir = p35_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    hetero = {}
    pairs = [
        ("goemotions_deberta", "goemotions", "DeBERTa-v3-large", p35_dir / "hetero_deberta_large_goemotions_aux.npz", "goemotions_noconst_s{seed}.npz"),
        ("goemotions_qwen", "goemotions", "Qwen2.5-3B-Instruct (0-shot)", p35_dir / "llm_qwen25_3b_goemotions_aux.npz", "goemotions_noconst_s{seed}.npz"),
        ("wos_deberta", "wos_46985", "DeBERTa-v3-large", p35_dir / "hetero_deberta_large_wos_aux.npz", "wos_roberta_s{seed}.npz"),
        ("wos_qwen", "wos_46985", "Qwen2.5-3B-Instruct (0-shot)", p35_dir / "llm_qwen25_3b_wos_aux.npz", "wos_roberta_s{seed}.npz"),
    ]
    h_rows = []
    for key, ds, lbl, npz_p, pat in pairs:
        res = eval_hetero_pair(ds, lbl, npz_p, p3_dir, pat)
        if res:
            hetero[key] = res
            dg = res["diagnostics_eps00"]
            print(f"\n[{key}] AuxAcc={dg['aux_acc']}% SharedErr={dg['shared_err_pct']}% HC80={dg['hc80_pct']}% | AuxAUC={dg['aux_ent_auc']} FlipAUC Ent={dg['flip_ent_auc']} Calib={dg['flip_cal_auc']}", flush=True)
            for reg in ["eps00_real", "eps30_real", "eps00_drop50", "eps00_wrong40", "eps00_perm"]:
                rr = res["regimes"][reg]
                print(
                    f"  {reg:14s}: No={rr['NoConst']['mean']:5.2f} | Fix={rr['LogBarrier_Fix']['mean']:5.2f} | "
                    f"Ent={rr['EntGate']['mean']:5.2f} | Compat={rr['CHRG_Compat']['mean']:5.2f} | "
                    f"Calib={rr['CHRG_Calib']['mean']:5.2f}±{rr['CHRG_Calib']['sd']:.2f} (p_holm vs Ent={res['boot_calib_vs_ent'][reg]['p_holm']})",
                    flush=True,
                )
                h_rows.append({
                    "key": key, "dataset": ds, "aux_source": lbl, "regime": reg,
                    "aux_acc": dg["aux_acc"], "shared_err_pct": dg["shared_err_pct"], "hc80_pct": dg["hc80_pct"],
                    "flip_ent_auc": dg["flip_ent_auc"], "flip_cal_auc": dg["flip_cal_auc"],
                    **{f"{m}_mean": rr[m]["mean"] for m in rr},
                    **{f"{m}_sd": rr[m]["sd"] for m in rr},
                    "p_holm_vs_ent": res["boot_calib_vs_ent"][reg]["p_holm"],
                })

    massive_tt = aggregate_massive_traintime(p3_dir, p35_dir)
    print("\n=== MASSIVE en-US BIO TRAINING-TIME COMPARISON (3 seeds) ===", flush=True)
    for r in massive_tt:
        print(
            f"  {r['mode']:20s}: eps00={r['eps00_mean']:5.2f}±{r['eps00_sd']:.2f} | eps30={r['eps30_mean']:5.2f}±{r['eps30_sd']:.2f} | "
            f"err50={r['err50_mean']:5.2f} | drop50={r['drop50_mean']:5.2f} | wrong40={r['wrong40_mean']:5.2f} | perm={r['perm_mean']:5.2f}",
            flush=True,
        )

    master = {"hetero_and_llm": hetero, "massive_en_training_time": massive_tt}
    (p35_dir / "phase35_master_summary.json").write_text(json.dumps(master, indent=2), encoding="utf-8")
    write_csv(p35_dir / "phase35_hetero_llm_table.csv", h_rows)
    write_csv(p35_dir / "phase35_massive_traintime_table.csv", massive_tt)

    for gray in (False, True):
        plot_fig6(hetero, massive_tt, fig_dir, grayscale=gray)
    print(f"\n=== Phase 3.5 Evaluation & Figures Complete -> {p35_dir} ===", flush=True)


if __name__ == "__main__":
    main()
