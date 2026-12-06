"""Paired-seed (seed = s + k*100) post-hoc BoundedAdd audit for Table 6 +
Scaled / Row-Max BoundedAdd sensitivity check (Asymmetric WOS & External Priors).
Saves permanent provenance JSON -> results/phase56/phase56_bndadd_audit.json.
"""
import json
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(r"E:\Desktop\kc_error_propagation_nlp")
sys.path.insert(0, str(ROOT / "src"))
from noise_and_graph import corrupt_knowledge_matrix

OUT_JSON = ROOT / "results" / "phase56" / "phase56_bndadd_audit.json"


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def mf1(y, logits):
    return 100.0 * f1_score(y, logits.argmax(axis=-1), average="macro", zero_division=0)


def macc(y, logits):
    return 100.0 * float(np.mean(logits.argmax(axis=-1) == y))


def get_za(e, eps_str):
    for k in [f"te_eps_{eps_str}_za", f"te_z_aux_{eps_str}", f"test_za_{eps_str}", f"te_za_{eps_str}"]:
        if k in e:
            return e[k]
    raise KeyError(f"No za key for {eps_str} in {list(e.keys())}")


def row_max_norm(M):
    rm = M.max(axis=1, keepdims=True)
    return np.where(rm > 0, M / np.maximum(rm, 1e-12), 0.0)


def eval_pair(base_pat, ext_pat, is_seeded_ext=False, asym=False, alpha=1.25, use_mrel=False):
    m0_list, m30_list, mw_list, acc0_list = [], [], [], []
    for s in [42, 43, 44]:
        b = np.load(ROOT / base_pat.format(s=s))
        e = np.load(ROOT / (ext_pat.format(s=s) if is_seeded_ext else ext_pat))
        M = b["M_clean"]
        M_use = row_max_norm(M) if use_mrel else M
        y = b["y_test_main"]
        z0_0 = b["te_eps_00_zm"]
        z0_30 = b["te_eps_30_zm"]
        pi0 = softmax(get_za(e, "00"))
        pi30 = softmax(get_za(e, "30"))
        if not asym:
            z_c = z0_0 + alpha * (pi0 @ M_use)
            z_n = z0_30 + alpha * (pi30 @ M_use)
            m0_list.append(mf1(y, z_c))
            acc0_list.append(macc(y, z_c))
            m30_list.append(mf1(y, z_n))
            w_scores = []
            for k in range(10):
                Mw, _ = corrupt_knowledge_matrix(M, "wrong_rows", 0.40, seed=s + k * 100, row_normalize=True)
                Mw_use = row_max_norm(Mw) if use_mrel else Mw
                w_scores.append(mf1(y, z0_0 + alpha * (pi0 @ Mw_use)))
            mw_list.append(float(np.mean(w_scores)))
        else:
            z_c = z0_30 + alpha * (pi0 @ M_use)
            m0_list.append(mf1(y, z_c))
            acc0_list.append(macc(y, z_c))
            w_scores = []
            for k in range(10):
                Mw, _ = corrupt_knowledge_matrix(M, "wrong_rows", 0.40, seed=s + k * 100, row_normalize=True)
                Mw_use = row_max_norm(Mw) if use_mrel else Mw
                w_scores.append(mf1(y, z0_30 + alpha * (pi0 @ Mw_use)))
            mw_list.append(float(np.mean(w_scores)))
    out = {
        "clean_f1": {"mean": float(np.mean(m0_list)), "sd": float(np.std(m0_list, ddof=1)), "seeds": m0_list},
        "clean_acc": {"mean": float(np.mean(acc0_list)), "sd": float(np.std(acc0_list, ddof=1))},
        "wr40_f1": {"mean": float(np.mean(mw_list)), "sd": float(np.std(mw_list, ddof=1)), "seeds": mw_list},
    }
    if not asym:
        out["eps30_f1"] = {"mean": float(np.mean(m30_list)), "sd": float(np.std(m30_list, ddof=1)), "seeds": m30_list}
    return out


def main():
    pairs = [
        ("GoE_DeBL", "results/phase3/goemotions_noconst_s{s}.npz", "results/phase5/hetero_deberta_large_goemotions_s{s}_aux.npz", True, False),
        ("WOS_DeBL", "results/phase3/wos_roberta_s{s}.npz", "results/phase5/hetero_deberta_large_wos_s{s}_aux.npz", True, False),
        ("GoE_Qwen14B", "results/phase3/goemotions_noconst_s{s}.npz", "results/phase55/llm_qwen25_14b_7shot_goemotions_aux.npz", False, False),
        ("WOS_Qwen14B", "results/phase3/wos_roberta_s{s}.npz", "results/phase55/llm_qwen25_14b_7shot_wos_aux.npz", False, False),
        ("GoE_Qwen7B_BF16", "results/phase3/goemotions_noconst_s{s}.npz", "results/phase5/llm_qwen25_7b_7shot_goemotions_aux.npz", False, False),
        ("WOS_Qwen7B_BF16", "results/phase3/wos_roberta_s{s}.npz", "results/phase5/llm_qwen25_7b_7shot_wos_aux.npz", False, False),
        ("GoE_Qwen7B_NF4", "results/phase3/goemotions_noconst_s{s}.npz", "results/phase57/llm_qwen25_7b_nf4_7shot_goemotions_aux.npz", False, False),
        ("WOS_Qwen7B_NF4", "results/phase3/wos_roberta_s{s}.npz", "results/phase57/llm_qwen25_7b_nf4_7shot_wos_aux.npz", False, False),
        ("GoE_Qwen3B", "results/phase3/goemotions_noconst_s{s}.npz", "results/phase35/llm_qwen25_3b_goemotions_aux.npz", False, False),
        ("WOS_Qwen3B", "results/phase3/wos_roberta_s{s}.npz", "results/phase35/llm_qwen25_3b_wos_aux.npz", False, False),
        ("Asym_WOS_DeBL", "results/phase3/wos_roberta_s{s}.npz", "results/phase5/hetero_deberta_large_wos_s{s}_aux.npz", True, True),
        ("Asym_GoE_DeBL", "results/phase3/goemotions_noconst_s{s}.npz", "results/phase5/hetero_deberta_large_goemotions_s{s}_aux.npz", True, True),
    ]

    paired_table6 = {}
    print("=== 1. PAIRED-SEED (seed=s+k*100) TABLE 6 BndAdd (alpha=1.25, raw M) ===")
    for name, bp, ep, is_s, asym in pairs:
        res = eval_pair(bp, ep, is_s, asym, alpha=1.25, use_mrel=False)
        paired_table6[name] = res
        if not asym:
            print(f"  {name:16s}: eps00={res['clean_f1']['mean']:.2f}±{res['clean_f1']['sd']:.2f} | eps30={res['eps30_f1']['mean']:.2f}±{res['eps30_f1']['sd']:.2f} | Wr40={res['wr40_f1']['mean']:.2f}±{res['wr40_f1']['sd']:.2f}")
        else:
            print(f"  {name:16s}: CleanKB={res['clean_f1']['mean']:.2f}±{res['clean_f1']['sd']:.2f} (Acc {res['clean_acc']['mean']:.2f}) | Wr40={res['wr40_f1']['mean']:.2f}±{res['wr40_f1']['sd']:.2f}")

    print("\n=== 2. SCALED / ROW-MAX BndAdd SENSITIVITY ON ASYM WOS & WOS Q14B ===")
    scaled_sweep = {}
    for target_name, bp, ep, is_s, asym in [
        ("Asym_WOS_DeBL", "results/phase3/wos_roberta_s{s}.npz", "results/phase5/hetero_deberta_large_wos_s{s}_aux.npz", True, True),
        ("WOS_DeBL", "results/phase3/wos_roberta_s{s}.npz", "results/phase5/hetero_deberta_large_wos_s{s}_aux.npz", True, False),
        ("WOS_Qwen14B", "results/phase3/wos_roberta_s{s}.npz", "results/phase55/llm_qwen25_14b_7shot_wos_aux.npz", False, False),
    ]:
        scaled_sweep[target_name] = {}
        print(f"  --- {target_name} ---")
        for use_mrel, tag, alphas in [(False, "rawM", [1.25, 3.0, 5.0, 10.0]), (True, "Mrel", [1.25, 2.0, 3.0, 5.0])]:
            for a in alphas:
                key = f"{tag}_a{a}"
                res = eval_pair(bp, ep, is_s, asym, alpha=a, use_mrel=use_mrel)
                scaled_sweep[target_name][key] = res
                print(f"    {key:10s}: Clean={res['clean_f1']['mean']:.2f}±{res['clean_f1']['sd']:.2f} (Acc {res['clean_acc']['mean']:.2f}) | Wr40={res['wr40_f1']['mean']:.2f}±{res['wr40_f1']['sd']:.2f}")

    # 3. Also inspect superseded Phase 3.5 BIO Train_CHRG summary
    p35 = json.load(open(ROOT / "results/phase35/phase35_master_summary.json", encoding="utf-8"))
    bio_legacy = p35.get("b2_massive_en_bio_traintime", {})
    print("\n=== 3. LEGACY 3-SEED BIO Train_CHRG (phase35) ===")
    if "Train_CHRG" in bio_legacy:
        print("  Train_CHRG:", bio_legacy["Train_CHRG"])
    else:
        print("  keys in b2:", list(bio_legacy.keys()))

    OUT_JSON.write_text(json.dumps({
        "kb_seed_rule": "seed = s + k * 100 (exact match to run_phase56_cpu_reconcile.py)",
        "paired_table6_bndadd_alpha125": paired_table6,
        "scaled_bndadd_sensitivity": scaled_sweep,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
