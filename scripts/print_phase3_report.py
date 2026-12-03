"""Prints the complete Phase 3 3-seed numerical audit from results/phase3/phase3_master_summary.json."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P3 = ROOT / "results" / "phase3"


def main():
    d = json.loads((P3 / "phase3_master_summary.json").read_text(encoding="utf-8"))
    for ds in ["wos_46985", "goemotions", "massive_en_bio", "massive_ru_bio"]:
        sub = d[ds]
        print("=" * 100)
        print(f"DATASET: {ds} (n_seeds={sub['n_seeds']})")
        for eps in ["eps_00", "eps_30"]:
            r = sub["reliability"][eps]
            print(
                f"  [{eps}] AuxAcc={r['aux_acc']}±{r['aux_acc_sd']} | MainF1={r['main_f1']}±{r['main_f1_sd']} | "
                f"HC80={r['hc80']}% | AuxEntAUC={r['auroc_aux_ent']} | "
                f"FlipAUC Ent={r['auroc_flip_ent']} Cmp={r['auroc_flip_cmp']} Calib={r['auroc_flip_cal']}"
            )
        print("  Zero-crossing aux_err%:")
        print("    eps_00:", sub["phase_boundary_zero_crossing_aux_err_pct"]["eps_00"])
        print("    eps_30:", sub["phase_boundary_zero_crossing_aux_err_pct"]["eps_30"])
        print("  Key Regimes (3-seed Mean ± SD):")
        for rk in ["eps00_real", "eps00_err30", "eps00_err50", "eps00_drop50", "eps00_noise50", "eps00_wrong40", "eps00_perm", "eps30_real", "eps30_wrong40"]:
            row = sub["key_regimes"][rk]
            cols = ["NoConst", "HardMask", "BoundedAdd", "LogBarrier_Fix", "EntGate", "CHRG_Compat", "CHRG_TokCompat", "CHRG_Calib", "Oracle_g*"]
            ms = [f"{m}={row[m]['mean']:.2f}±{row[m]['sd']:.2f}" for m in cols if m in row]
            print(f"    {rk:14s}: " + " | ".join(ms))
        print("  Paired Bootstrap (CHRG_Calib vs EntGate):")
        for bk, bv in sub["paired_bootstrap_calib_vs_ent"].items():
            print(f"    {bk:14s}: diff={bv['mean_diff']:+.3f} [{bv['ci_lo']:+.3f}, {bv['ci_hi']:+.3f}] p_holm={bv['p_holm']}")

    print("=" * 100)
    print("GOEMOTIONS TRAINING-TIME COMPARISON (3 seeds):")
    for r in d["goemotions_training_time_comparison"]:
        print(
            f"  {r['mode']:20s}: eps00={r['eps_00_mean']:5.2f}±{r['eps_00_sd']:.2f} | "
            f"eps30={r['eps_30_mean']:5.2f}±{r['eps_30_sd']:.2f} | "
            f"ora0={r['eps00_oracle_0_mean']:5.2f} | err50={r['eps00_err_50_mean']:5.2f} | "
            f"drop50={r['eps00_drop_50_mean']:5.2f} | wrong40={r['eps00_wrong_rows_40_mean']:5.2f} | "
            f"perm={r['eps00_permuted_M_mean']:5.2f}"
        )


if __name__ == "__main__":
    main()
