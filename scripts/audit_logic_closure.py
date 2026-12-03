"""Quick diagnostic audit of Pareto frontier (Oracle gain vs Worst-case safety) and CHRG_Calib weights."""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

P3 = Path(__file__).resolve().parent.parent / "results" / "phase3"
master = json.loads((P3 / "phase3_master_summary.json").read_text(encoding="utf-8"))
df_aux = pd.read_csv(P3 / "phase3_2d_aux_grid.csv")

print("=== 1. GAIN-VS-SAFETY PARETO CHECK (eps=0% and eps=30%) ===")
for ds in ["wos_46985", "goemotions", "massive_en_bio", "massive_ru_bio"]:
    print(f"\n[{ds}]")
    kr = master[ds]["key_regimes"]
    for eps in [0, 30]:
        sub = df_aux[(df_aux["dataset"] == ds) & (df_aux["eps_pct"] == eps)]
        ora = sub[sub["aux_err_pct"] == 0].set_index("method")["delta_vs_noconst"].to_dict()
        e20 = sub[sub["aux_err_pct"] == 20].set_index("method")["delta_vs_noconst"].to_dict()
        e50 = sub[sub["aux_err_pct"] == 50].set_index("method")["delta_vs_noconst"].to_dict()
        e100 = sub[sub["aux_err_pct"] == 100].set_index("method")["delta_vs_noconst"].to_dict()
        print(f"  eps={eps:02d}%:")
        for m in ["HardMask", "BoundedAdd", "LogBarrier_Fix", "EntGate", "CHRG_Compat", "CHRG_Calib", "Oracle_g*"]:
            if m in ora:
                w40 = kr[f"eps{eps:02d}_wrong40"][m]["mean"] - kr[f"eps{eps:02d}_wrong40"]["NoConst"]["mean"]
                print(f"    {m:15s}: ora0={ora[m]:+6.2f} | err20={e20[m]:+6.2f} | err50={e50[m]:+6.2f} | err100={e100[m]:+6.2f} | wrong40={w40:+6.2f}")

print("\n=== 2. LEARNED CHRG_CALIB WEIGHTS (seed 42 / 43 / 44) ===")
for ds in ["wos_46985", "goemotions", "massive_en_bio", "massive_ru_bio"]:
    print(f"\n[{ds}]")
    for s, info in master[ds]["calib_coefs"].items():
        print(f"  {s} (n_flips={info['n_val_flips']}, pos={info['val_helpful_rate']}): bias={info['bias']:+.3f} | {info['weights']}")
