import json
from pathlib import Path

d = json.loads((Path(__file__).resolve().parent.parent / "results" / "phase2_mvp_causal_results.json").read_text(encoding="utf-8"))

for ds_name, ds_val in d.items():
    print("=" * 95)
    print(f"DATASET: {ds_name}")
    print("=" * 95)
    for eps_tag in ["eps_00", "eps_30"]:
        sub = ds_val[eps_tag]
        print(f"\n--- {eps_tag} ---")
        if "pool_stats" in sub:
            print("  Pool:", sub["pool_stats"])
            print("  Rel:", sub["reliability_audit"])
        else:
            print("  Stats:", sub["summary_stats"])
        print("  [Aux Error Sweep]")
        for k, v in sub["aux_error_sweep"].items():
            print(f"    {k:10s}: " + " | ".join(f"{m}={val:5.2f}" for m, val in v.items()))
        print("  [KB Quality Sweep]")
        for k, v in sub["kb_quality_sweep"].items():
            print(f"    {k:14s}: " + " | ".join(f"{m}={val:5.2f}" for m, val in v.items()))
