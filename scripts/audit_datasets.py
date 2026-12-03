"""
Phase-1 Dataset Accessibility & Label-Graph Topology Audit for Project 2:
  1. GoEmotions (ACL 2020): 28 fine emotions <-> 7 Ekman & 4 Sentiment
  2. MASSIVE (ACL 2023): EN (en-US) & RU (ru-RU) 60 Intents <-> 55 Slot Types (+ 18 Scenarios)
  3. WOS-46985 (Web of Science): 7 Domains -> 134 Subfields (strict tree control)

Uses modern Parquet-native HuggingFace loading (compatible with `datasets>=4.0`, no legacy scripts).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download

OUT_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)
summary = {}

# ============================================================================
# 1. GoEmotions (simplified: 28 fine classes -> 7 Ekman & 4 Sentiment)
# ============================================================================
print("=== [1/3] Auditing GoEmotions (google-research-datasets/go_emotions) ===")
ge = load_dataset("google-research-datasets/go_emotions", "simplified")
label_names = ge["train"].features["labels"].feature.names
EKMAN_MAP = {
    "anger": ["anger", "annoyance", "disapproval"],
    "disgust": ["disgust"],
    "fear": ["fear", "nervousness"],
    "joy": ["joy", "amusement", "approval", "excitement", "gratitude", "love", "optimism", "relief", "pride", "admiration", "desire", "caring"],
    "sadness": ["sadness", "disappointment", "embarrassment", "grief", "remorse"],
    "surprise": ["surprise", "realization", "confusion", "curiosity"],
    "neutral": ["neutral"],
}
SENT_MAP = {
    "positive": ["amusement", "excitement", "joy", "love", "desire", "optimism", "caring", "pride", "admiration", "gratitude", "relief", "approval"],
    "negative": ["fear", "nervousness", "remorse", "embarrassment", "disappointment", "sadness", "grief", "disgust", "anger", "annoyance", "disapproval"],
    "ambiguous": ["realization", "surprise", "curiosity", "confusion"],
    "neutral": ["neutral"],
}
tr_labs = ge["train"]["labels"]
ekman_names = list(EKMAN_MAP.keys())
fine_to_ek = {label_names.index(fn): ei for ei, ek in enumerate(ekman_names) for fn in EKMAN_MAP[ek]}
summary["go_emotions"] = {
    "status": "OK",
    "splits": {k: len(ge[k]) for k in ge.keys()},
    "num_fine_labels": len(label_names),
    "num_ekman": len(ekman_names),
    "num_sentiment": len(SENT_MAP),
    "train_multilabel_rate": round(float(np.mean([len(x) > 1 for x in tr_labs])), 4),
    "train_single_label_count": int(sum(len(x) == 1 for x in tr_labs)),
    "train_cross_ekman_cooccur_rate": round(float(np.mean([len({fine_to_ek[i] for i in x}) > 1 for x in tr_labs])), 4),
    "ekman_to_fine_edges": 28,
}
print("  OK:", summary["go_emotions"])

# ============================================================================
# 2. MASSIVE (AmazonScience/massive via Parquet branch `refs/convert/parquet`)
# ============================================================================
print("\n=== [2/3] Auditing MASSIVE (AmazonScience/massive, en-US & ru-RU via Parquet) ===")
SLOT_RE = re.compile(r"\[([a-z0-9_]+)\s*:")
api = HfApi()

def load_parquet_subset(repo_id: str, config_name: str):
    files = api.list_repo_files(repo_id, repo_type="dataset", revision="refs/convert/parquet")
    data_files = {}
    for f in files:
        if f.startswith(f"{config_name}/") and f.endswith(".parquet"):
            parts = f.split("/")
            split = parts[1]
            data_files.setdefault(split, []).append(
                f"https://huggingface.co/datasets/{repo_id}/resolve/refs%2Fconvert%2Fparquet/{f}"
            )
    if not data_files:
        raise RuntimeError(f"No parquet files found for {repo_id}/{config_name}")
    return load_dataset("parquet", data_files=data_files)

for loc in ["en-US", "ru-RU"]:
    try:
        ds = load_parquet_subset("AmazonScience/massive", loc)
        splits = {k: len(ds[k]) for k in ds.keys()}
        tr = ds["train"]
        scen_per_intent = {}
        slot_vocab = set()
        intent_vocab = set()
        scen_vocab = set()
        intent_slot_counts = Counter()
        utts_with_slots = 0
        for row in tr:
            iv = row["intent"]
            sv = row["scenario"]
            intent_vocab.add(iv)
            scen_vocab.add(sv)
            scen_per_intent.setdefault(iv, set()).add(sv)
            slots = SLOT_RE.findall(row["annot_utt"])
            if slots:
                utts_with_slots += 1
            for sl in set(slots):
                slot_vocab.add(sl)
                intent_slot_counts[(iv, sl)] += 1
        intent_list = sorted(intent_vocab)
        intent_to_id = {x: i for i, x in enumerate(intent_list)}
        slot_list = sorted(slot_vocab)
        slot_to_id = {s: i for i, s in enumerate(slot_list)}
        C_is = np.zeros((len(intent_list), len(slot_list)), dtype=np.float64)
        for (iv, sl), cnt in intent_slot_counts.items():
            C_is[intent_to_id[iv], slot_to_id[sl]] = cnt
        V_is = (C_is > 0).astype(int)
        intents_per_slot = V_is.sum(axis=0)
        slots_per_intent = V_is.sum(axis=1)
        te_edges_total, te_edges_unseen = 0, 0
        for row in ds["test"]:
            iv = row["intent"]
            for sl in set(SLOT_RE.findall(row["annot_utt"])):
                te_edges_total += 1
                if iv not in intent_to_id or sl not in slot_to_id or V_is[intent_to_id[iv], slot_to_id[sl]] == 0:
                    te_edges_unseen += 1
        summary[f"massive_{loc}"] = {
            "status": "OK",
            "splits": splits,
            "num_scenarios": len(scen_vocab),
            "num_intents": len(intent_list),
            "num_slots_train": len(slot_list),
            "is_scenario_intent_strict_tree": all(len(v) == 1 for v in scen_per_intent.values()),
            "train_utt_with_slots_rate": round(utts_with_slots / len(tr), 4),
            "intent_slot_edges_train": int(V_is.sum()),
            "matrix_density": round(float(V_is.mean()), 4),
            "avg_slots_per_intent": round(float(slots_per_intent.mean()), 2),
            "avg_intents_per_slot": round(float(intents_per_slot.mean()), 2),
            "slots_shared_across_multiple_intents_pct": round(100.0 * float(np.mean(intents_per_slot > 1)), 1),
            "test_natural_missing_edge_rate_pct": round(100.0 * te_edges_unseen / max(1, te_edges_total), 2),
        }
        print(f"  OK ({loc}):", summary[f"massive_{loc}"])
    except Exception as e:
        summary[f"massive_{loc}"] = {"status": f"ERROR: {e}"}
        print(f"  ERR ({loc}):", e)

# ============================================================================
# 3. WOS-46985 (HDLTex/web_of_science via Parquet branch `refs/convert/parquet`)
# ============================================================================
print("\n=== [3/3] Auditing WOS-46985 (HDLTex/web_of_science via Parquet) ===")
try:
    ds = load_parquet_subset("HDLTex/web_of_science", "WOS46985")
    splits = {k: len(ds[k]) for k in ds.keys()}
    tr = ds["train"]
    cols = tr.column_names
    p_per_c = {}
    for a, b in zip(tr["label_level_1"], tr["label_level_2"]):
        p_per_c.setdefault(b, set()).add(a)
    summary["wos_46985"] = {
        "status": "OK",
        "splits": splits,
        "columns": cols,
        "num_l1": len(set(tr["label_level_1"])),
        "num_l2": len(set(tr["label_level_2"])),
        "is_strict_tree": all(len(v) == 1 for v in p_per_c.values()),
        "avg_children_per_l1": round(len(set(tr["label_level_2"])) / len(set(tr["label_level_1"])), 2),
    }
    print("  OK:", summary["wos_46985"])
except Exception as e:
    summary["wos_46985"] = {"status": f"ERROR: {e}"}
    print("  ERR:", e)

out_p = OUT_DIR / "phase1_dataset_topology_audit.json"
out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nSaved audit to {out_p}")
