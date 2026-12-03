"""
Unified dataset loaders for Project 2 (kc_error_propagation_nlp):
  1. WOS-46985 (Strict 2-level tree: 7 L1 domains -> 134 global leaf subfields)
  2. GoEmotions (Organic noisy Reddit hierarchy: 7 Ekman -> 28 fine emotions)
  3. MASSIVE en-US & ru-RU (Multilingual many-to-many bipartite: 60 intents <-> 55/54 BIO slot types)

Loading priority (100% compatible with both Local Windows & Google Colab):
  1. Self-contained Parquet files in `<PROJECT_ROOT>/data/` (zero network, instant load)
  2. Local Arrow caches in `<PROJECT_ROOT>/.hf_cache/datasets/`
  3. HuggingFace Hub fallback (if neither local folder exists)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import env_paths  # noqa: F401 - pins HF_HOME cleanly (never C: on Windows)
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DS = ROOT / ".hf_cache" / "datasets"
RESULTS_DIR = ROOT / "results"

SPAN_RE = re.compile(r"\[([a-z0-9_]+)\s*:\s*([^\]]+)\]")


def _find_cached_parquet_splits(predicate):
    from datasets import Dataset

    pq_root = CACHE_DS / "parquet"
    if not pq_root.exists():
        return None
    for cfg_dir in sorted(pq_root.iterdir()):
        if not cfg_dir.is_dir():
            continue
        for train_arrow in sorted(cfg_dir.rglob("parquet-train.arrow")):
            ds_tr = Dataset.from_file(str(train_arrow))
            if predicate(ds_tr):
                ver_dir = train_arrow.parent
                splits = {"train": ds_tr}
                for sp in ("validation", "test"):
                    sp_path = ver_dir / f"parquet-{sp}.arrow"
                    if sp_path.exists():
                        splits[sp] = Dataset.from_file(str(sp_path))
                return splits
    return None


def load_wos46985(split_seed: int = 2026):
    """
    Loads WOS-46985 (46,985 abstracts) using `(label_level_1, label)` -> 7 -> 134 hierarchy.
    NOTE: `label_level_2` is ONLY a within-parent local index (0..52) and MUST NOT be used as leaf ID.
    Uses frozen deterministic 80/10/10 stratified splits (`wos_split_indices_s2026.npz`).
    """
    pq_file = DATA_DIR / "wos46985_train.parquet"
    if pq_file.exists():
        df = pd.read_parquet(pq_file)
        texts = df["input_data"].tolist()
        y_aux = df["label_level_1"].to_numpy(dtype=np.int64)
        y_main = df["label"].to_numpy(dtype=np.int64)
    else:
        splits = _find_cached_parquet_splits(
            lambda ds: "label_level_1" in ds.column_names and "label" in ds.column_names and len(ds) == 46985
        )
        if splits is None:
            raise FileNotFoundError(
                "WOS-46985 not found in data/wos46985_train.parquet or .hf_cache/datasets/parquet"
            )
        ds = splits["train"]
        texts = list(ds["input_data"])
        y_aux = np.asarray(ds["label_level_1"], dtype=np.int64)
        y_main = np.asarray(ds["label"], dtype=np.int64)

    # Verify 7 -> 134 hierarchy structure (131/134 strict single-parent leaves, 3 interdisciplinary leaves)
    parents_per_leaf: Dict[int, set] = {}
    for a, m in zip(y_aux.tolist(), y_main.tolist()):
        parents_per_leaf.setdefault(m, set()).add(a)
    assert len(set(y_aux.tolist())) == 7, f"Expected 7 L1 classes, got {len(set(y_aux.tolist()))}"
    assert len(set(y_main.tolist())) == 134, f"Expected 134 global leaf classes, got {len(set(y_main.tolist()))}"
    strict_leaves = sum(len(v) == 1 for v in parents_per_leaf.values())
    assert strict_leaves >= 130, f"Unexpectedly few strict-tree leaves in WOS: {strict_leaves}"

    # Look for frozen split indices in data/ first, then results/
    split_candidates = [
        DATA_DIR / f"wos_split_indices_s{split_seed}.npz",
        RESULTS_DIR / f"wos_split_indices_s{split_seed}.npz",
    ]
    found_split = next((p for p in split_candidates if p.exists()), None)
    if found_split is not None:
        sp_npz = np.load(found_split)
        tr_idx, va_idx, te_idx = sp_npz["tr_idx"], sp_npz["va_idx"], sp_npz["te_idx"]
    else:
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=split_seed)
        tr_idx, tmp_idx = next(sss1.split(np.zeros(len(y_main)), y_main))
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=split_seed + 1)
        va_rel, te_rel = next(sss2.split(np.zeros(len(tmp_idx)), y_main[tmp_idx]))
        va_idx, te_idx = tmp_idx[va_rel], tmp_idx[te_rel]
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(RESULTS_DIR / f"wos_split_indices_s{split_seed}.npz", tr_idx=tr_idx, va_idx=va_idx, te_idx=te_idx)

    tr_x = [texts[i] for i in tr_idx]
    va_x = [texts[i] for i in va_idx]
    te_x = [texts[i] for i in te_idx]
    tr_ya, tr_ym = y_aux[tr_idx], y_main[tr_idx]
    va_ya, va_ym = y_aux[va_idx], y_main[va_idx]
    te_ya, te_ym = y_aux[te_idx], y_main[te_idx]

    # Empirical P(leaf_j | L1_i) strictly from train split
    M_clean = np.zeros((7, 134), dtype=np.float64)
    for a, m in zip(tr_ya.tolist(), tr_ym.tolist()):
        M_clean[a, m] += 1.0
    M_clean = M_clean / np.clip(M_clean.sum(axis=1, keepdims=True), 1e-8, None)

    return (tr_x, tr_ya, tr_ym), (va_x, va_ya, va_ym), (te_x, te_ya, te_ym), M_clean


def load_goemotions():
    """
    Loads GoEmotions simplified single-label splits (36,308 / 4,548 / 4,590).
    7 Ekman (aux) -> 28 Fine Emotions (main).
    """
    EKMAN_MAP = {
        "anger": ["anger", "annoyance", "disapproval"],
        "disgust": ["disgust"],
        "fear": ["fear", "nervousness"],
        "joy": ["joy", "amusement", "approval", "excitement", "gratitude", "love", "optimism", "relief", "pride", "admiration", "desire", "caring"],
        "sadness": ["sadness", "disappointment", "embarrassment", "grief", "remorse"],
        "surprise": ["surprise", "realization", "confusion", "curiosity"],
        "neutral": ["neutral"],
    }
    ek_names = list(EKMAN_MAP.keys())

    if (DATA_DIR / "goemotions_train.parquet").exists() and (DATA_DIR / "goemotions_meta.json").exists():
        meta = json.loads((DATA_DIR / "goemotions_meta.json").read_text(encoding="utf-8"))
        fine_names = meta["fine_names"]
        fine_to_ek = {fine_names.index(fn): ei for ei, ek in enumerate(ek_names) for fn in EKMAN_MAP[ek]}

        def extract_df(sp_name: str):
            df = pd.read_parquet(DATA_DIR / f"goemotions_{sp_name}.parquet")
            texts, y_ek, y_fn = [], [], []
            for txt, labs in zip(df["text"].tolist(), df["labels"].tolist()):
                if len(labs) == 1:
                    fn = int(labs[0])
                    texts.append(txt)
                    y_fn.append(fn)
                    y_ek.append(fine_to_ek[fn])
            return texts, np.array(y_ek, dtype=np.int64), np.array(y_fn, dtype=np.int64)

        tr_x, tr_ye, tr_yf = extract_df("train")
        va_x, va_ye, va_yf = extract_df("validation")
        te_x, te_ye, te_yf = extract_df("test")
    else:
        from datasets import Dataset, load_dataset

        ge_root = CACHE_DS / "google-research-datasets___go_emotions" / "simplified"
        tr_arrows = list(ge_root.rglob("go_emotions-train.arrow")) if ge_root.exists() else []
        if tr_arrows:
            ver_dir = tr_arrows[0].parent
            ge = {
                "train": Dataset.from_file(str(ver_dir / "go_emotions-train.arrow")),
                "validation": Dataset.from_file(str(ver_dir / "go_emotions-validation.arrow")),
                "test": Dataset.from_file(str(ver_dir / "go_emotions-test.arrow")),
            }
        else:
            ge = load_dataset("google-research-datasets/go_emotions", "simplified")
        fine_names = ge["train"].features["labels"].feature.names
        fine_to_ek = {fine_names.index(fn): ei for ei, ek in enumerate(ek_names) for fn in EKMAN_MAP[ek]}

        def extract_single(sp):
            texts, y_ek, y_fn = [], [], []
            for row in sp:
                if len(row["labels"]) == 1:
                    fn = int(row["labels"][0])
                    texts.append(row["text"])
                    y_fn.append(fn)
                    y_ek.append(fine_to_ek[fn])
            return texts, np.array(y_ek, dtype=np.int64), np.array(y_fn, dtype=np.int64)

        tr_x, tr_ye, tr_yf = extract_single(ge["train"])
        va_x, va_ye, va_yf = extract_single(ge["validation"])
        te_x, te_ye, te_yf = extract_single(ge["test"])

    M_ef = np.zeros((len(ek_names), len(fine_names)), dtype=np.float64)
    for e, f in zip(tr_ye, tr_yf):
        M_ef[e, f] += 1.0
    M_ef = M_ef / np.clip(M_ef.sum(axis=1, keepdims=True), 1e-8, None)
    return (tr_x, tr_ye, tr_yf), (va_x, va_ye, va_yf), (te_x, te_ye, te_yf), M_ef, ek_names, fine_names


def parse_massive_annot_utt(annot_utt: str) -> Tuple[List[str], List[str]]:
    """
    Parses MASSIVE `annot_utt` into exact aligned word tokens and word-level BIO tags.
    """
    words: List[str] = []
    tags: List[str] = []
    pos = 0
    for m in SPAN_RE.finditer(annot_utt):
        prefix = annot_utt[pos:m.start()].strip()
        if prefix:
            for w in prefix.split():
                words.append(w)
                tags.append("O")
        slot_type = m.group(1).strip()
        span_val = m.group(2).strip()
        span_words = span_val.split()
        for idx, w in enumerate(span_words):
            words.append(w)
            tags.append(f"B-{slot_type}" if idx == 0 else f"I-{slot_type}")
        pos = m.end()
    suffix = annot_utt[pos:].strip()
    if suffix:
        for w in suffix.split():
            words.append(w)
            tags.append("O")
    return words, tags


def load_massive_bio(locale: str = "en-US"):
    """
    Loads MASSIVE (`en-US` or `ru-RU`) with exact word-level BIO slot annotations.
    Reads from `data/massive_{loc}_*.parquet` first, falling back to `.hf_cache`.
    """
    loc_tag = locale.lower().replace("-", "_")
    pq_tr = DATA_DIR / f"massive_{loc_tag}_train.parquet"
    if pq_tr.exists():
        tr_df = pd.read_parquet(pq_tr)
        va_df = pd.read_parquet(DATA_DIR / f"massive_{loc_tag}_validation.parquet")
        te_df = pd.read_parquet(DATA_DIR / f"massive_{loc_tag}_test.parquet")
        tr_intents, tr_annots = tr_df["intent"].tolist(), tr_df["annot_utt"].tolist()
        va_intents, va_annots = va_df["intent"].tolist(), va_df["annot_utt"].tolist()
        te_intents, te_annots = te_df["intent"].tolist(), te_df["annot_utt"].tolist()
    else:
        splits = _find_cached_parquet_splits(
            lambda ds: "locale" in ds.column_names and len(ds) > 0 and ds[0]["locale"] == locale
        )
        if splits is None:
            from datasets import load_dataset
            from huggingface_hub import HfApi
            api = HfApi()
            repo_files = api.list_repo_files("AmazonScience/massive", repo_type="dataset", revision="refs/convert/parquet")
            data_files = {}
            for sp in ["train", "validation", "test"]:
                matches = [f"hf://datasets/AmazonScience/massive@refs/convert/parquet/{f}" for f in repo_files if f.startswith(f"{locale}/{sp}/") and f.endswith(".parquet")]
                if not matches:
                    matches = [f"hf://datasets/AmazonScience/massive@refs/convert/parquet/{f}" for f in repo_files if locale in f and sp in f and f.endswith(".parquet")]
                data_files[sp] = matches
            ds_hf = load_dataset("parquet", data_files=data_files)
            splits = {"train": ds_hf["train"], "validation": ds_hf["validation"], "test": ds_hf["test"]}
        tr, va, te = splits["train"], splits["validation"], splits["test"]
        tr_intents, tr_annots = list(tr["intent"]), list(tr["annot_utt"])
        va_intents, va_annots = list(va["intent"]), list(va["annot_utt"])
        te_intents, te_annots = list(te["intent"]), list(te["annot_utt"])

    intents = sorted(set(tr_intents))
    i2id = {x: i for i, x in enumerate(intents)}

    slot_set = set()
    for u in tr_annots:
        for m in SPAN_RE.finditer(u):
            slot_set.add(m.group(1).strip())
    slots = sorted(slot_set)
    s2id = {s: i for i, s in enumerate(slots)}

    bio_tags = ["O"]
    for s in slots:
        bio_tags.append(f"B-{s}")
        bio_tags.append(f"I-{s}")
    b2id = {t: i for i, t in enumerate(bio_tags)}

    def encode_split(int_list, annot_list):
        words_all: List[List[str]] = []
        y_int = np.array([i2id[x] for x in int_list], dtype=np.int64)
        y_bio: List[List[int]] = []
        y_pres = np.zeros((len(int_list), len(slots)), dtype=np.int64)
        for r, u in enumerate(annot_list):
            ws, ts = parse_massive_annot_utt(u)
            if not ws:
                ws, ts = ["<empty>"], ["O"]
            words_all.append(ws)
            bids = []
            for t in ts:
                if t in b2id:
                    bids.append(b2id[t])
                    if t.startswith("B-"):
                        s_name = t[2:]
                        if s_name in s2id:
                            y_pres[r, s2id[s_name]] = 1
                else:
                    bids.append(0)
            y_bio.append(bids)
        return words_all, y_int, y_bio, y_pres

    tr_pack = encode_split(tr_intents, tr_annots)
    va_pack = encode_split(va_intents, va_annots)
    te_pack = encode_split(te_intents, te_annots)

    M_is = np.zeros((len(intents), len(slots)), dtype=np.float64)
    tr_yi, tr_yp = tr_pack[1], tr_pack[3]
    for i in range(len(intents)):
        idx = (tr_yi == i)
        if idx.sum() > 0:
            M_is[i] = tr_yp[idx].mean(axis=0)

    return tr_pack, va_pack, te_pack, M_is, intents, slots, bio_tags
