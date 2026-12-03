"""
Deterministic Multilingual Text Noise Injector & Knowledge Matrix Corruption Engine
for Causal Error Propagation Experiments.
"""

from __future__ import annotations

import numpy as np

QWERTY_ADJ = {
    "a": "qwsz", "b": "vghn", "c": "xdfv", "d": "erfcxs", "e": "wsdr",
    "f": "rtgvcd", "g": "tyhbvf", "h": "yujnbg", "i": "ujko", "j": "uikmnh",
    "k": "iolmj", "l": "opk", "m": "njk", "n": "bhjm", "o": "iklp",
    "p": "ol", "q": "wa", "r": "edft", "s": "wedxza", "t": "rfgy",
    "u": "yhji", "v": "cfgb", "w": "qase", "x": "zsdc", "y": "tghu", "z": "asx",
}

JCUKEN_ADJ = {
    "а": "фвып", "б": "итью", "в": "цыфа", "г": "ншро", "д": "лжэщ",
    "е": "кнгп", "ж": "дзэ", "з": "хщж", "и": "мтбь", "й": "цф",
    "к": "уеа", "л": "оджб", "м": "си", "н": "егпр", "о": "рлгд",
    "п": "аро", "р": "пог", "с": "чмяв", "т": "иьб", "у": "цкв",
    "ф": "йыа", "х": "зъ", "ц": "йувы", "ч": "яс", "ш": "гщл",
    "щ": "шзд", "ы": "фва", "ь": "тб", "э": "жд", "ю": "б.", "я": "фчс",
}


class TextNoiseInjector:
    """Deterministic character/keyboard + token-drop noise injector."""

    def __init__(self, seed: int = 2026):
        self.base_seed = int(seed)

    def inject(self, text: str, eps: float, lang: str = "en", sample_idx: int = 0) -> str:
        if eps <= 0.0 or not text:
            return text
        return " ".join(self.inject_words(text.split(), eps, lang=lang, sample_idx=sample_idx))

    def inject_words(self, words: list[str], eps: float, lang: str = "en", sample_idx: int = 0) -> list[str]:
        """Word-aligned character noise injection preserving exact 1-to-1 word count for BIO slot filling."""
        if eps <= 0.0 or not words:
            return list(words)
        rng = np.random.default_rng(self.base_seed + int(round(eps * 1000)) * 100003 + sample_idx * 31)
        adj = JCUKEN_ADJ if lang.startswith("ru") else QWERTY_ADJ
        out_words = []
        for w in words:
            if len(w) <= 2 or rng.random() > eps:
                out_words.append(w)
                continue
            op = rng.choice(["sub", "swap", "del", "ins"], p=[0.45, 0.25, 0.20, 0.10])
            chars = list(w)
            pos = int(rng.integers(0, len(chars)))
            if op == "sub":
                c_low = chars[pos].lower()
                if c_low in adj:
                    rep = adj[c_low][int(rng.integers(0, len(adj[c_low])))]
                    chars[pos] = rep.upper() if chars[pos].isupper() else rep
            elif op == "swap" and len(chars) >= 2:
                p2 = pos if pos < len(chars) - 1 else pos - 1
                chars[p2], chars[p2 + 1] = chars[p2 + 1], chars[p2]
            elif op == "del" and len(chars) >= 3:
                chars.pop(pos)
            elif op == "ins":
                c_low = chars[pos].lower()
                if c_low in adj:
                    ins_c = adj[c_low][int(rng.integers(0, len(adj[c_low])))]
                    chars.insert(pos, ins_c)
            out_words.append("".join(chars))
        return out_words


def corrupt_knowledge_matrix(
    M: np.ndarray,
    mode: str,
    rate: float = 0.0,
    seed: int = 42,
    row_normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Controlled degradation of a knowledge compatibility matrix M (n_aux, n_main).
    Returns (M_corrupted, V_corrupted) where V_corrupted = (M_corrupted > 0.02).

    Modes:
      - 'clean': untouched M
      - 'drop': randomly zero out `rate` fraction of valid non-zero edges (incomplete KB)
      - 'noise': mix true rows with shifted spurious rows at weight `rate` (over-permissive noisy KB)
      - 'wrong_rows': completely replace `rate` fraction of rows with wrong rows (corrupted rules)
      - 'permute': cyclically shift all rows (100% misaligned knowledge)
    """
    rng = np.random.default_rng(seed)
    M2 = M.astype(np.float64).copy()
    n_aux, n_main = M2.shape

    if mode == "clean" or rate <= 0.0:
        V2 = (M2 > 0.0).astype(np.float64)
        return M2, V2

    if mode == "drop":
        for i in range(n_aux):
            nz = np.where(M2[i] > 0.0)[0]
            if len(nz) > 0:
                for j in nz:
                    if rng.random() < rate:
                        M2[i, j] = 0.0
            if row_normalize:
                s = M2[i].sum()
                if s > 0:
                    M2[i] /= s
                else:
                    M2[i, :] = 1.0 / n_main
    elif mode == "noise":
        shift = (np.arange(n_aux) + 1) % n_aux
        M2 = (1.0 - rate) * M2 + rate * M2[shift]
        if row_normalize:
            M2 = M2 / np.clip(M2.sum(axis=1, keepdims=True), 1e-8, None)
    elif mode == "wrong_rows":
        n_swap = int(round(rate * n_aux))
        rows = rng.choice(n_aux, size=max(1, n_swap), replace=False)
        for r in rows:
            wr = (r + int(rng.integers(1, n_aux))) % n_aux
            M2[r] = M[wr]
    elif mode == "permute":
        perm = rng.permutation(n_aux)
        while np.any(perm == np.arange(n_aux)):
            perm = rng.permutation(n_aux)
        M2 = M[perm].copy()
    else:
        raise ValueError(f"Unknown corruption mode: {mode}")

    V2 = (M2 > (0.02 if mode == "noise" else 0.0)).astype(np.float64)
    return M2, V2
