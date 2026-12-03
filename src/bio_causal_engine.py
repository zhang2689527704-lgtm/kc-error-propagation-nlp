"""
Token-Level BIO Slot Filling Evaluation & 4-Factor Causal Intervention / CHRG Engine
for MASSIVE (en-US & ru-RU): 60 Intents (Aux) -> 55/54 Slot Types in BIO format (Main).

Computes standard CoNLL/seqeval exact span-level entity Micro-F1, token non-O F1,
and full 4-factor causal interventions:
  - Controlled aux error sweep do(p_aux)
  - Controlled KB degradation sweep do(M)
  - High-confidence error & Flip-AUROC reliability diagnostics
  - Analytic CHRG (Utterance Compat, Token Compat, Cosine, Hybrid) & Oracle g*
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy.special import softmax
from sklearn.metrics import roc_auc_score

from causal_engine import entropy_norm, inject_aux_errors_multiclass, top2_margin
from noise_and_graph import corrupt_knowledge_matrix


def extract_bio_spans(tag_ids: np.ndarray, length: int, bio_tags: List[str]) -> set[Tuple[str, int, int]]:
    """Standard CoNLL/IOB2 exact span extractor: returns set of (slot_type, start, end_exclusive)."""
    spans: set[Tuple[str, int, int]] = set()
    cur_type = None
    cur_start = -1
    for i in range(length):
        t = bio_tags[int(tag_ids[i])]
        if t == "O":
            if cur_type is not None:
                spans.add((cur_type, cur_start, i))
                cur_type = None
        elif t.startswith("B-"):
            if cur_type is not None:
                spans.add((cur_type, cur_start, i))
            cur_type = t[2:]
            cur_start = i
        elif t.startswith("I-"):
            st = t[2:]
            if cur_type == st:
                continue
            if cur_type is not None:
                spans.add((cur_type, cur_start, i))
            cur_type = st
            cur_start = i
    if cur_type is not None:
        spans.add((cur_type, cur_start, length))
    return spans


def compute_span_f1(
    pred_ids: np.ndarray,
    gold_ids: np.ndarray,
    lengths: np.ndarray,
    bio_tags: List[str],
) -> Tuple[float, np.ndarray]:
    """
    Returns:
      - entity_micro_f1 (in 0..100%)
      - per_utt_symdiff: array of shape (N,) giving |pred_spans Δ gold_spans| per utterance
    """
    tp = fp = fn = 0
    symdiff = np.zeros(len(lengths), dtype=np.int32)
    for i in range(len(lengths)):
        L = int(lengths[i])
        ps = extract_bio_spans(pred_ids[i], L, bio_tags)
        gs = extract_bio_spans(gold_ids[i], L, bio_tags)
        inter = len(ps & gs)
        tp += inter
        fp += len(ps) - inter
        fn += len(gs) - inter
        symdiff[i] = (len(ps) - inter) + (len(gs) - inter)
    denom = 2 * tp + fp + fn
    f1 = 100.0 * (2.0 * tp / denom) if denom > 0 else 0.0
    return float(f1), symdiff


def _slot_vec_to_bio_vec(slot_vals: np.ndarray, o_val: float = 0.0) -> np.ndarray:
    """
    Maps (N, S) slot-level values to (N, 1 + 2S) BIO-level values:
      idx 0 = o_val, idx 1+2s = slot_vals[:, s], idx 2+2s = slot_vals[:, s].
    """
    N, S = slot_vals.shape
    out = np.empty((N, 1 + 2 * S), dtype=slot_vals.dtype)
    out[:, 0] = o_val
    out[:, 1::2] = slot_vals
    out[:, 2::2] = slot_vals
    return out


def compute_bio_token_slot_probs(z_bio: np.ndarray, lengths: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes word-level slot type probabilities from BIO logits `z_bio` of shape (N, W, 1+2S).
    Returns:
      - q_slot: (N, W, S) where q_slot[n, t, s] = P(B-s) + P(I-s) (0 for padded positions)
      - q_ent : (N, W)    where q_ent[n, t] = 1 - P(O) (0 for padded positions)
      - valid : (N, W)    bool mask (t < lengths[n])
    """
    N, W, C = z_bio.shape
    S = (C - 1) // 2
    # Numerically stable softmax in float32
    z = z_bio.astype(np.float32)
    z_max = z.max(axis=-1, keepdims=True)
    e = np.exp(z - z_max)
    p = e / np.clip(e.sum(axis=-1, keepdims=True), 1e-8, None)

    valid = (np.arange(W)[None, :] < lengths[:, None])
    q_slot = (p[:, :, 1::2] + p[:, :, 2::2]) * valid[:, :, None]
    q_ent = (1.0 - p[:, :, 0]) * valid
    return q_slot, q_ent, valid


def compute_bio_chrg_signals(
    pi: np.ndarray,
    q_slot: np.ndarray,
    q_ent: np.ndarray,
    M: np.ndarray,
    V: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Computes utterance-level & token-level Cross-Head Reliability signals for BIO slot filling:
      - g_ent      : (N, 1)    auxiliary negative normalized entropy
      - g_compat   : (N, 1)    utterance-level structural compatibility with pi @ V
      - g_tok_cmp  : (N, W)    token-level structural compatibility with pi @ V
      - g_cosine   : (N, 1)    utterance-level cosine similarity between sum_t q_slot and pi @ M
      - g_hybrid   : (N, W)    token-level x utterance-level hybrid structural gate
    """
    N, W, S = q_slot.shape
    sup_V = np.clip(pi @ V, 0.0, 1.0).astype(np.float32)  # (N, S)
    sup_M = np.clip(pi @ M, 0.0, 1.0).astype(np.float32)  # (N, S)

    # Token-level compatibility: sum_s q_slot[n,t,s] * sup_V[n,s] / q_ent[n,t]
    tok_num = np.einsum("nws,ns->nw", q_slot, sup_V)
    tok_cmp = tok_num / np.clip(q_ent, 1e-6, None)
    tok_cmp = np.where(q_ent < 0.20, 1.0, np.clip(tok_cmp, 0.0, 1.0))

    # Utterance-level compatibility
    utt_q_slot = q_slot.sum(axis=1)  # (N, S)
    utt_q_ent = q_ent.sum(axis=1)    # (N,)
    utt_cmp = np.sum(utt_q_slot * sup_V, axis=1) / np.clip(utt_q_ent, 1e-6, None)
    utt_cmp = np.where(utt_q_ent < 0.25, 1.0, np.clip(utt_cmp, 0.0, 1.0))

    # Utterance-level cosine similarity
    cos_num = np.sum(utt_q_slot * sup_M, axis=1)
    cos_den = np.clip(np.linalg.norm(utt_q_slot, axis=1) * np.linalg.norm(sup_M, axis=1), 1e-6, None)
    utt_cos = np.where(utt_q_ent < 0.25, 1.0, np.clip(cos_num / cos_den, 0.0, 1.0))

    g_ent = (1.0 - entropy_norm(pi)).astype(np.float32)[:, None]
    g_compat = utt_cmp.astype(np.float32)[:, None]
    g_cosine = utt_cos.astype(np.float32)[:, None]
    g_tok = tok_cmp.astype(np.float32)
    g_hybrid = g_tok * (0.5 + 0.5 * g_compat)

    return {
        "g_ent": g_ent,
        "g_compat": g_compat,
        "g_tok_cmp": g_tok,
        "g_cosine": g_cosine,
        "g_hybrid": g_hybrid,
    }


def run_bio_causal_audit(
    z_aux: np.ndarray,
    z_bio: np.ndarray,
    y_aux: np.ndarray,
    y_bio: np.ndarray,
    lengths: np.ndarray,
    M_clean: np.ndarray,
    bio_tags: List[str],
    gamma: float = 1.0,
    alpha_add: float = 1.5,
    seed: int = 42,
    calib_gate=None,
) -> dict:
    """
    Complete 4-factor causal intervention & CHRG audit for Joint Intent -> BIO Slot Filling.
    """
    p_aux = softmax(z_aux.astype(np.float64), axis=1)
    V_clean = (M_clean > 0.0).astype(np.float64)
    z0 = z_bio.astype(np.float32)
    q_slot, q_ent, valid = compute_bio_token_slot_probs(z0, lengths)

    base_pred = np.argmax(z0, axis=-1)
    base_f1, base_sym = compute_span_f1(base_pred, y_bio, lengths, bio_tags)

    def apply_strats(pi: np.ndarray, M: np.ndarray, V: np.ndarray) -> Dict[str, float]:
        row_max = np.clip(M.max(axis=1, keepdims=True), 1e-6, None)
        M_rel = np.clip(M / row_max, 0.0, 1.0)
        rel_sup = np.clip(pi @ M_rel, 1e-3, 1.0)  # (N, S)
        lp_slot = np.log(rel_sup).astype(np.float32)  # (N, S) in [-6.9, 0]
        lp_bio = _slot_vec_to_bio_vec(lp_slot, o_val=0.0)[:, None, :]  # (N, 1, C)

        add_slot = (alpha_add * (rel_sup - 0.5)).astype(np.float32)
        add_bio = _slot_vec_to_bio_vec(add_slot, o_val=0.0)[:, None, :]

        # HardMask on argmax intent
        mask_v = V[np.argmax(pi, axis=1)]  # (N, S)
        mask_bio = _slot_vec_to_bio_vec(mask_v.astype(np.float32), o_val=1.0)[:, None, :]
        z_hm = np.where(mask_bio > 0.0, z0, -1e4)

        z_log = z0 + gamma * lp_bio
        z_add = z0 + add_bio

        sigs = compute_bio_chrg_signals(pi, q_slot, q_ent, M, V)
        z_ent = z0 + gamma * sigs["g_ent"][:, :, None] * lp_bio
        z_cos = z0 + gamma * sigs["g_cosine"][:, :, None] * lp_bio
        z_cmp = z0 + gamma * sigs["g_compat"][:, :, None] * lp_bio
        z_tok = z0 + gamma * sigs["g_tok_cmp"][:, :, None] * lp_bio
        z_hyb = z0 + gamma * sigs["g_hybrid"][:, :, None] * lp_bio

        # Per-utterance Oracle gate g*(x) in {0, 1}
        f1_log, sym_log = compute_span_f1(np.argmax(z_log, axis=-1), y_bio, lengths, bio_tags)
        g_ora = np.where(sym_log < base_sym, 1.0, np.where(sym_log > base_sym, 0.0, 1.0)).astype(np.float32)[:, None, None]
        z_ora = z0 + gamma * g_ora * lp_bio

        res = {
            "NoConst": base_f1,
            "HardMask": compute_span_f1(np.argmax(z_hm, axis=-1), y_bio, lengths, bio_tags)[0],
            "BoundedAdd": compute_span_f1(np.argmax(z_add, axis=-1), y_bio, lengths, bio_tags)[0],
            "LogBarrier_Fix": f1_log,
            "EntGate": compute_span_f1(np.argmax(z_ent, axis=-1), y_bio, lengths, bio_tags)[0],
            "CHRG_Cosine": compute_span_f1(np.argmax(z_cos, axis=-1), y_bio, lengths, bio_tags)[0],
            "CHRG_Compat": compute_span_f1(np.argmax(z_cmp, axis=-1), y_bio, lengths, bio_tags)[0],
            "CHRG_TokCompat": compute_span_f1(np.argmax(z_tok, axis=-1), y_bio, lengths, bio_tags)[0],
            "CHRG_Hybrid": compute_span_f1(np.argmax(z_hyb, axis=-1), y_bio, lengths, bio_tags)[0],
            "Oracle_g*": compute_span_f1(np.argmax(z_ora, axis=-1), y_bio, lengths, bio_tags)[0],
        }
        if calib_gate is not None:
            g_cal = calib_gate.predict_bio_gate(pi, q_slot, q_ent, M, V).astype(np.float32)  # (N, W)
            z_cal = z0 + gamma * g_cal[:, :, None] * lp_bio
            res["CHRG_Calib"] = compute_span_f1(np.argmax(z_cal, axis=-1), y_bio, lengths, bio_tags)[0]
        return res

    # 1. Reliability & Flip-AUROC audit on clean M with real aux
    a_ok = (np.argmax(p_aux, axis=1) == y_aux)
    maxp = np.max(p_aux, axis=1)
    aux_err = ~a_ok
    hc80 = round(100.0 * float(np.mean(maxp[aux_err] >= 0.80)), 1) if aux_err.sum() > 0 else 0.0
    hc90 = round(100.0 * float(np.mean(maxp[aux_err] >= 0.90)), 1) if aux_err.sum() > 0 else 0.0

    row_max = np.clip(M_clean.max(axis=1, keepdims=True), 1e-6, None)
    M_rel_c = np.clip(M_clean / row_max, 0.0, 1.0)
    lp_bio_c = _slot_vec_to_bio_vec(np.log(np.clip(p_aux @ M_rel_c, 1e-3, 1.0)).astype(np.float32), o_val=0.0)[:, None, :]
    _, sym_log_c = compute_span_f1(np.argmax(z0 + gamma * lp_bio_c, axis=-1), y_bio, lengths, bio_tags)
    changed = (sym_log_c != base_sym)
    helped = (sym_log_c < base_sym)

    sigs_c = compute_bio_chrg_signals(p_aux, q_slot, q_ent, M_clean, V_clean)
    audit_sigs = {
        "aux_maxp": maxp,
        "aux_neg_ent": sigs_c["g_ent"][:, 0],
        "aux_margin": top2_margin(p_aux),
        "chrg_compat_V": sigs_c["g_compat"][:, 0],
        "chrg_cosine": sigs_c["g_cosine"][:, 0],
    }
    auroc_aux, auroc_flip = {}, {}
    for k, v in audit_sigs.items():
        auroc_aux[k] = round(float(roc_auc_score(a_ok.astype(int), v)), 4) if len(np.unique(a_ok)) == 2 else None
        if changed.sum() >= 6 and len(np.unique(helped[changed])) == 2:
            auroc_flip[k] = round(float(roc_auc_score(helped[changed].astype(int), v[changed])), 4)
        else:
            auroc_flip[k] = None

    # 2. Controlled Aux Error Sweep
    aux_sweep = {}
    for label, err_r in [("oracle_0", 0.0), ("real", -1.0), ("err_10", 0.10), ("err_20", 0.20), ("err_30", 0.30), ("err_50", 0.50), ("err_100", 1.0)]:
        pi_use = p_aux if err_r < 0 else inject_aux_errors_multiclass(p_aux, y_aux, err_r, seed=seed)
        aux_sweep[label] = {k: round(v, 2) for k, v in apply_strats(pi_use, M_clean, V_clean).items()}

    # 3. Controlled KB Degradation Sweep
    kb_sweep = {}
    for label, mode, rate in [
        ("clean_M", "clean", 0.0),
        ("drop_30", "drop", 0.30),
        ("drop_50", "drop", 0.50),
        ("noise_30", "noise", 0.30),
        ("noise_50", "noise", 0.50),
        ("wrong_rows_40", "wrong_rows", 0.40),
        ("permuted_M", "permute", 1.0),
    ]:
        M_use, V_use = corrupt_knowledge_matrix(M_clean, mode, rate, seed=seed, row_normalize=False)
        kb_sweep[label] = {k: round(v, 2) for k, v in apply_strats(p_aux, M_use, V_use).items()}

    return {
        "summary_stats": {
            "N": int(len(y_aux)),
            "aux_acc": round(100.0 * float(a_ok.mean()), 2),
            "main_entity_f1": round(base_f1, 2),
            "hc_aux_err_ge_080_pct": hc80,
            "hc_aux_err_ge_090_pct": hc90,
            "n_changed": int(changed.sum()),
            "n_helped": int(helped[changed].sum()),
            "n_harmed": int((~helped[changed]).sum()),
            "auroc_aux_correct": auroc_aux,
            "auroc_flip_helpful_vs_harmful": auroc_flip,
        },
        "aux_error_sweep": aux_sweep,
        "kb_quality_sweep": kb_sweep,
    }
