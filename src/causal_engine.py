"""
Universal Causal Intervention & Cross-Head Reliability Gating (CHRG) Engine.

Supports BOTH:
  1. Multiclass Aux -> Multiclass Main (e.g., GoEmotions Single-Label Ekman->Fine28,
     WOS L1->L2, MASSIVE SlotPrior->Intent60)
  2. Multiclass Aux -> Multi-Label Main (e.g., MASSIVE Intent60->SlotPresence55,
     GoEmotions Multi-Label Ekman->Fine28)
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, softmax
from sklearn.metrics import f1_score, roc_auc_score

from noise_and_graph import corrupt_knowledge_matrix


def entropy_norm(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-8, 1.0)
    return -np.sum(p * np.log(p), axis=1) / np.log(p.shape[1])


def top2_margin(p: np.ndarray) -> np.ndarray:
    sp = np.sort(p, axis=1)
    return sp[:, -1] - sp[:, -2]


def jsd_norm(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-8, 1.0)
    q = np.clip(q, 1e-8, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    q = q / q.sum(axis=1, keepdims=True)
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log(p / m), axis=1)
    kl_qm = np.sum(q * np.log(q / m), axis=1)
    return np.clip(0.5 * (kl_pm + kl_qm) / np.log(2.0), 0.0, 1.0)


def inject_aux_errors_multiclass(
    p_aux_real: np.ndarray,
    y_aux: np.ndarray,
    error_rate: float,
    seed: int = 42,
    mode: str = "entropy_preserving",
) -> np.ndarray:
    """
    Controlled forward-pass intervention do(p_aux):
    - mode='entropy_preserving' (default, paper Section III-C): swaps probability mass
      between the true class y_aux and the argmax/runner-up class so Shannon entropy H(pi)
      is preserved identically (max |Delta H| < 1e-7) while setting exact error_rate.
    - mode='onehot' (legacy): starts from oracle one-hot y_aux and flips `error_rate`
      fraction to the runner-up wrong class.
    """
    N, K = p_aux_real.shape
    rng = np.random.default_rng(seed)
    n_flip = int(round(error_rate * N))
    flip_idx = set(rng.choice(N, size=n_flip, replace=False).tolist()) if n_flip > 0 else set()

    if mode == "onehot":
        pi = np.eye(K, dtype=np.float64)[y_aux]
        for idx in flip_idx:
            pw = p_aux_real[idx].copy()
            pw[y_aux[idx]] = -1.0
            pi[idx] = np.eye(K, dtype=np.float64)[int(np.argmax(pw))]
        return pi

    pi = p_aux_real.astype(np.float64).copy()
    for i in range(N):
        y = int(y_aux[i])
        top = int(np.argmax(pi[i]))
        if i in flip_idx:
            if top == y:
                pw = pi[i].copy()
                pw[y] = -1.0
                runner_up = int(np.argmax(pw))
                pi[i, y], pi[i, runner_up] = pi[i, runner_up], pi[i, y]
        else:
            if top != y:
                pi[i, y], pi[i, top] = pi[i, top], pi[i, y]
    return pi


def run_multiclass_causal_audit(
    z_aux: np.ndarray,
    z_main: np.ndarray,
    y_aux: np.ndarray,
    y_main: np.ndarray,
    M_clean: np.ndarray,
    gamma: float = 1.0,
    alpha_add: float = 1.25,
    seed: int = 42,
) -> dict:
    """
    Complete 4-factor causal intervention & CHRG audit for Multiclass Aux -> Multiclass Main.
    """
    p_aux = softmax(z_aux.astype(np.float64), axis=1)
    p_main = softmax(z_main.astype(np.float64), axis=1)
    V_clean = (M_clean > 0.0).astype(np.float64)

    def mf1(logits):
        return 100.0 * float(f1_score(y_main, np.argmax(logits, axis=1), average="macro", zero_division=0))

    def acc(logits):
        return 100.0 * float(np.mean(np.argmax(logits, axis=1) == y_main))

    def apply_strats(pi, M, V):
        prior = np.clip(pi @ M, 1e-6, 1.0)
        lp = np.log(prior)
        ind = prior / prior.sum(axis=1, keepdims=True)

        z0 = z_main.astype(np.float64)
        z_log = z0 + gamma * lp
        z_add = z0 + alpha_add * (pi @ M)
        z_hm = z0.copy()
        mask_v = V[np.argmax(pi, axis=1)]
        # Guard against all-zero row in corrupted V
        row_ok = mask_v.sum(axis=1) > 0
        for i in range(len(z_hm)):
            if row_ok[i]:
                z_hm[i, mask_v[i] == 0.0] = -1e9

        # Gating signals on LogBarrier
        g_ent = (1.0 - entropy_norm(pi))[:, None]
        g_jsd = (1.0 - jsd_norm(p_main, ind))[:, None]
        g_cmp = np.clip(np.sum(p_main * (pi @ V), axis=1), 0.0, 1.0)[:, None]
        rel = top2_margin(pi) - top2_margin(p_main)
        g_rel = expit(4.0 * rel)[:, None]
        # Hybrid CHRG: product of structural support compatibility & soft relative confidence
        g_chrg = g_cmp * (0.5 + 0.5 * g_jsd)

        b_ok = (np.argmax(z0, axis=1) == y_main)
        f_ok = (np.argmax(z_log, axis=1) == y_main)
        g_ora = np.where((~b_ok) & f_ok, 1.0, np.where(b_ok & (~f_ok), 0.0, 1.0))[:, None]

        return {
            "NoConst": mf1(z0),
            "HardMask": mf1(z_hm),
            "BoundedAdd": mf1(z_add),
            "LogBarrier_Fix": mf1(z_log),
            "EntGate": mf1(z0 + gamma * g_ent * lp),
            "CHRG_JSD": mf1(z0 + gamma * g_jsd * lp),
            "CHRG_Compat": mf1(z0 + gamma * g_cmp * lp),
            "CHRG_Hybrid": mf1(z0 + gamma * g_chrg * lp),
            "RelMarginGate": mf1(z0 + gamma * g_rel * lp),
            "Oracle_g*": mf1(z0 + gamma * g_ora * lp),
        }

    # 1. Error Co-occurrence Structure
    a_ok = (np.argmax(p_aux, axis=1) == y_aux)
    m_ok = (np.argmax(p_main, axis=1) == y_main)
    pool_stats = {
        "N": int(len(y_main)),
        "aux_acc": round(100.0 * float(a_ok.mean()), 2),
        "main_acc": round(100.0 * float(m_ok.mean()), 2),
        "aux_macro_f1": round(100.0 * float(f1_score(y_aux, np.argmax(p_aux, axis=1), average="macro", zero_division=0)), 2),
        "main_macro_f1": round(mf1(z_main), 2),
        "both_ok_pct": round(100.0 * float((a_ok & m_ok).mean()), 2),
        "risk_pool_aux_err_main_ok_pct": round(100.0 * float(((~a_ok) & m_ok).mean()), 2),
        "rescue_pool_aux_ok_main_err_pct": round(100.0 * float((a_ok & (~m_ok)).mean()), 2),
        "both_err_pct": round(100.0 * float(((~a_ok) & (~m_ok)).mean()), 2),
        "shared_err_share_of_main_err_pct": round(100.0 * float(((~a_ok) & (~m_ok)).sum() / max(1, (~m_ok).sum())), 1),
    }

    # 2. High-confidence aux error & Flip-AUROC audit
    maxp = np.max(p_aux, axis=1)
    aux_err = ~a_ok
    hc80 = round(100.0 * float(np.mean(maxp[aux_err] >= 0.80)), 1) if aux_err.sum() > 0 else 0.0
    hc90 = round(100.0 * float(np.mean(maxp[aux_err] >= 0.90)), 1) if aux_err.sum() > 0 else 0.0

    prior_c = np.clip(p_aux @ M_clean, 1e-6, 1.0)
    ind_c = prior_c / prior_c.sum(axis=1, keepdims=True)
    z_log_c = z_main.astype(np.float64) + gamma * np.log(prior_c)
    f_ok_c = (np.argmax(z_log_c, axis=1) == y_main)
    flips = (m_ok != f_ok_c)

    sigs = {
        "aux_maxp": maxp,
        "aux_neg_ent": 1.0 - entropy_norm(p_aux),
        "aux_margin": top2_margin(p_aux),
        "chrg_compat_V": np.sum(p_main * (p_aux @ V_clean), axis=1),
        "chrg_neg_jsd": 1.0 - jsd_norm(p_main, ind_c),
        "rel_margin": top2_margin(p_aux) - top2_margin(p_main),
    }
    auroc_aux = {}
    auroc_flip = {}
    for k, v in sigs.items():
        auroc_aux[k] = round(float(roc_auc_score(a_ok.astype(int), v)), 4) if len(np.unique(a_ok)) == 2 else None
        if flips.sum() >= 6 and len(np.unique(f_ok_c[flips])) == 2:
            auroc_flip[k] = round(float(roc_auc_score(f_ok_c[flips].astype(int), v[flips])), 4)
        else:
            auroc_flip[k] = None

    reliability_audit = {
        "hc_aux_err_ge_080_pct": hc80,
        "hc_aux_err_ge_090_pct": hc90,
        "n_flips_total": int(flips.sum()),
        "n_helpful_flips": int(((~m_ok) & f_ok_c).sum()),
        "n_harmful_flips": int((m_ok & (~f_ok_c)).sum()),
        "auroc_aux_correct": auroc_aux,
        "auroc_flip_helpful_vs_harmful": auroc_flip,
    }

    # 3. Factor 2: Controlled Aux Error Sweep
    aux_sweep = {}
    for label, err_r in [("oracle_0", 0.0), ("real", -1.0), ("err_10", 0.10), ("err_20", 0.20), ("err_30", 0.30), ("err_50", 0.50), ("err_100", 1.0)]:
        pi_use = p_aux if err_r < 0 else inject_aux_errors_multiclass(p_aux, y_aux, err_r, seed=seed)
        aux_sweep[label] = {k: round(v, 2) for k, v in apply_strats(pi_use, M_clean, V_clean).items()}

    # 4. Factor 3: Knowledge Matrix Quality Sweep (with real aux)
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
        M_use, V_use = corrupt_knowledge_matrix(M_clean, mode, rate, seed=seed, row_normalize=True)
        kb_sweep[label] = {k: round(v, 2) for k, v in apply_strats(p_aux, M_use, V_use).items()}

    return {
        "pool_stats": pool_stats,
        "reliability_audit": reliability_audit,
        "aux_error_sweep": aux_sweep,
        "kb_quality_sweep": kb_sweep,
    }


def run_multilabel_causal_audit(
    z_aux: np.ndarray,
    z_main_ml: np.ndarray,
    y_aux: np.ndarray,
    y_main_ml: np.ndarray,
    M_clean: np.ndarray,
    gamma: float = 1.0,
    alpha_add: float = 1.5,
    seed: int = 42,
) -> dict:
    """
    Complete 4-factor causal intervention & CHRG audit for Multiclass Aux -> Multi-Label Main
    (e.g., MASSIVE Intent [60] -> Slot-Presence [55] with P(slot_j=1 | intent_i) = M[i, j]).
    """
    p_aux = softmax(z_aux.astype(np.float64), axis=1)
    p_main = expit(z_main_ml.astype(np.float64))  # (N, S) independent slot probs
    V_clean = (M_clean > 0.0).astype(np.float64)

    def micro_f1(logits):
        pred = (logits >= 0.0).astype(int)
        return 100.0 * float(f1_score(y_main_ml, pred, average="micro", zero_division=0))

    def macro_f1(logits):
        pred = (logits >= 0.0).astype(int)
        return 100.0 * float(f1_score(y_main_ml, pred, average="macro", zero_division=0))

    def apply_strats(pi, M, V):
        # Induced slot presence probability pi_slot = p_aux @ M in [0, 1]
        prior_p = np.clip(pi @ M, 1e-4, 1.0 - 1e-4)
        prior_logit = np.log(prior_p / (1.0 - prior_p))  # log-odds prior!
        # Soft-compatibility log-barrier: only penalize forbidden slots (log(prior_p)) or use log-odds shift
        # Use centered log-odds shift relative to marginal prevalence for clean Bayes PoE!
        z0 = z_main_ml.astype(np.float64)
        z_poe = z0 + gamma * np.log(np.clip(prior_p, 1e-4, 1.0))  # barrier penalizing impossible slots
        # Wait: to avoid uniform downward shift on valid slots, normalize each slot's barrier by V-support:
        # Specifically: barrier = log(clip(p_aux @ M, eps, 1)) - log(clip(max_valid, eps, 1)) -> 0 when supported, negative when forbidden!
        # Actually, standard log-barrier: +gamma * log(clip(pi @ V_soft, 1e-3, 1.0)) where V_soft = clip(M / row_max, 0, 1)
        row_max = np.clip(M.max(axis=1, keepdims=True), 1e-6, None)
        M_rel = np.clip(M / row_max, 0.0, 1.0)
        rel_sup = np.clip(pi @ M_rel, 1e-3, 1.0)
        lp_barrier = np.log(rel_sup)  # in [-6.9, 0]: 0 for core compatible slots, -6.9 for incompatible!
        z_log = z0 + gamma * lp_barrier
        z_add = z0 + alpha_add * (pi @ M_rel - 0.5)

        z_hm = z0.copy()
        mask_v = V[np.argmax(pi, axis=1)]
        z_hm[mask_v == 0.0] = -1e4

        # Gating signals:
        g_ent = (1.0 - entropy_norm(pi))[:, None]
        # Multi-label cross-head structural compatibility:
        # Weighted overlap of main's predicted active slots with aux-supported slots!
        w_sum = np.clip(p_main.sum(axis=1), 1e-6, None)
        compat = np.sum(p_main * (pi @ V), axis=1) / w_sum  # in [0, 1]: fraction of main slot mass compatible with aux!
        # For utterances with almost no predicted slots (p_main.sum < 0.2), use cosine agreement
        no_slot_mask = (p_main.sum(axis=1) < 0.25)
        compat[no_slot_mask] = 1.0
        g_cmp = np.clip(compat, 0.0, 1.0)[:, None]

        # Cosine agreement between p_main and induced slot distribution pi @ M
        num = np.sum(p_main * (pi @ M), axis=1)
        den = np.clip(np.linalg.norm(p_main, axis=1) * np.linalg.norm(pi @ M, axis=1), 1e-6, None)
        cos_sim = np.clip(num / den, 0.0, 1.0)
        cos_sim[no_slot_mask] = 1.0
        g_cos = cos_sim[:, None]

        # Per-sample oracle gate g*(x) in {0,1} maximizing per-sample F1/exact matches
        pred0 = (z0 >= 0.0).astype(int)
        pred1 = (z_log >= 0.0).astype(int)
        err0 = np.abs(pred0 - y_main_ml).sum(axis=1)
        err1 = np.abs(pred1 - y_main_ml).sum(axis=1)
        g_ora = np.where(err1 < err0, 1.0, np.where(err1 > err0, 0.0, 1.0))[:, None]

        return {
            "NoConst": micro_f1(z0),
            "HardMask": micro_f1(z_hm),
            "BoundedAdd": micro_f1(z_add),
            "LogBarrier_Fix": micro_f1(z_log),
            "EntGate": micro_f1(z0 + gamma * g_ent * lp_barrier),
            "CHRG_Cosine": micro_f1(z0 + gamma * g_cos * lp_barrier),
            "CHRG_Compat": micro_f1(z0 + gamma * g_cmp * lp_barrier),
            "Oracle_g*": micro_f1(z0 + gamma * g_ora * lp_barrier),
        }

    # 1. Aux & Main stats
    a_ok = (np.argmax(p_aux, axis=1) == y_aux)
    maxp = np.max(p_aux, axis=1)
    aux_err = ~a_ok
    hc80 = round(100.0 * float(np.mean(maxp[aux_err] >= 0.80)), 1) if aux_err.sum() > 0 else 0.0
    hc90 = round(100.0 * float(np.mean(maxp[aux_err] >= 0.90)), 1) if aux_err.sum() > 0 else 0.0

    # Flip AUROC at sample level (did barrier reduce vs increase Hamming error?)
    row_max = np.clip(M_clean.max(axis=1, keepdims=True), 1e-6, None)
    M_rel = np.clip(M_clean / row_max, 0.0, 1.0)
    z_log_c = z_main_ml.astype(np.float64) + gamma * np.log(np.clip(p_aux @ M_rel, 1e-3, 1.0))
    err0 = np.abs((z_main_ml >= 0.0).astype(int) - y_main_ml).sum(axis=1)
    err1 = np.abs((z_log_c >= 0.0).astype(int) - y_main_ml).sum(axis=1)
    changed = (err0 != err1)
    helped = (err1 < err0)

    w_sum = np.clip(p_main.sum(axis=1), 1e-6, None)
    compat = np.sum(p_main * (p_aux @ V_clean), axis=1) / w_sum
    compat[p_main.sum(axis=1) < 0.25] = 1.0
    num = np.sum(p_main * (p_aux @ M_clean), axis=1)
    den = np.clip(np.linalg.norm(p_main, axis=1) * np.linalg.norm(p_aux @ M_clean, axis=1), 1e-6, None)
    cos_sim = np.clip(num / den, 0.0, 1.0)
    cos_sim[p_main.sum(axis=1) < 0.25] = 1.0

    sigs = {
        "aux_maxp": maxp,
        "aux_neg_ent": 1.0 - entropy_norm(p_aux),
        "aux_margin": top2_margin(p_aux),
        "chrg_compat_V": compat,
        "chrg_cosine": cos_sim,
    }
    auroc_aux, auroc_flip = {}, {}
    for k, v in sigs.items():
        auroc_aux[k] = round(float(roc_auc_score(a_ok.astype(int), v)), 4) if len(np.unique(a_ok)) == 2 else None
        if changed.sum() >= 6 and len(np.unique(helped[changed])) == 2:
            auroc_flip[k] = round(float(roc_auc_score(helped[changed].astype(int), v[changed])), 4)
        else:
            auroc_flip[k] = None

    aux_sweep = {}
    for label, err_r in [("oracle_0", 0.0), ("real", -1.0), ("err_10", 0.10), ("err_20", 0.20), ("err_30", 0.30), ("err_50", 0.50), ("err_100", 1.0)]:
        pi_use = p_aux if err_r < 0 else inject_aux_errors_multiclass(p_aux, y_aux, err_r, seed=seed)
        aux_sweep[label] = {k: round(v, 2) for k, v in apply_strats(pi_use, M_clean, V_clean).items()}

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
            "main_micro_f1": round(micro_f1(z_main_ml), 2),
            "main_macro_f1": round(macro_f1(z_main_ml), 2),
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
