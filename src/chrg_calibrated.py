"""
Validation-Calibrated / Learnable Cross-Head Reliability Gate (CHRG-Calib).

Trains a lightweight, interpretable Flip-Reliability Classifier strictly on validation flips
(across clean validation + validation-only synthetic aux-error and KB-corruption views):
  Target y_flip(x) = 1 if LogBarrier fixes a NoConst error (helpful flip)
                   = 0 if LogBarrier breaks a correct NoConst prediction (harmful flip)
and applies risk-averse quadratic gating:
    g_CHRG-Calib(x) = P(helpful flip | phi(x))^2  in (0, 1).

Zero test labels or test noise distributions are ever seen during fitting!
Supports:
  1. MulticlassCHRGCalib (for WOS-46985, GoEmotions, Medical Triage)
  2. BioCHRGCalib (for MASSIVE EN/RU token-level BIO slot filling)
"""

from __future__ import annotations

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from causal_engine import entropy_norm, jsd_norm, top2_margin
from noise_and_graph import corrupt_knowledge_matrix


def inject_aux_errors_entropy_preserving(
    z_aux: np.ndarray,
    y_aux: np.ndarray,
    error_rate: float,
    seed: int = 42,
) -> np.ndarray:
    """Entropy-preserving logit swap intervention do(p_aux) matching the paper's unified EP protocol."""
    z = z_aux.astype(np.float64).copy()
    n = len(z)
    rng = np.random.default_rng(seed)
    n_wrong = int(round(error_rate * n))
    wrong_mask = np.zeros(n, dtype=bool)
    if n_wrong > 0:
        wrong_mask[rng.choice(n, size=n_wrong, replace=False)] = True
    preds = np.argmax(z, axis=1)
    for i in range(n):
        yi, pi_hat = int(y_aux[i]), int(preds[i])
        if wrong_mask[i]:
            if pi_hat == yi:
                row = z[i].copy()
                row[yi] = -1e18
                ru = int(np.argmax(row))
                z[i, yi], z[i, ru] = z[i, ru], z[i, yi]
                if z[i, ru] <= z[i, yi]:
                    z[i, ru] = z[i, yi] + 1e-6
        else:
            if pi_hat != yi:
                z[i, yi], z[i, pi_hat] = z[i, pi_hat], z[i, yi]
                if z[i, yi] <= z[i, pi_hat]:
                    z[i, yi] = z[i, pi_hat] + 1e-6
    return softmax(z, axis=1)


def extract_multiclass_chrg_features(
    p_main: np.ndarray,
    pi_aux: np.ndarray,
    M: np.ndarray,
    V: np.ndarray,
) -> np.ndarray:
    """
    Extracts 7 orthogonal label-free cross-head reliability features phi(x) of shape (N, 7):
      0: compat_V      = sum_j p_main(j) * (pi_aux @ V)_j      (structural support compatibility)
      1: neg_jsd       = 1 - JSD(p_main, norm(pi_aux @ M))     (distributional agreement)
      2: top1_compat   = (pi_aux @ V)[argmax(p_main)]          (top-1 structural agreement)
      3: aux_neg_ent   = 1 - H(pi_aux) / log(K_aux)            (aux certainty)
      4: main_neg_ent  = 1 - H(p_main) / log(K_main)           (main certainty; negative weight = protect confident main)
      5: rel_margin    = margin(pi_aux) - margin(p_main)       (relative decisiveness)
      6: cos_sim       = cos(p_main, norm(pi_aux @ M))         (cosine alignment)
    """
    prior = np.clip(pi_aux @ M, 1e-6, 1.0)
    ind = prior / np.clip(prior.sum(axis=1, keepdims=True), 1e-8, None)
    sup_V = np.clip(pi_aux @ V, 0.0, 1.0)

    compat_V = np.clip(np.sum(p_main * sup_V, axis=1), 0.0, 1.0)
    neg_jsd = 1.0 - jsd_norm(p_main, ind)
    top1_idx = np.argmax(p_main, axis=1)
    top1_compat = sup_V[np.arange(len(p_main)), top1_idx]
    aux_neg_ent = 1.0 - entropy_norm(pi_aux)
    main_neg_ent = 1.0 - entropy_norm(p_main)
    rel_margin = top2_margin(pi_aux) - top2_margin(p_main)

    num = np.sum(p_main * ind, axis=1)
    den = np.clip(np.linalg.norm(p_main, axis=1) * np.linalg.norm(ind, axis=1), 1e-8, None)
    cos_sim = np.clip(num / den, 0.0, 1.0)

    return np.stack(
        [compat_V, neg_jsd, top1_compat, aux_neg_ent, main_neg_ent, rel_margin, cos_sim],
        axis=1,
    ).astype(np.float64)


class MulticlassCHRGCalib:
    """Validation flip-reliability calibrated gate for multiclass tasks."""

    FEATURE_NAMES = [
        "compat_V", "neg_jsd", "top1_compat", "aux_neg_ent",
        "main_neg_ent", "rel_margin", "cos_sim",
    ]

    def __init__(self, gamma: float = 1.0, C: float = 0.25, power: float = 2.0):
        self.gamma = float(gamma)
        self.C = float(C)
        self.power = float(power)
        self.scaler_: StandardScaler | None = None
        self.clf_: LogisticRegression | None = None
        self.n_flips_train_: int = 0
        self.pos_rate_train_: float = 0.0

    def fit(
        self,
        val_za: np.ndarray,
        val_zm: np.ndarray,
        y_val_aux: np.ndarray,
        y_val_main: np.ndarray,
        M_clean: np.ndarray,
        seed: int = 1001,
    ) -> "MulticlassCHRGCalib":
        """
        Fits flip-reliability classifier on validation flips across 4 stress-augmented views:
          - clean validation (real aux, clean M)
          - validation with 30% synthetic aux errors
          - validation with 40% dropped KB edges
          - validation with 40% wrong KB rows
        """
        p_aux = softmax(val_za.astype(np.float64), axis=1)
        p_main = softmax(val_zm.astype(np.float64), axis=1)
        z0 = val_zm.astype(np.float64)
        V_clean = (M_clean > 0.0).astype(np.float64)

        M_drop, V_drop = corrupt_knowledge_matrix(M_clean, "drop", 0.40, seed=seed + 1, row_normalize=True)
        M_wrong, V_wrong = corrupt_knowledge_matrix(M_clean, "wrong_rows", 0.40, seed=seed + 2, row_normalize=True)
        pi_err30 = inject_aux_errors_entropy_preserving(val_za, y_val_aux, 0.30, seed=seed + 3)

        views = [
            (p_aux, M_clean, V_clean),
            (pi_err30, M_clean, V_clean),
            (p_aux, M_drop, V_drop),
            (p_aux, M_wrong, V_wrong),
        ]

        X_list, y_list = [], []
        b_ok = (np.argmax(z0, axis=1) == y_val_main)
        for pi_v, M_v, V_v in views:
            feats = extract_multiclass_chrg_features(p_main, pi_v, M_v, V_v)
            lp = np.log(np.clip(pi_v @ M_v, 1e-6, 1.0))
            f_ok = (np.argmax(z0 + self.gamma * lp, axis=1) == y_val_main)
            keep = ((~b_ok) & f_ok) | (b_ok & (~f_ok))
            if keep.sum() > 0:
                X_list.append(feats[keep])
                y_list.append(f_ok[keep].astype(np.int64))

        X = np.concatenate(X_list, axis=0)
        Y = np.concatenate(y_list, axis=0)
        self.n_flips_train_ = int(len(Y))
        self.pos_rate_train_ = round(float(Y.mean()), 4)
        self.scaler_ = StandardScaler().fit(X)
        self.clf_ = LogisticRegression(C=self.C, class_weight="balanced", max_iter=500).fit(self.scaler_.transform(X), Y)
        return self

    def predict_prob(self, p_main: np.ndarray, pi_aux: np.ndarray, M: np.ndarray, V: np.ndarray) -> np.ndarray:
        X = extract_multiclass_chrg_features(p_main, pi_aux, M, V)
        return self.clf_.predict_proba(self.scaler_.transform(X))[:, 1]

    def predict_gate(self, p_main: np.ndarray, pi_aux: np.ndarray, M: np.ndarray, V: np.ndarray) -> np.ndarray:
        return np.power(self.predict_prob(p_main, pi_aux, M, V), self.power)

    def coef_dict(self) -> dict:
        return {
            "n_val_flips": self.n_flips_train_,
            "val_helpful_rate": self.pos_rate_train_,
            "weights": {k: round(float(v), 4) for k, v in zip(self.FEATURE_NAMES, self.clf_.coef_[0])},
            "bias": round(float(self.clf_.intercept_[0]), 4),
        }


class BioCHRGCalib:
    """
    Validation flip-reliability calibrated token-level gate for BIO slot filling.
    Features per token (N, W, 6):
      0: tok_compat_V  (token-level structural compatibility with pi @ V)
      1: utt_compat_V  (utterance-level structural compatibility)
      2: utt_cosine    (utterance-level slot-vector cosine similarity)
      3: aux_neg_ent   (intent certainty)
      4: tok_ent_mass  (1 - P(O))
      5: tok_maxp      (token-level top-1 slot certainty; negative weight = protect confident tokens)
    """

    FEATURE_NAMES = [
        "tok_compat_V", "utt_compat_V", "utt_cosine",
        "aux_neg_ent", "tok_ent_mass", "tok_maxp",
    ]

    def __init__(self, gamma: float = 1.0, C: float = 0.25, power: float = 2.0):
        self.gamma = float(gamma)
        self.C = float(C)
        self.power = float(power)
        self.scaler_: StandardScaler | None = None
        self.clf_: LogisticRegression | None = None
        self.n_flips_train_: int = 0
        self.pos_rate_train_: float = 0.0

    @staticmethod
    def _extract_features(
        pi: np.ndarray,
        q_slot: np.ndarray,
        q_ent: np.ndarray,
        M: np.ndarray,
        V: np.ndarray,
    ) -> np.ndarray:
        from bio_causal_engine import compute_bio_chrg_signals

        N, W, _ = q_slot.shape
        sigs = compute_bio_chrg_signals(pi, q_slot, q_ent, M, V)
        tok_c = sigs["g_tok_cmp"]
        utt_c = np.broadcast_to(sigs["g_compat"], (N, W))
        utt_cos = np.broadcast_to(sigs["g_cosine"], (N, W))
        aux_ne = np.broadcast_to(sigs["g_ent"], (N, W))
        tok_maxp = np.maximum(1.0 - q_ent, q_slot.max(axis=-1))
        return np.stack([tok_c, utt_c, utt_cos, aux_ne, q_ent, tok_maxp], axis=-1).astype(np.float64)

    def fit(
        self,
        val_za: np.ndarray,
        val_zbio: np.ndarray,
        y_val_aux: np.ndarray,
        y_val_bio: np.ndarray,
        val_lens: np.ndarray,
        M_clean: np.ndarray,
        seed: int = 1001,
    ) -> "BioCHRGCalib":
        from bio_causal_engine import _slot_vec_to_bio_vec, compute_bio_token_slot_probs

        p_aux = softmax(val_za.astype(np.float64), axis=1)
        z0 = val_zbio.astype(np.float32)
        q_slot, q_ent, valid = compute_bio_token_slot_probs(z0, val_lens)
        V_clean = (M_clean > 0.0).astype(np.float64)

        M_drop, V_drop = corrupt_knowledge_matrix(M_clean, "drop", 0.40, seed=seed + 1, row_normalize=False)
        M_wrong, V_wrong = corrupt_knowledge_matrix(M_clean, "wrong_rows", 0.40, seed=seed + 2, row_normalize=False)
        pi_err30 = inject_aux_errors_entropy_preserving(val_za, y_val_aux, 0.30, seed=seed + 3)

        views = [
            (p_aux, M_clean, V_clean),
            (pi_err30, M_clean, V_clean),
            (p_aux, M_drop, V_drop),
            (p_aux, M_wrong, V_wrong),
        ]

        base_pred = np.argmax(z0, axis=-1)
        b_ok = (base_pred == y_val_bio)

        X_list, y_list = [], []
        for pi_v, M_v, V_v in views:
            row_max = np.clip(M_v.max(axis=1, keepdims=True), 1e-6, None)
            M_rel = np.clip(M_v / row_max, 0.0, 1.0)
            lp_slot = np.log(np.clip(pi_v @ M_rel, 1e-3, 1.0)).astype(np.float32)
            lp_bio = _slot_vec_to_bio_vec(lp_slot, o_val=0.0)[:, None, :]
            f_pred = np.argmax(z0 + self.gamma * lp_bio, axis=-1)
            f_ok = (f_pred == y_val_bio)
            keep = valid & (((~b_ok) & f_ok) | (b_ok & (~f_ok)))
            if keep.sum() > 0:
                feats = self._extract_features(pi_v, q_slot, q_ent, M_v, V_v)
                X_list.append(feats[keep])
                y_list.append(f_ok[keep].astype(np.int64))

        X = np.concatenate(X_list, axis=0)
        Y = np.concatenate(y_list, axis=0)
        self.n_flips_train_ = int(len(Y))
        self.pos_rate_train_ = round(float(Y.mean()), 4)
        self.scaler_ = StandardScaler().fit(X)
        self.clf_ = LogisticRegression(C=self.C, class_weight="balanced", max_iter=500).fit(self.scaler_.transform(X), Y)
        return self

    def predict_bio_prob(
        self,
        pi: np.ndarray,
        q_slot: np.ndarray,
        q_ent: np.ndarray,
        M: np.ndarray,
        V: np.ndarray,
    ) -> np.ndarray:
        feats = self._extract_features(pi, q_slot, q_ent, M, V)
        N, W, D = feats.shape
        probs = self.clf_.predict_proba(self.scaler_.transform(feats.reshape(-1, D)))[:, 1]
        return probs.reshape(N, W)

    def predict_bio_gate(
        self,
        pi: np.ndarray,
        q_slot: np.ndarray,
        q_ent: np.ndarray,
        M: np.ndarray,
        V: np.ndarray,
    ) -> np.ndarray:
        return np.power(self.predict_bio_prob(pi, q_slot, q_ent, M, V), self.power)

    def coef_dict(self) -> dict:
        return {
            "n_val_flips": self.n_flips_train_,
            "val_helpful_rate": self.pos_rate_train_,
            "weights": {k: round(float(v), 4) for k, v in zip(self.FEATURE_NAMES, self.clf_.coef_[0])},
            "bias": round(float(self.clf_.intercept_[0]), 4),
        }
