"""
Phase 5.7A — BIO-CRF Baseline & CRF + Tr-CHRG-Tok Control on MASSIVE en-US (3 Seeds: 42, 43, 44)
Directly answers the reviewer critique:
  "Does Tr-CHRG-Tok only compensate for independent token-level Softmax lacking BIO transition
   constraints, or does its gain + KB-drift immunity persist on top of a Linear-Chain CRF?"

Implements an exact, zero-dependency PyTorch word-level Linear-Chain CRF (exact logsumexp
forward partition + exact Viterbi decoding) on top of `xlm-roberta-base` (FP32 master + BF16):
  - NoConst_CRF             : raw word emissions z_tok -> Linear-Chain CRF
  - Train_BoundedAdd_CRF    : z_tok + 1.5 * psi(pi @ M_rel - 0.5) -> Linear-Chain CRF
  - Train_EntGate_CRF       : z_tok + g_ent * lp_bio -> Linear-Chain CRF
  - Train_CHRG_TokOnly_CRF  : z_tok + g_tok * lp_bio -> Linear-Chain CRF

Saves word-level logits AND learned CRF transition parameters (`crf_transitions`, `crf_start`,
`crf_end`) to `massive_en_bio_crf_{mode}_s{seed}.npz` so clean, noisy, raw-z0, and K=10 KB-drift
exact Viterbi evaluations can be audited reproducibly without retraining.
100% resumable per (mode, seed).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import env_paths  # noqa: E402, F401
from env_paths import load_pretrained_local_first  # noqa: E402

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from bio_causal_engine import compute_span_f1
from data_loaders import load_massive_bio
from noise_and_graph import TextNoiseInjector
from run_phase4_massive_bio_ablations import (
    BACKBONE,
    MAX_SUBWORDS,
    MassiveBIODataset,
    get_amp_config,
    pad_bio_gold,
    set_seed,
    slot_to_bio_tensor,
)

CRF_MODES = [
    "NoConst_CRF",
    "Train_BoundedAdd_CRF",
    "Train_EntGate_CRF",
    "Train_CHRG_TokOnly_CRF",
]


class WordLinearChainCRF(nn.Module):
    """Exact word-level Linear-Chain CRF in pure PyTorch (FP32 numerically stable)."""

    def __init__(self, num_tags: int):
        super().__init__()
        self.num_tags = num_tags
        self.start_transitions = nn.Parameter(torch.zeros(num_tags))
        self.end_transitions = nn.Parameter(torch.zeros(num_tags))
        self.transitions = nn.Parameter(torch.zeros(num_tags, num_tags))  # [prev, next]

    def forward_nll(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        emissions: (B, W, C) float32
        tags     : (B, W) long (valid positions in 0..C-1; masked positions clamped to 0)
        mask     : (B, W) bool (mask[:, 0] must be True)
        Returns mean negative log-likelihood per sentence.
        """
        em = emissions.float()
        B, W, C = em.shape
        m = mask.bool()
        t = tags.clamp(min=0)

        # Gold sequence score
        batch_idx = torch.arange(B, device=em.device)
        gold = self.start_transitions[t[:, 0]] + em[batch_idx, 0, t[:, 0]]
        for w in range(1, W):
            mw = m[:, w].float()
            gold = gold + (self.transitions[t[:, w - 1], t[:, w]] + em[batch_idx, w, t[:, w]]) * mw
        last_idx = m.long().sum(dim=1) - 1
        last_tags = t[batch_idx, last_idx]
        gold = gold + self.end_transitions[last_tags]

        # Log partition function Z via exact forward algorithm
        alpha = self.start_transitions.unsqueeze(0) + em[:, 0, :]  # (B, C)
        for w in range(1, W):
            mw = m[:, w].unsqueeze(1)  # (B, 1)
            # alpha[:, i] + transitions[i, j] + em[:, w, j]
            scores = alpha.unsqueeze(2) + self.transitions.unsqueeze(0) + em[:, w, :].unsqueeze(1)
            next_alpha = torch.logsumexp(scores, dim=1)  # (B, C)
            alpha = torch.where(mw, next_alpha, alpha)
        alpha = alpha + self.end_transitions.unsqueeze(0)
        log_z = torch.logsumexp(alpha, dim=1)  # (B,)

        return (log_z - gold).mean()

    @torch.no_grad()
    def viterbi_decode(self, emissions: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
        """Exact Viterbi decoding returning (B, W) int64 array (padded with 0)."""
        em = emissions.float()
        B, W, C = em.shape
        m = mask.bool()
        score = self.start_transitions.unsqueeze(0) + em[:, 0, :]  # (B, C)
        backpointers = []
        for w in range(1, W):
            mw = m[:, w].unsqueeze(1)
            next_scores = score.unsqueeze(2) + self.transitions.unsqueeze(0)  # (B, C, C)
            best_prev_score, best_prev_tag = next_scores.max(dim=1)  # (B, C)
            next_score = best_prev_score + em[:, w, :]
            score = torch.where(mw, next_score, score)
            backpointers.append(best_prev_tag)

        score = score + self.end_transitions.unsqueeze(0)
        _, best_last = score.max(dim=1)  # (B,)

        lens = m.long().sum(dim=1).cpu().numpy()
        bp_np = [bp.cpu().numpy() for bp in backpointers]
        best_last_np = best_last.cpu().numpy()

        out = np.zeros((B, W), dtype=np.int64)
        for b in range(B):
            L = int(lens[b])
            if L <= 0:
                continue
            tag = int(best_last_np[b])
            out[b, L - 1] = tag
            for w in range(L - 2, -1, -1):
                tag = int(bp_np[w][b, tag])
                out[b, w] = tag
        return out


class MassiveBIOCRFEncoder(nn.Module):
    """Joint Intent + Word-Level BIO-CRF Encoder with optional CHRG / EntGate / BoundedAdd."""

    def __init__(self, backbone_name: str, n_intents: int, n_bio: int, mode: str, M_is: np.ndarray, dropout: float = 0.15):
        super().__init__()
        self.mode = mode
        self.encoder = load_pretrained_local_first(AutoModel, backbone_name).float()
        h = self.encoder.config.hidden_size
        self.norm_int = nn.LayerNorm(h)
        self.norm_tok = nn.LayerNorm(h)
        self.drop = nn.Dropout(dropout)
        self.intent_head = nn.Linear(h, n_intents)
        self.bio_head = nn.Linear(h, n_bio)
        self.crf = WordLinearChainCRF(n_bio)

        row_max = np.clip(M_is.max(axis=1, keepdims=True), 1e-6, None)
        M_rel = np.clip(M_is / row_max, 0.0, 1.0)
        self.register_buffer("M_rel_buf", torch.tensor(M_rel, dtype=torch.float32))
        self.register_buffer("V_buf", torch.tensor((M_is > 0.0).astype(np.float32), dtype=torch.float32))
        self.n_intents = n_intents

    def forward_word_emissions(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, first_subword_idx: torch.Tensor):
        """
        first_subword_idx: (B, W) long indices into subword dim T (0 for padded words).
        Returns z_int (B, K_a), z_word (B, W, C).
        """
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hs = out.last_hidden_state.float()  # (B, T, H)
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hs * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        z_int = self.intent_head(self.drop(self.norm_int(pooled)))

        # Gather first-subword hidden states cleanly to exact word-level sequence (B, W, H)
        B, W = first_subword_idx.shape
        H = hs.size(-1)
        gather_idx = first_subword_idx.unsqueeze(-1).expand(B, W, H)
        word_hs = torch.gather(hs, dim=1, index=gather_idx)
        z_word = self.bio_head(self.drop(self.norm_tok(word_hs)))
        return z_int, z_word

    def fuse_word_emissions(self, z_int: torch.Tensor, z_word: torch.Tensor) -> torch.Tensor:
        if self.mode == "NoConst_CRF":
            return z_word
        pi = F.softmax(z_int, dim=-1)
        if self.mode == "Train_BoundedAdd_CRF":
            add_bio = 1.5 * slot_to_bio_tensor(pi @ self.M_rel_buf - 0.5, o_val=0.0).unsqueeze(1)
            return z_word + add_bio

        rel_sup = (pi @ self.M_rel_buf).clamp(min=1e-3, max=1.0)
        lp_bio = slot_to_bio_tensor(torch.log(rel_sup), o_val=0.0).unsqueeze(1)

        if self.mode == "Train_EntGate_CRF":
            ent = -(pi * torch.log(pi.clamp(min=1e-8))).sum(dim=-1) / float(np.log(self.n_intents))
            g = (1.0 - ent).clamp(0.0, 1.0).view(-1, 1, 1)
            return z_word + g * lp_bio

        if self.mode == "Train_CHRG_TokOnly_CRF":
            p_tok = F.softmax(z_word.detach(), dim=-1)
            q_slot = p_tok[:, :, 1::2] + p_tok[:, :, 2::2]
            q_ent = (1.0 - p_tok[:, :, 0]).clamp(min=0.0, max=1.0)
            sup_V = (pi @ self.V_buf).clamp(min=0.0, max=1.0)
            r_t = (torch.einsum("bts,bs->bt", q_slot, sup_V) / q_ent.clamp(min=1e-6)).clamp(0.0, 1.0)
            g_tok = torch.where(q_ent < 0.20, torch.ones_like(r_t), r_t)
            return z_word + g_tok.unsqueeze(-1) * lp_bio

        raise ValueError(f"Unknown mode: {self.mode}")

    def compute_loss(self, z_int: torch.Tensor, z_word: torch.Tensor, y_int: torch.Tensor, y_word: torch.Tensor, word_mask: torch.Tensor) -> torch.Tensor:
        z_fus = self.fuse_word_emissions(z_int, z_word)
        loss_crf = self.crf.forward_nll(z_fus, y_word, word_mask)
        loss_int = F.cross_entropy(z_int, y_int)
        return loss_crf + 0.6 * loss_int


def make_word_crf_collate(tokenizer, max_subwords: int):
    def collate(batch):
        enc = tokenizer(
            [b["words"] for b in batch],
            is_split_into_words=True, truncation=True, padding=True,
            max_length=max_subwords, return_tensors="pt",
        )
        B = len(batch)
        word_first_pos: List[List[int]] = []
        word_gold_tags: List[List[int]] = []
        for bi, b in enumerate(batch):
            wids = enc.word_ids(batch_index=bi)
            prev_w = None
            gold_bio = b["y_bio"]
            fpos, gtags = [], []
            for ti, wid in enumerate(wids):
                if wid is not None and wid != prev_w and wid < len(gold_bio):
                    fpos.append(ti)
                    gtags.append(int(gold_bio[wid]))
                prev_w = wid
            if not fpos:
                fpos, gtags = [0], [0]
            word_first_pos.append(fpos)
            word_gold_tags.append(gtags)

        max_w = max(len(x) for x in word_first_pos)
        idx_t = torch.zeros((B, max_w), dtype=torch.long)
        tag_t = torch.zeros((B, max_w), dtype=torch.long)
        msk_t = torch.zeros((B, max_w), dtype=torch.bool)
        for bi in range(B):
            L = len(word_first_pos[bi])
            idx_t[bi, :L] = torch.tensor(word_first_pos[bi], dtype=torch.long)
            tag_t[bi, :L] = torch.tensor(word_gold_tags[bi], dtype=torch.long)
            msk_t[bi, :L] = True

        enc["first_subword_idx"] = idx_t
        enc["y_word"] = tag_t
        enc["word_mask"] = msk_t
        enc["y_intent"] = torch.tensor([b["y_intent"] for b in batch], dtype=torch.long)
        return enc
    return collate


@torch.no_grad()
def predict_crf_all(model: MassiveBIOCRFEncoder, words_list: List[List[str]], tokenizer, max_words: int, n_bio: int,
                    batch_size: int, device: torch.device, amp_enabled: bool, amp_dtype):
    model.eval()
    N = len(words_list)
    za_all = []
    zraw_all = np.zeros((N, max_words, n_bio), dtype=np.float32)
    zfus_all = np.zeros((N, max_words, n_bio), dtype=np.float32)
    pred_fus_all = np.zeros((N, max_words), dtype=np.int64)
    pred_raw_all = np.zeros((N, max_words), dtype=np.int64)
    eff_lens = np.zeros(N, dtype=np.int64)

    for start in range(0, N, batch_size):
        chunk = words_list[start:start + batch_size]
        enc = tokenizer(chunk, is_split_into_words=True, truncation=True, padding=True,
                        max_length=MAX_SUBWORDS, return_tensors="pt")
        B = len(chunk)
        fpos_list = []
        for bi in range(B):
            wids = enc.word_ids(batch_index=bi)
            prev_w, fp = None, []
            for ti, wid in enumerate(wids):
                if wid is not None and wid != prev_w and wid < len(chunk[bi]):
                    fp.append(ti)
                prev_w = wid
            if not fp:
                fp = [0]
            fpos_list.append(fp)
        bw = max(len(x) for x in fpos_list)
        idx_t = torch.zeros((B, bw), dtype=torch.long)
        msk_t = torch.zeros((B, bw), dtype=torch.bool)
        for bi in range(B):
            L = len(fpos_list[bi])
            idx_t[bi, :L] = torch.tensor(fpos_list[bi], dtype=torch.long)
            msk_t[bi, :L] = True

        ids = enc["input_ids"].to(device)
        attn = enc["attention_mask"].to(device)
        idx_t = idx_t.to(device)
        msk_t = msk_t.to(device)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
            zi, zr = model.forward_word_emissions(ids, attn, idx_t)
            zf = model.fuse_word_emissions(zi, zr)

        pf = model.crf.viterbi_decode(zf, msk_t)
        pr = model.crf.viterbi_decode(zr, msk_t)
        za_all.append(zi.float().cpu().numpy())
        zr_np = zr.float().cpu().numpy()
        zf_np = zf.float().cpu().numpy()

        for bi in range(B):
            gi = start + bi
            L = min(len(fpos_list[bi]), max_words)
            eff_lens[gi] = L
            zraw_all[gi, :L] = zr_np[bi, :L]
            zfus_all[gi, :L] = zf_np[bi, :L]
            pred_fus_all[gi, :L] = pf[bi, :L]
            pred_raw_all[gi, :L] = pr[bi, :L]

    return np.concatenate(za_all, axis=0), zraw_all, zfus_all, pred_raw_all, pred_fus_all, eff_lens


def train_one_crf(mode: str, seed: int, pack, tokenizer, injector, device, args, out_dir: Path):
    npz_path = out_dir / f"massive_en_bio_crf_{mode.lower()}_s{seed}.npz"
    if npz_path.exists():
        print(f"[SKIP] {npz_path.name} already exists.", flush=True)
        return

    (tr_w, tr_yi, tr_yb, _), (va_w, va_yi, va_yb, _), (te_w, te_yi, te_yb, _), M_is, _, _, bio_tags = pack
    n_intents, n_bio = int(M_is.shape[0]), len(bio_tags)
    max_w_va = max(len(w) for w in va_w)
    max_w_te = max(len(w) for w in te_w)
    y_vb_pad, v_lens = pad_bio_gold(va_yb, max_w_va)
    y_tb_pad, t_lens = pad_bio_gold(te_yb, max_w_te)

    amp_enabled, amp_dtype, use_scaler = get_amp_config(device)
    print(f"\n=== [Phase 5.7A | MASSIVE en-US BIO-CRF | {mode} | s{seed}] ===", flush=True)
    set_seed(seed)
    model = MassiveBIOCRFEncoder(BACKBONE, n_intents, n_bio, mode=mode, M_is=M_is).to(device)

    ds = MassiveBIODataset(tr_w, tr_yi, tr_yb)
    g = torch.Generator()
    g.manual_seed(seed)
    dl = DataLoader(
        ds, batch_size=args.batch_size, shuffle=True, generator=g,
        collate_fn=make_word_crf_collate(tokenizer, MAX_SUBWORDS),
        num_workers=args.num_workers if sys.platform != "win32" else 0,
        pin_memory=(device.type == "cuda"),
    )

    crf_params = list(model.crf.parameters())
    crf_ids = {id(p) for p in crf_params}
    base_params = [p for p in model.parameters() if id(p) not in crf_ids]
    opt = torch.optim.AdamW([
        {"params": base_params, "lr": args.lr, "weight_decay": 0.01},
        {"params": crf_params, "lr": args.crf_lr, "weight_decay": 0.0},
    ])
    sched = get_cosine_schedule_with_warmup(opt, int(0.1 * len(dl) * args.epochs), len(dl) * args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_score = -1.0
    best_state = None
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for batch in dl:
            ids = batch["input_ids"].to(device, non_blocking=True)
            attn = batch["attention_mask"].to(device, non_blocking=True)
            fidx = batch["first_subword_idx"].to(device, non_blocking=True)
            yi = batch["y_intent"].to(device, non_blocking=True)
            yw = batch["y_word"].to(device, non_blocking=True)
            wm = batch["word_mask"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                zi, zw = model.forward_word_emissions(ids, attn, fidx)
                loss = model.compute_loss(zi, zw, yi, yw, wm)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in {mode} s{seed} ep={ep}")
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()
            tot_loss += float(loss.item())

        va_zi, _, _, _, va_pf, va_el = predict_crf_all(model, va_w, tokenizer, max_w_va, n_bio, 128, device, amp_enabled, amp_dtype)
        va_int = 100.0 * float(np.mean(np.argmax(va_zi, 1) == va_yi))
        va_f1, _ = compute_span_f1(va_pf, y_vb_pad, np.minimum(v_lens, va_el), bio_tags)
        comb = va_f1 + 0.15 * va_int
        print(f"  [Ep {ep}/{args.epochs}] loss={tot_loss/len(dl):.4f} | val_int={va_int:.2f}% | val_crf_f1={va_f1:.2f}% ({time.perf_counter()-t0:.1f}s)", flush=True)
        if comb > best_score:
            best_score = comb
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    va_zi, va_zr, va_zf, va_pr, va_pf, _ = predict_crf_all(model, va_w, tokenizer, max_w_va, n_bio, 128, device, amp_enabled, amp_dtype)
    te0_zi, te0_zr, te0_zf, te0_pr, te0_pf, te0_el = predict_crf_all(model, te_w, tokenizer, max_w_te, n_bio, 128, device, amp_enabled, amp_dtype)
    te30_w = [injector.inject_words(ws, 0.30, "en", i) for i, ws in enumerate(te_w)]
    te30_zi, te30_zr, te30_zf, te30_pr, te30_pf, te30_el = predict_crf_all(model, te30_w, tokenizer, max_w_te, n_bio, 128, device, amp_enabled, amp_dtype)

    f1_clean, _ = compute_span_f1(te0_pf, y_tb_pad, np.minimum(t_lens, te0_el), bio_tags)
    f1_raw0, _ = compute_span_f1(te0_pr, y_tb_pad, np.minimum(t_lens, te0_el), bio_tags)
    f1_n30, _ = compute_span_f1(te30_pf, y_tb_pad, np.minimum(t_lens, te30_el), bio_tags)
    int_clean = 100.0 * float(np.mean(np.argmax(te0_zi, 1) == te_yi))
    print(f"  [DONE {mode} s{seed}] Clean CRF-F1={f1_clean:.2f}% (raw_z0={f1_raw0:.2f}%) | Noisy30={f1_n30:.2f}% | Int={int_clean:.2f}%", flush=True)

    np.savez_compressed(
        npz_path,
        mode=mode, seed=seed,
        y_val_aux=va_yi, y_val_bio=y_vb_pad, val_lens=v_lens,
        val_za=va_zi.astype(np.float32), val_zbio=va_zr.astype(np.float32),
        y_test_aux=te_yi, y_test_bio=y_tb_pad, test_lens=t_lens,
        M_clean=M_is, bio_tags=np.asarray(bio_tags, dtype=object),
        te_eps_00_za=te0_zi.astype(np.float32), te_eps_00_zbio=te0_zr.astype(np.float32),
        te_eps_00_zfus=te0_zf.astype(np.float32),
        te_eps_00_pred_fus=te0_pf.astype(np.int16), te_eps_00_pred_raw=te0_pr.astype(np.int16),
        te_eps_30_za=te30_zi.astype(np.float32), te_eps_30_zbio=te30_zr.astype(np.float32),
        te_eps_30_zfus=te30_zf.astype(np.float32),
        te_eps_30_pred_fus=te30_pf.astype(np.int16), te_eps_30_pred_raw=te30_pr.astype(np.int16),
        crf_transitions=model.crf.transitions.detach().cpu().numpy().astype(np.float32),
        crf_start=model.crf.start_transitions.detach().cpu().numpy().astype(np.float32),
        crf_end=model.crf.end_transitions.detach().cpu().numpy().astype(np.float32),
    )
    del model
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=CRF_MODES, choices=CRF_MODES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--crf_lr", type=float, default=5e-3)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--out_dir", type=str, default=str(ROOT / "results" / "phase57"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Phase 5.7A BIO-CRF Suite on {device} | modes={args.modes} | seeds={args.seeds} ===", flush=True)

    tokenizer = load_pretrained_local_first(AutoTokenizer, BACKBONE)
    injector = TextNoiseInjector(seed=2026)
    pack = load_massive_bio("en-US")

    for mode in args.modes:
        for seed in args.seeds:
            train_one_crf(mode, seed, pack, tokenizer, injector, device, args, out_dir)
    print("\n=== Phase 5.7A BIO-CRF Suite COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
