# When Do Knowledge Constraints Help or Hurt?
**Causal Error Propagation and Cross-Head Reliability Gating in Noisy Multi-Task NLP**

Official code, evaluation pipelines, audited statistical summaries, figures, and Supplemental Material (Tables S1–S4) for our IEEE Access manuscript:

> **Man Zhang, Ranqi Zhang, and Yuping Qin (Senior Member, IEEE)**  
> *When Do Knowledge Constraints Help or Hurt? Causal Error Propagation and Cross-Head Reliability Gating in Noisy Multi-Task NLP*

---

## Overview

Explicit knowledge constraints couple an auxiliary head (coarse domain, affect, or utterance intent) with a primary head (fine subfield, granular emotion, or BIO slot spans) via a compatibility matrix $M$. We systematically map when explicit constraints help versus hurt across:

- **Three label topologies**:
  1. **WOS-46985** ($7 \to 134$ near-strict deep scientific tree, `roberta-base`)
  2. **GoEmotions** ($7 \to 28$ noisy Reddit emotion hierarchy, `roberta-base`)
  3. **MASSIVE & Speech-MASSIVE** ($60 \leftrightarrow 55/54$ multilingual many-to-many BIO bipartite graph in `en-US`, `ru-RU`, and `de-DE`, `xlm-roberta-base`, plus authentic **Whisper-small** ASR on 5,948 Russian & German utterances at `16.30%` and `17.14%` WER)
- **Scale & rigor**: **138 trained Transformer checkpoints** across **38 multi-seed configurations** (5-seed core BIO and bilingual ASR models + 3-seed trees, mechanistic ablations, and 3-seed `DeBERTa-v3-large`), plus zero-shot `Qwen2.5-3B-Instruct` and 7-shot `Qwen2.5-7B/14B-Instruct` external priors.
- **Core contributions**:
  1. **2D help-to-hurt phase boundaries** under entropy-preserving auxiliary errors and exact **logarithmic missing-vs.-noisy KB asymmetry** ($|\log \delta / \log(1-r)|$).
  2. **Collider selection bias & the Flip-AUROC paradox** (Proposition 1), explaining why NLL temperature scaling cannot rescue single-head entropy gating on override flips.
  3. **Cross-Head Reliability Gating (CHRG)**: zero-parameter guardrails (`CHRG-Hybrid`, `CHRG-TokCompat`, continuous smooth Sigmoid), calibrated flip gating (`CHRG-Calib`), and conflict-decoding baselines (`AdaCAD-RevJSD`, `CoCoA-RényiEnt`).
  4. **Topology-split end-to-end training & gradient decomposition**: pure token-level `Tr-CHRG-Tok` resolves loss-only failure on text BIO and bilingual real-ASR SLU, passing exact 5-seed ($df=4$) Holm-corrected paired $t$-tests across all 6 clean, noisy, and ASR BIO regimes (`+0.90` to `+1.58 pp`, $p_{t,\text{holm}} \le 0.049$) with `+6.80` to `+36.12 pp` drift immunity over `Tr-EntGate`.

---

## Repository Structure

```text
.
├── src/                        # Core library: dataset loaders, noise/KB perturbations, causal engines, CHRG gates
│   ├── data_loaders.py         # Deterministic WOS-46985 (seed=2026), GoEmotions, MASSIVE/Speech-MASSIVE BIO loaders
│   ├── noise_and_graph.py      # Keyboard typo noise (eps=0..30%), KB drop/noise/wrong-row/permuted operators
│   ├── causal_engine.py        # Multiclass log-barrier, bounded additive, entropy-preserving do(p_aux), CHRG gates
│   ├── bio_causal_engine.py    # Token-level BIO barrier, smooth Sigmoid gate, CoNLL Entity-F1 evaluation
│   ├── chrg_calibrated.py      # 4-view flip calibration, LOSO, 2-feature orthogonal check, cross-model transfer
│   └── env_paths.py            # Local HF cache pinning helper
├── scripts/                    # Training, perturbation, bootstrap/paired-t auditing, and figure scripts
│   ├── run_phase3_*.py         # Core 3-seed WOS, GoEmotions, MASSIVE BIO training & 2D phase evaluation
│   ├── run_phase35_*.py        # DeBERTa-v3-large, Qwen2.5-3B, and MASSIVE en-US E2E training
│   ├── run_phase4_*.py         # Entropy-preserving rebuttal suite, fair baselines, BIO loss-only & tok-only ablations
│   ├── run_phase5_*.py         # 3-seed DeBERTa, 7-shot Qwen2.5-7B, WOS E2E, Russian Speech-MASSIVE Whisper ASR
│   ├── run_phase55_*.py        # Matched WOS NoConst, 7-shot Qwen2.5-14B, German Speech-MASSIVE Whisper ASR
│   ├── run_phase56_*.py        # Bilingual ASR loss-only, E2E smooth/detach ablations, 5-seed BIO/ASR expansion & full audit
│   └── plot_*.py               # Publication-grade 300-DPI color & grayscale figure generators
├── colab_*.ipynb               # Reproducible Google Colab L4 GPU runners for Phases 3.5–5.6
├── results/                    # Audited JSON summaries, tidy CSV tables, and 300-DPI figures (Color & Grayscale)
├── supplemental/               # Supplemental Material (Tables S1–S4, LaTeX source & compiled PDF)
├── requirements.txt
└── LICENSE
```

> **Note on raw `.npz` prediction archives**: All 138 per-seed held-out prediction `.npz` archives (~1.79 GB total) exceed standard Git limits and are excluded from this repository; every training script in `scripts/` and `colab_*.ipynb` reproduces them deterministically from fixed seeds (`42–46`, `split_seed=2026`), and all derived statistical audit JSONs and tidy CSVs are committed directly under `results/`.

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Audit datasets and verify topologies (WOS-46985, GoEmotions, MASSIVE)
python scripts/audit_datasets.py

# 2. Run CPU post-hoc reconciliation, uncapped temperature scaling, and exact K=10 Holm bootstraps
python scripts/run_phase56_cpu_reconcile.py

# 3. Run full 138-checkpoint Phase 5.6 statistical audit (fixed + hierarchical bootstrap + exact df=4 t-tests)
python scripts/run_phase56_gpu_audit.py

# 4. Regenerate Figure 6 (300-DPI Color & Grayscale)
python scripts/plot_fig6_phase56.py
```

For full GPU reproduction (138 Transformer models + Whisper-small ASR + Qwen2.5-3B/7B/14B), see the self-contained Colab L4 notebooks:
- `colab_phase35_main_upgrade.ipynb`
- `colab_phase4_rebuttal_hardening.ipynb`
- `colab_phase5_main_conference.ipynb`
- `colab_phase55_polish.ipynb`
- `colab_phase56_hardening.ipynb`

---

## Dataset & Model Licenses

- **Datasets**: GoEmotions (`Apache-2.0`), MASSIVE (`CC-BY-4.0`), Speech-MASSIVE (`CC-BY-NC-SA-4.0`, no speaker metadata processed), WOS-46985 (academic research corpus).
- **Pretrained Models**: RoBERTa-base, XLM-RoBERTa-base, DeBERTa-v3-large (`MIT`); Whisper-small (`MIT` / `Apache-2.0`); Qwen2.5-3B-Instruct (`Qwen Research`); Qwen2.5-7B/14B-Instruct (`Apache-2.0`).

---

## Citation

```bibtex
@article{zhang2026chrg,
  author  = {Zhang, Man and Zhang, Ranqi and Qin, Yuping},
  title   = {When Do Knowledge Constraints Help or Hurt? Causal Error Propagation and Cross-Head Reliability Gating in Noisy Multi-Task NLP},
  journal = {IEEE Access},
  volume  = {14},
  year    = {2026}
}
```
