# Disentangled Lexical and Syntactic Subspaces for Zero-Overhead Haitian Creole Machine Translation

Lightweight, zero-inference-overhead subspace regularization for compact English $\rightarrow$ Haitian Creole (`eng_Latn` $\rightarrow$ `hat_Latn`) machine translation on `facebook/nllb-200-distilled-600M`.

## Overview

Haitian Creole shares roughly 90% of its vocabulary with French while replacing inflectional morphology with invariant pre-verbal Tense–Mood–Aspect (`te`, `ap`, `pral`), negation (`pa`), and post-nominal determiners (`-la`, `-lan`, `-a`, `-an`, `-nan`, `yo`). Under tight edge-device compute constraints, two-hop pivoting through French (`EN -> FR -> HT`) doubles latency and introduces grammatical interference, while standard LoRA fine-tuning on small formal corpora overfits formal register syntax.

This repository implements a **Layer-6 Orthogonal Subspace Bottleneck** (`layer_idx = 5`) that separates decoder representations during training into two mutually orthogonal rank-$k$ ($k=128$) subspaces:
- **Lexical Subspace ($S_{\text{lex}}$):** Aligned via InfoNCE ($\tau = 0.07$) with frozen French (`fra_Latn`) superstrate embeddings using semi-supervised `has_fr` pivot masking.
- **Syntactic Subspace ($S_{\text{syn}}$):** Supervised via 13-class token cross-entropy over Haitian Creole functional slots, collapsing all five singular definite determiner allomorphs into a single `[DET:DEF]` class.

At inference time, LoRA adapters are merged (`merge_and_unload()`) and both auxiliary subspace heads are detached, adding **zero runtime latency or parameter overhead**.

## Key Results (`NLLB-200-distilled-600M`, CPU Inference)

| Model / Variant | Train Pairs | FLORES BLEU | OOD BLEU | OOD chrF++ | OOD Slot F1 | OOD Post-Det F1 | CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Zero-Shot NLLB-600M | — | 22.21 | 21.01 | 47.26 | 63.30 | 50.67 | 0.64s/sent |
| 2. French Two-Hop Pivot | — | 21.22 | 18.08 | 42.86 | 60.07 | 51.82 | 1.48s/sent |
| 3. Stage 1 Standard LoRA | 3,584 | 24.83 | 19.58 | — | — | — | 0.69s/sent |
| 5. Stage 1 Orthogonal Subspace | 3,584 | **24.89** | 20.99 | — | 64.29 | — | 0.69s/sent |
| 3b. Stage 2A Standard LoRA (`15k`) | 15,000 | 23.91 | 26.81 | 51.68 | 63.29 | 50.78 | 0.66s/sent |
| 4b. Stage 2A Unified Subspace (`15k`) | 15,000 | 23.93 | 27.33 | 51.98 | 64.48 | 52.21 | **0.62s/sent** |
| 5b. **Stage 2A Orthogonal Subspace (`15k`)** | **15,000** | **23.96** | **27.92** | **52.21** | **64.96** | **55.12** | 0.63s/sent |

## Repository Structure

```text
ht-latent-mt/
├── src/
│   ├── subspace_heads.py          # Parallel S_lex and S_syn bottleneck readouts + bilateral L_orth loss
│   ├── extract_targets.py         # Deterministic Creole slot tagger ([DET:DEF], TMA, NEG) & FR pivot extractor
│   ├── train_ablation.py          # Training loop with semi-supervised has_fr masking & prefix-dropout annealing
│   ├── eval_and_probe.py          # Evaluation suite (BLEU, chrF++, Slot F1, minimal pairs, CPU latency/RAM)
│   ├── eval_baselines.py          # Zero-shot and French two-hop pivot baselines
│   ├── fetch_tico19.py            # TICO-19 tri-parallel corpus ingestion
│   └── fetch_opus_triparallel.py  # OPUS tri-parallel corpus ingestion
├── results/
│   ├── final_ablation_table.json                  # Stage 1 (3,584 pairs) FLORES-200 metrics
│   ├── stage2a_crisis/final_ablation_table.json   # Stage 2A (15,000 pairs) Crisis OOD metrics
│   ├── stage2a_crisis/qr_minimal_pairs.json       # Subspace orthogonality & minimal-pair probe metrics
│   └── stage2a_flores/final_ablation_table.json   # Stage 2A (15,000 pairs) FLORES-200 metrics
├── poster/                        # LaTeX beamerposter source and presentation PDF
└── docs/                          # Engineering record and project roadmap