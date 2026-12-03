# Progress Report: Disentangled Latent Subspaces for Haitian Creole Machine Translation (`ht-latent-mt`)

**Date:** December 1, 2026  
**Backbone:** `facebook/nllb-200-distilled-600M` (Offline CPU Deployment Target)  
**Status:** Stage 1 Locked (`results/core_3584/`) | Crisis OOD Complete | Stage 2A Pipeline Patched & Ready (`N = 15,000`)

---

## 1. Executive Summary

We completed and locked **Stage 1** (`N = 3,584` pure `en?fr?ht` tri-parallel training pairs) across all five ablation variants on both **in-domain `flores200_devtest` (`N = 1,012`)** and an **out-of-domain held-out CMU Medical/Crisis split (`N = 500`)**.

* **French Pivoting Definitively Refuted:** `2_french_pivot` degrades translation quality across every benchmark (`-0.99` BLEU in-domain, `-2.93` BLEU out-of-domain) while more than doubling CPU inference latency (`1.47s/sent` vs. `0.69s/sent`).
* **Zero-Overhead Inference Validated:** Because auxiliary subspace projections (`A_lex, B_lex, A_syn, B_syn`) are detached at inference and LoRA weights merge into the base backbone, `variant5_orthogonal` achieves **`2.45s/sent`** (`~601 MB` peak RAM) on `flores200_devtest` and **`0.69s/sent`** (`~442 MB` peak RAM) on Crisis OOD.
* **Subspace Regularization Prevents OOD Overfitting:** Standard LoRA (`variant3_lora`) overfits to formal text, dropping **`-1.43` BLEU** (`19.58` vs. `21.01`) and **`-2.68` TMA F1** (`50.43` vs. `53.11`) on held-out Medical/Crisis sentences. In contrast, `variant5_orthogonal` preserves zero-shot's full OOD BLEU (**`20.99` vs. `21.01`**) while improving OOD overall Slot F1 (`64.29` vs. `62.96`) and TMA F1 (`54.17` vs. `50.43`).

---

## 2. Locked Stage 1 Results (`results/core_3584/`)

### 2.1 In-Domain Benchmark: `flores200_devtest` (`N = 1,012`)

| Variant | BLEU | chrF++ | Slot F1 Overall | TMA F1 | Neg F1 | Post-Det (`yo`/`la`) F1 | Prenom Det (`yon`) F1 | CPU sec/sent | Peak RSS (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1_zero_shot`** | 22.21 | 49.49 | 63.47 | 69.24 | 70.39 | 55.33 | 78.05 | 9.31* | 1654.2 |
| **`2_french_pivot`** | 21.22 | 47.72 | 62.83 | 67.85 | 68.56 | 55.47 | 76.56 | 20.70* | 1249.2 |
| **`variant3_lora`** | 24.83 | **51.87** | **66.93** | **71.31** | 71.25 | **60.58** | 78.62 | 9.47* | 1543.4 |
| **`variant4_unified`** | 24.80 | **51.87** | 66.61 | 71.21 | 73.17 | 59.44 | **79.18** | **2.28** | **518.3** |
| **`variant5_orthogonal`** | **24.89** | 51.85 | 66.61 | 71.09 | **73.51** | 59.47 | 78.90 | 2.45 | 601.2 |

*\*Variants 1?3 on `flores200_devtest` were timed prior to enabling `use_cache=True` on CPU; all five variants were benchmarked under uniform `use_cache=True` settings on `crisis_heldout_test` below.*

### 2.2 Out-of-Domain Benchmark: Held-Out CMU Medical/Crisis (`N = 500`)

| Variant | Crisis BLEU | Crisis chrF++ | Slot F1 Overall | TMA F1 | Neg F1 | Post-Det F1 | Prenom Det F1 | CPU sec/sent | Peak RSS (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1_zero_shot`** | **21.01** | **47.26** | 62.96 | 53.11 | **85.29** | 50.67 | **79.14** | 0.69 | 430.2 |
| **`2_french_pivot`** | 18.08 | 42.86 | 59.59 | 46.03 | **85.29** | 51.82 | 70.00 | 1.47 | 445.5 |
| **`variant3_lora`** | 19.58 | 46.02 | 62.96 | 50.43 | 82.86 | 53.57 | 77.49 | 0.76 | 438.3 |
| **`variant4_unified`** | 20.14 | 46.83 | **65.24** | **55.46** | 83.69 | **55.76** | 77.08 | 0.83 | 440.5 |
| **`variant5_orthogonal`** | 20.99 | 46.97 | 64.29 | 54.17 | 83.45 | 54.81 | 76.29 | **0.69** | 441.8 |

---

## 3. What We Tried, What Failed, & Root-Cause Fixes

1. **DirectML GPU Training/Inference Instability $ightarrow$ Solved:**
   * *Failure:* Windows DirectML (`torch-directml`) suffered severe VRAM fragmentation and stalled kernel execution during backward passes and autoregressive decoding on the 8 GB Radeon RX 7700.
   * *Fix:* Switched training and evaluation to multi-threaded CPU (`torch.set_num_threads(8)`) with precomputed tensor caching (`data/cached_train.pt`), rolling mid-epoch checkpoints, and `use_cache=True` KV-caching during generation (`~17.8 tok/s` on CPU).
2. **Post-Nominal Determiner Stall (`59.47` vs. `60.58` LoRA) $ightarrow$ Patched for Stage 2A:**
   * *Root Cause:* Haitian Creole's singular definite determiner (`-la`, `-lan`, `-a`, `-an`, `-nan`) is conditioned by the **phonology of the preceding noun stem** (oral/nasal consonant vs. vowel). Forcing `Z_syn` to classify all 5 allomorphs separately while `L_orth` blinds `Z_syn` to lexical stems created an unsolvable phonological prediction task.
   * *Fix:* Collapsed `-la`, `-lan`, `-a`, `-an`, and `-nan` into a unified `[DET:DEF]` training class in `src/extract_targets.py` while keeping fine-grained allomorph evaluation at test time.
3. **Clitic & Homograph Extractor Edge Cases (`qr_minimal_pairs.json` Audit) $ightarrow$ Patched for Stage 2A:**
   * *Root Cause:* Auditing `tags_B` on minimal pairs revealed three deterministic extractor misses: (a) contracted `p'ap` / `pap` was not split into `[NEG:pa] + [TMA:ap]`; (b) standalone `t` after `pa` (`pa t rive`) was missed as `[TMA:te]`; and (c) the verb `"li"` (*read*, e.g., `ap li liv`) was misclassified as `[PRON_3SG]`.
   * *Fix:* Updated `tokenize_ht_with_spans` and `extract_syn_targets` in `src/extract_targets.py` and verified all three cases with unit assertions.
4. **Formal Domain Overfitting (`N = 3,584`) $ightarrow$ Patched for Stage 2A:**
   * *Root Cause:* Requiring full French pivot alignment restricted Stage 1 to `3,584` formal sentences (`FLORES-200` + `TICO-19`), causing `variant3_lora` to lose `-1.43` BLEU on conversational Medical/Crisis text.
   * *Fix:* Curated `data/stage2_pool_raw.jsonl` (`N = 15,000` deduplicated human sentences combining `3,584` tri-parallel rows with `has_fr=1` and `11,416` bilingual `en?ht` rows across OPUS `QED`/`wikimedia`/`TED2020`/`Tatoeba`, CMU Medical/Crisis, and CMU Newswire with `has_fr=0`), and patched `OrthogonalSubspaceModule` + `train_ablation.py` to mask `L_NCE` on `has_fr == 0` rows while training `L_CE + L_syn + L_orth` across all `15,000` rows.
5. **Thin-QR Single-Layer Swap (`0/6` Transfer Rate) $ightarrow$ Diagnosed:**
   * *Root Cause:* `bilateral_orthogonality_frob_A = 0.0012` and `frob_B = 0.00089` confirm strict geometric orthogonality at Layer 6, but `A_syn` is a detached 128-D readout rather than an in-line bottleneck: Sentence A's grammar persists in the 896-D null space `ker(A_syn)`, and upper decoder layers (7?12) re-read Sentence A's English encoder states via cross-attention. Proportional index stretching also smeared donor noun states onto recipient verbs.
   * *Plan:* Upgrade `src/eval_and_probe.py` in Stage 2B to run slot-aligned causal interventions with steering multiplier `alpha in {1.0, 2.0, 4.0}` across upper decoder layers `l in {5..11}`.

---

## 4. Next Steps (Stage 2 Execution Plan)

1. **Stage 2A ? Data & Extractor Scaling (`N = 15,000`, Fixed `k = 128`, LoRA `r = 16`):**
   * Precompute `data/stage2_cached_train.pt` from `data/stage2_pool_raw.jsonl` (`15,000` rows) using the patched `[DET:DEF]` and clitic extractor.
   * Train `variant3_lora`, `variant4_unified`, and `variant5_orthogonal` into `checkpoints_stage2a/` with linear prefix-dropout annealing (`0.40 -> 0.15`) and `lambda_syn = 0.25`.
   * Evaluate Stage 2A on both `flores200_devtest` (`N = 1,012`) and `crisis_heldout_test` (`N = 500`) to isolate the exact impact of `15k` multi-domain scaling and phonological decoupling.
2. **Stage 2B ? Capacity & Multi-Layer Causal Steering Sweep:**
   * Sweep bottleneck rank `k in {64, 128, 256}` and LoRA rank `r in {16, 32}` on `variant5_orthogonal` while keeping the `600M` backbone within the `< 1s?2.5s/sent` CPU deployment envelope.
   * Run slot-aligned thin-QR causal steering (`alpha in {1.0, 2.0, 4.0}`, decoder layers `5..11`) on `qr_minimal_pairs.json` and add `wmt22-comet-da` scoring for the final paper tables.
