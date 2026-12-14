# Conformer v2 vs. Four-Transformer Ensemble: Held-Out Evaluation Report

CMP 4019 Natural Language Processing, Fall 2026, Cairo University

## 1. Summary & Drop-In README Comparison

We trained a single **127.4M-parameter character-level Conformer encoder-decoder** from scratch on `dataset.csv` with line-packed long-context segmentation (`--pack-lines --max-len 512`), stricter consonant-skeleton cleaning (`--skeleton-v2`), length-bucketed self-NLL noise filtering, and a two-phase cosine schedule with a zero-label-smoothing cooldown.

Evaluated on the exact same test-shaped splits used in [`README.md`](../README.md) and [`report.md`](../report.md) (1,887 dev records and 1,835 held-out test records, identical IDs and order, with the held-out split never used for any model or decoding decision), the **single Conformer v2 checkpoint with greedy decoding** outperforms the repository's **4-Transformer ensemble (333.3M total parameters, beam 4 + MBR)** on every overall metric while running **10.2× faster** on an NVIDIA T4 GPU.

### Drop-in `README.md` table (test-shaped records)

| Split | 4-Transformer Ensemble (beam 4 + MBR) CER | 4-Transformer Ensemble WER | **Conformer v2 Single (greedy) CER** | **Conformer v2 Single WER** | Delta (CER / WER) |
|---|---|---|---|---|---|
| Dev (1,887 records, used for every decision) | 5.47% | 10.76% | **5.26%** | **10.08%** | **-0.21 pp / -0.68 pp** |
| Held-out (1,835 records, never used for a decision) | 6.40% | 11.79% | **6.15%** | **11.02%** | **-0.25 pp / -0.77 pp** |
| Held-out, without the 5.4% cut-off records (own mask: 1,735 / 1,736 recs)* | 3.47% *(3.42% in v1 README)* | 8.73% | **3.28%** | **8.04%** | **-0.19 pp / -0.69 pp** |
| Held-out, without the 5.4% cut-off records (identical 1,735-rec mask) | 3.47% | 8.73% | **3.27%** | **8.03%** | **-0.20 pp / -0.69 pp** |

*\*Cut-off records are defined identically to `scripts/eda_special_cases.py`: `len(ref.strip()) > 1.1 * len(hyp.strip())` (reference contains extra text absent from the input). Re-scoring the repository's saved `ens_ft4_w2211.csv` predictions reproduces `6.40%` overall CER, `11.79%` overall WER, `5.4%` cut-off rows (100/1,835), `52.8%` cut-off error share, and `26.03%` cut-off CER exactly, yielding `3.47%` pooled CER (`8.73%` WER) on the remaining 1,735 records (vs. `3.42%` noted in the original README). On that exact same 1,735-record subset, Conformer v2 reaches **3.27% CER / 8.03% WER** (-5.7% relative CER reduction, -8.0% relative WER reduction); on the 1,733-record intersection where neither system is cut off, it reaches **3.25% CER / 8.00% WER** vs. 3.45% / 8.69%.*

**Headline efficiency gains on NVIDIA T4 (1,835 held-out records):**

- **Parameters:** 127.4M (1 model) vs. 333.3M (4 models: 123.3M + 123.3M + 42.3M + 44.4M) — **2.62× smaller**.
- **Inference time on T4:** 315.6 s (**5.3 min**, 12,142 src chars/s) vs. 3,209.1 s (**53.5 min**, 1,194 src chars/s) — **10.17× faster**.
- **Record-level paired win rate:** Conformer v2 achieves strictly lower edit distance than the 4-Transformer ensemble on **1,164 of 1,835** held-out records (63.4% overall; **70.2% excluding 177 ties**), saving **8,185 character edits** (`208,431` → `200,246`).
- **Aligned line exact match:** Increases from **31.95%** to **34.46%** (**+2.51 pp**) across all 15,036 aligned held-out lines.

---

## 2. What Changed: Conformer v2 Architecture & Data Pipeline

All training still uses only `dataset.csv` from scratch with the exact same deterministic MD5 hash split (`seed=13`: 536,377 train / 3,357 dev / 3,213 test; 1,887 test-like dev / 1,835 test-like held-out). Five coordinated upgrades broke through the Stage 2 Transformer saturation described in Section 14 of `report.md`:

| Component | v1 Transformer Final System (`ens_ft4_w2211`) | Conformer v2 (`conformer_phase2/best.pt`) |
|---|---|---|
| Architecture | 4 Pre-LN Transformers (2× 12+4 @ 768d, 8+4 @ 512d, 6+6 @ 512d), sinusoidal PE, GELU, tied LM head | 1 Pre-RMSNorm Conformer (12+4 @ 768d, 12 heads), RoPE (self & cross attn), SwiGLU (`ff=2048`), depthwise Conv1d (`k=7`, SiLU) in encoder layers 0–5, untied LM head |
| Total parameters | 333.3M (4 checkpoints) | **127.4M** (1 checkpoint) |
| Character vocab | 550 symbols | 753 symbols |
| Segmentation | Sentence-split, `--max-len 400` (10,124,070 train segs) | **Line-packed**, `--pack-lines --max-len 512` (5,109,538 train segs; ~2× longer context per segment, 997.9M src chars) |
| Cleaning (Phase 1) | Script-clean + `--skeleton-max 0.4` → 8,700,802 segs | Script-clean + `--skeleton-v2 --skeleton-max 0.35 --min-skeleton-len 12` → 4,285,528 segs (89,781 skeleton-dropped) |
| Noise filtering (Phase 2) | Global top-5% NLL drop (biased against short segments) | **Length-bucketed (10 buckets)** Phase 1 self-NLL top-5% drop (`median_nll=0.0953`, `p95=0.2409`, 214,281 dropped) → 4,071,247 ultra-clean segs |
| Training schedule | Multi-stage A100 pretraining + Kaggle T4 fp16 fine-tuning across 4 models | Single A100 40 GB: **Phase 1** 40k steps (~5.5h, cosine `6e-4 -> 2e-4`, LS `0.1`, dropout `0.1`, EMA `0.9997`) + **Phase 2** 14k-step cooldown (~2.0h, cosine `2e-4 -> 1e-6`, **LS `0.0`**, dropout `0.05`, EMA `0.9995`) |
| Decoding | Weighted 2:2:1:1 ensemble, beam 4, alpha 0.6, MBR, Latin ban | Single model, **greedy (`beam=1`)**, Latin ban, `--pack-lines --max-len 512` |

---

## 3. Training Progression & Dev Model Selection

Every checkpoint decision was made strictly on the **1,887 test-shaped dev records** before touching the held-out split.

### Strided clean-dev learning curve (2,000 segments, Arabic-only greedy)

- **Phase 1 (40k steps, LS=0.1, `clean_v2`):** Dev CER fell monotonically from `5.779%` (step 2.5k) → `4.549%` (10k) → `4.040%` (20k) → `3.864%` (30k) → **`3.705%`** (step 40k; WER `9.235%`, dev loss `0.1282`).
- **Phase 2 (14k-step cooldown, LS=0.0, `clean_v2_ultra`):** Removing label smoothing and training on length-bucketed ultra-clean pairs reduced strided dev CER every evaluation from `3.673%` (step 2k) → `3.641%` (6k) → `3.600%` (10k) → `3.560%` (12k) → **`3.553%`** (step 14k; WER `8.859%`, dev loss `0.0537`, delta **-0.152 pp CER / -0.376 pp WER** vs. Phase 1).

### Full test-like dev comparison (1,887 records)

| System | Decoding | CER (pooled) | CER (mean) | WER (pooled) | WER (mean) | Record exact | T4 time |
|---|---|---|---|---|---|---|---|
| Stage 1: 3-Transformer Ensemble (Latin banned) | beam 4 + MBR | 5.55% | 4.33% | 10.99% | 9.92% | 0.37% | 35.7 min |
| Stage 2: **4-Transformer Ensemble (`ens_ft4_w2211`)** | beam 4 + MBR | 5.47% | 4.26% | 10.76% | 9.70% | 0.37% | 49.9 min |
| Conformer v2 Phase 1 `best.pt` (step 40k, A100 eval)* | greedy | 5.33% | 4.18% | 10.34% | 9.32% | **0.48%** | 5.2 min |
| Conformer v2 Phase 2 `soup.pt` (5-ckpt soup, steps 6k–14k) | greedy | 5.26% | 4.08% | 10.09% | 9.06% | 0.42% | 5.0 min |
| **Conformer v2 Phase 2 `best.pt` (step 14k EMA, selected)** | **greedy** | **5.26%** | **4.08%** | **10.08%** | **9.05%** | 0.37% | **4.8 min** |

*\*Re-evaluating Phase 1 `best.pt` on T4 fp16 under the reconstructed `ConformerSeq2Seq` implementation matched the original A100 bf16 evaluation to within `-0.0066 pp` CER (`5.3234%` vs. `5.3300%`) and identical exact match (`0.4769%`).*

**Why `best.pt` beat `soup.pt` on dev:** Because Phase 2's validation curve was still steadily improving from step 6k (`3.641%`) to step 14k (`3.553%`) and EMA (`0.9995`) already smoothed the weights, uniform averaging of steps 6k–14k slightly diluted the final converged weights (`5.261%` vs. `5.256%` CER; `10.095%` vs. `10.082%` WER). We therefore selected **`conformer_phase2/best.pt`** as our single final model for the held-out test check.

---

## 4. Held-Out Test Comparison (1,835 Test-Shaped Records)

The internal held-out split (`prepared_v2/test_records.parquet`, filtered with `--testlike`) contains the exact same 1,835 records (identical IDs and row order, 3,832,077 Franco characters, 3,258,072 reference Arabic characters) evaluated in `report.md` Section 9.6. It played zero part in any training or selection decision.

### Overall held-out results

| System | Params | Decoding | CER (pooled) | CER (mean) | WER (pooled) | WER (mean) | Record exact | T4 time | Throughput |
|---|---|---|---|---|---|---|---|---|---|
| Stage 1: 3-Transformer Ensemble (Latin banned) | 210.0M | beam 4 + MBR | 6.47% | 4.63% | 12.01% | 10.25% | 0.16% | 36.1 min | 1,769 ch/s |
| Stage 2: 3-Transformer Ensemble (`ens_ft3_w311`) | 210.0M | beam 4 + MBR | 6.41% | 4.57% | 11.83% | 10.08% | 0.16% | 39.2 min | 1,630 ch/s |
| Stage 2: **4-Transformer Ensemble (`ens_ft4_w2211`)** | 333.3M | beam 4 + MBR | 6.40% | 4.56% | 11.79% | 10.04% | 0.22% | 53.5 min | 1,194 ch/s |
| **Conformer v2 Phase 2 `best.pt`** | **127.4M** | **greedy** | **6.15%** | **4.36%** | **11.02%** | **9.31%** | **0.27%** | **5.3 min** | **12,142 ch/s** |
| **Gain (Conformer v2 vs. 4-Transformer Ensemble)** | **2.62× fewer** | **single greedy** | **-0.25 pp** | **-0.20 pp** | **-0.77 pp** | **-0.73 pp** | **+0.05 pp** | **10.2× faster** | **10.2× higher** |

The relative improvement on held-out test (**-0.25 pp CER / -0.77 pp WER**) is even larger than on dev (**-0.21 pp CER / -0.68 pp WER**), confirming strong generalization with zero dev overfitting.

### Held-out results excluding cut-off records

Because ~5.4% of held-out records have reference text absent from the Franco input (`len(ref.strip()) > 1.1 * len(hyp.strip())`) and contribute over half of all character edits, we compare both systems under three non-cut-off masks to rule out any selection bias:

| Non-cut-off Subset Definition | Records | 4-TF Ens CER | Conformer v2 CER | Delta CER (rel.) | 4-TF Ens WER | Conformer v2 WER | Delta WER (rel.) |
|---|---|---|---|---|---|---|---|
| Each system's own non-cut-off mask (`eda_special_cases.py`) | 1,735 / 1,736 | 3.47% | **3.28%** | **-0.19 pp** (-5.3%) | 8.73% | **8.04%** | **-0.69 pp** (-7.9%) |
| Shared baseline mask (non-cut-off under `ens_ft4_w2211`) | 1,735 | 3.47% | **3.27%** | **-0.20 pp** (-5.7%) | 8.73% | **8.03%** | **-0.69 pp** (-7.9%) |
| Shared intersection (non-cut-off under both systems) | 1,733 | 3.45% | **3.25%** | **-0.20 pp** (-5.7%) | 8.69% | **8.00%** | **-0.69 pp** (-8.0%) |

The cut-off masks overlap on 97 of 100 / 99 records (Jaccard 0.95). On clean matched documents, Conformer v2 cuts nearly **6% of all remaining character errors** and **8% of all remaining word errors** relative to the 4-Transformer ensemble.

---

## 5. Error Analysis & Special-Case Breakdown (Held-Out Test)

### 5.1 Special-case groups (`scripts/eda_special_cases.py` protocol)

| Group (held-out, 1,835 test-shaped records) | % of records | 4-TF Ens Err% | 4-TF Ens CER | Conformer v2 Err% | Conformer v2 CER | Delta CER |
|---|---|---|---|---|---|---|
| All records | 100.0% | 100.0% | 6.40% | 100.0% | **6.15%** | **-0.25 pp** |
| **Cut-off records** (reference > 10% longer than output) | 5.4% | 52.8% | 26.03% | 53.4% | **25.78%** | **-0.26 pp** |
| **All records except cut-off ones** | 94.6% | 47.2% | 3.47% | 46.6% | **3.28%** | **-0.19 pp** |
| Lines misaligned | 8.2% | 55.6% | 21.97% | 56.4% | **21.41%** | **-0.55 pp** |
| Lines match exactly | 76.4% | 32.5% | 3.01% | 32.0% | **2.85%** | **-0.16 pp** |
| Lines match without blanks | 15.4% | 11.9% | 5.16% | 11.5% | **4.79%** | **-0.37 pp** |
| Bullets and numbered lists | 18.7% | 28.3% | 8.86% | 28.5% | **8.59%** | **-0.27 pp** |
| Arabic-Indic digits in the reference | 12.6% | 8.6% | 4.86% | 8.5% | **4.64%** | **-0.22 pp** |
| Numbers written as words | 1.3% | 2.1% | 11.05% | 2.1% | **10.87%** | **-0.18 pp** |
| English sentences | 0.2% | 1.9% | 30.64% | 1.9% | **29.96%** | **-0.68 pp** |
| Emoji and symbols* | 1.3% | 0.3% | **1.82%** | 0.5% | 2.86% | +1.04 pp |

*\*The sole regression in `emoji_or_symbols` (24 records) comes from a single greedy repetition-loop outlier (`id=83287`, elongated input `'yaaaaaaah'`, +408 edits); see Section 5.4.*

### 5.2 Alignment, line-level, and orthography-folded breakdown

| Metric (held-out, 1,835 records) | 4-Transformer Ensemble | Conformer v2 | Delta |
|---|---|---|---|
| Pooled CER (raw) | 6.40% | **6.15%** | **-0.25 pp** |
| Pooled CER (orthography-folded: hamza, `ى/ي`, `ة/ه`, digits, diacritics) | 5.99% | **5.75%** | **-0.24 pp** |
| Aligned-line exact match (15,036 lines) | 31.95% | **34.46%** | **+2.51 pp** |
| Aligned-line pooled CER (15,036 lines) | 3.77% | **3.58%** | **-0.19 pp** |
| Substitutions in aligned records | 37,830 | **34,788** | **-3,042 (-8.0%)** |
| Insertions in aligned records | 34,859 | **31,475** | **-3,384 (-9.7%)** |
| Deletions in aligned records | 19,845 | 21,000 | +1,155 (+5.8%) |
| Record-level wins (all 1,835 / 1,735 non-cut-off) | 494 / 478 | **1,164 / 1,086** | **70.2% / 69.4% win rate (ex-ties)** |

**Key diagnostic takeaways:**

1. **Real transliteration gains, not orthographic luck:** Folding spelling conventions reduces CER by almost the exact same margin on both models (`0.41 pp` on 4-TF Ensemble vs. `0.40 pp` on Conformer v2), and the gap remains `-0.24 pp` after folding (`5.99%` → `5.75%`). Substitutions in aligned records drop by 8.0% (`37,830` → `34,788`) and insertions drop by 9.7% (`34,859` → `31,475`).
2. **Irreducible cut-off floor confirmed:** As in `report.md` Section 9.7, `Record 488554` (which has 171 reference characters absent from the input) stays at `29.79%` CER for Conformer v2 vs. `30.14%` for the 4-Transformer ensemble—over 53% of Conformer v2's total held-out errors sit in the 5.4% cut-off records.
3. **Top character confusions remain reference-inconsistency driven:** The largest substitutions in aligned held-out records are still `'أ'->'ا'` (1,260 vs. 1,354 in 4-TF), `'إ'->'ا'` (1,168 vs. 1,258), `'ي'->'ى'` (631 vs. 649), and Western-to-Indic digits `'0'->'٠'`, `'1'->'١'`, `'2'->'٢'` (1,387 combined vs. 1,415).

### 5.3 Qualitative examples where Conformer v2 fixes 4-Transformer ensemble errors

| Record ID | Franco input | 4-Transformer Ensemble (wrong) | Conformer v2 (exact match to reference) |
|---|---|---|---|
| 120836 | `- etkalem 3an shagrtak el 3a2leya - el atfal y3arodo shaghram el 3a2leya lba2y el fasl.` | `- اتكلم عن شجرتك العقلية - الأطفال يعرضوا شجرتك العقلية لباقي الفصل.` | `- اتكلم عن شجرتك العائلية - الأطفال يعرضوا شجرهم العائلية لباقي الفصل.` |
| 87948 | `- ta3raf 3ala kol el-ket3at b-estekhdam el-koraat el-ershadeya w-ketab "ebd2 ma3 LittleBits"` | `- تعرف على كل القطاعات باستخدام الكرات الإرشادية وكتاب "ابدأ مع ليتل بيتس"` | `- تعرف على كل القطع باستخدام الكروت الإرشادية وكتاب "ابدأ مع ليتل بيتس"` |
| 77677 | `elqotr el5argy aw elqotr elkly lmasora 2 bosa howa 2.375 bosa lkol elgdaol eltalat.` | `القطر الخارجي أو القطر الكلي لماسورة 2 بوصة هو 2.375 بوصة لكل الجدول التالت.` | `القطر الخارجي أو القطر الكلي لماسورة 2 بوصة هو 2.375 بوصة لكل الجداول التلاتة.` |
| 127730 | `Ela men yeh'moh '2'mr khatab Eltwseya da.` | `إلى من يهمه أمر خطاب هذا التوصية.` | `إلى من يهمه أمر خطاب التوصية هذا.` |

Longer line-packed context (`512` chars + RoPE) and local convolutional induction bias (`k=7` depthwise convolutions) help disambiguate Egyptian/Arabizi homographs (`el 3a2leya` → `العائلية` instead of `العقلية`, `el-koraat` → `الكروت` instead of `الكرات`), preserve agreement (`الجداول التلاتة`), and avoid word-order inversions.

### 5.4 Identified failure mode: rare greedy repetition loops

Inspecting the single regression bucket (`emoji_or_symbols`, +1.04 pp) revealed a concrete, fixable decoding failure mode: **5 of 1,835** held-out records triggered a greedy single-character repetition loop (`>= 25` identical consecutive characters absent from the reference, e.g., `id=83287` starting with `'yaaaaaaah'` generating hundreds of `'ا'` characters; `id=347754, 384346, 467169, 539347`). Together those 5 records add **+1,888 extra edits** (~0.06 pp of pooled CER) compared to 0 such loops in the 4-Transformer beam-4 + MBR ensemble. Adding a simple repetition-guard fallback (re-decoding any segment that triggers an anomalous character run with beam search or a mild repetition cap) or ensembling a second Conformer seed would recover this error cleanly without slowing down typical records.

---

## 6. Limitations & Next Steps

1. **Repetition guard / hybrid beam fallback:** Detecting anomalous character runs during greedy decoding and falling back to beam search only on flagged segments (<0.3% of records) would eliminate the 5 greedy loop outliers (~+1,888 edits) while preserving the ~10× T4 speedup.
2. **Multi-seed Conformer ensemble:** This report compares a **single** Conformer v2 model (greedy) against a **four-model** Transformer ensemble (beam 4 + MBR). Training a second Conformer seed (or combining Conformer v2 with the Stage 2 `transformer_big_ft` checkpoint via probability averaging) is a high-leverage path to push non-cut-off held-out CER toward ~3.0–3.1%.
3. **End-to-end reproducibility:** The full Conformer v2 architecture (`franco/models/conformer.py`), line-packed data prep (`scripts/prepare_data.py --pack-lines`), `skeleton-v2` cleaning (`scripts/clean_pairs.py`), subset NLL scoring (`scripts/score_pairs.py --keep`), two-phase training (`scripts/train.py`), checkpoint souping (`scripts/soup_checkpoints.py`), evaluation/prediction (`scripts/evaluate.py`, `scripts/predict.py`), and comparison utility (`scripts/compare_conformer_vs_transformer.py`) are all committed on the `conformer-v2` branch so teammates can train new seeds or architectures directly from `dataset.csv`.

---

## 7. Reproducibility & Artifacts

```bash
# Evaluate Conformer v2 Phase 2 best.pt on the 1,835 test-shaped held-out records (~5.3 min on T4)
python -u -m scripts.evaluate \
  --vocab /content/cache_v2/vocab.json \
  --records /content/prepared_v2/test_records.parquet \
  --checkpoint /content/runs_v2/conformer_phase2/best.pt \
  --beam 1 --arabic-only --testlike --pack-lines --max-len 512 --batch-tokens 80000 \
  --out /content/runs_v2/eval_phase2_best_test_greedy.json \
  --hyps /content/runs_v2/hyps_phase2_best_test_greedy.jsonl

# Reproduce the full head-to-head comparison against the 4-Transformer ensemble
python -u -m scripts.compare_conformer_vs_transformer \
  --records /content/prepared_v2/test_records.parquet \
  --transformer-csv results/submit_test/submissions/heldout_testlike/ens_ft4_w2211/ens_ft4_w2211.csv \
  --conformer-hyps /content/runs_v2/hyps_phase2_best_test_greedy.jsonl \
  --transformer-dev-json results/eval_main3/eval_dev_big_big2_e8c_baseb_w2211.json \
  --transformer-test-summary results/submit_test/submissions/heldout_testlike/ens_ft4_w2211/summary.json \
  --conformer-dev-json /content/runs_v2/eval_phase2_best_dev_greedy.json \
  --conformer-test-json /content/runs_v2/eval_phase2_best_test_greedy.json \
  --out /content/runs_v2/conformer_vs_transformer_comparison.json
```

All checkpoints, metrics JSONs, held-out hypotheses, error analyses, comparison script, and this report are backed up on [Google Drive (`franco-nlp-v2`)](https://drive.google.com/drive/folders/1YtLAcmgI5VkvgQcC_vI8jAApXufKXVcn?usp=drive_link):

- `conformer_phase1/best.pt`, `conformer_phase2/best.pt`, `conformer_phase2/soup.pt`
- `eval_phase1_dev_greedy.json`, `eval_phase2_best_dev_greedy.json`, `eval_phase2_soup_dev_greedy.json`
- `eval_phase2_best_test_greedy.json`, `hyps_phase2_best_test_greedy.jsonl`
- `error_analysis_phase2_best_test.json`, `conformer_vs_transformer_comparison.json`
- `conformer_v2_eval.patch`, `compare_conformer_vs_transformer.py`, `conformer_v2_report.md`

---

## 8. Follow-up: Beam Search, a Second Seed, and the Two-Conformer Ensemble

Both next steps from Section 6 were run. Every decoding and ensembling choice was made on the 1,887 test-like dev
records; the 1,835 held-out records were only scored afterwards. "No cut-off" is the same fixed 1,735-record mask as
Section 4 (reference at most 10% longer than the 4-Transformer output).

**Second seed.** Identical recipe and data (`clean_v2` for Phase 1, `clean_v2_ultra` for Phase 2, the Conformer v2
vocabulary), seeds 43 / 103, trained data-parallel on 8× A100 40 GB with `torchrun` (global batch still 44K tokens
per step; ~80 min for Phase 1 and ~30 min for Phase 2). Its learning curve tracked Conformer v2 within seed noise
(strided dev CER at step 40k: 3.729% vs 3.705%; after Phase 2: 3.580% vs 3.553%).

| System | Decoding | Dev CER | Held-out CER | Held-out WER | No cut-off CER | No cut-off WER |
|---|---|---|---|---|---|---|
| **Conformer v2 + seed 2** | **beam 4 + MBR** | **5.103%** | **5.997%** | **10.72%** | **3.109%** | **7.74%** |
| Conformer v2 + seed 2 | beam 4 | 5.105% | 5.997% | 10.72% | 3.110% | 7.75% |
| Conformer v2 + seed 2, probability average | beam 4 + MBR | 5.110% | 5.995% | 10.73% | 3.111% | 7.76% |
| Conformer v2 + seed 2 | greedy | 5.172% | 6.048% | 10.79% | 3.189% | 7.82% |
| Conformer v2 | beam 4 | 5.182% | 6.065% | 10.93% | 3.172% | 7.94% |
| Conformer v2 | beam 4 + MBR | 5.177% | 6.068% | 10.93% | 3.174% | 7.94% |
| Conformer seed 2 | beam 4 + MBR | 5.193% | 6.074% | 10.94% | 3.185% | 7.96% |
| Conformer v2 soup | beam 4 + MBR | 5.198% | 6.078% | 10.96% | 3.187% | 7.97% |
| Conformer v2 | greedy | 5.255% | 6.147% | 11.02% | 3.269% | 8.03% |
| Conformer seed 2 | greedy | 5.253% | 6.155% | 11.03% | 3.283% | 8.05% |
| 4-Transformer ensemble | beam 4 + MBR | 5.465% | 6.397% | 11.79% | 3.470% | 8.73% |

Findings:

- **Beam search removes the repetition loops.** All three greedy systems (each seed and their ensemble) loop on the
  same 5 records from Section 5.4; none of the beam-search systems does. Beam 4 alone takes Conformer v2 from 6.147%
  to 6.065% held-out CER.
- **The second seed is an equal, and the pair is better than either.** Greedy ensembling gains 0.10 pp held-out CER
  over one model; with beam 4 the ensemble reaches 5.997% (3.109% without cut-off records), 0.40 pp below the
  4-Transformer ensemble and 0.15 pp below the greedy Conformer v2.
- **No gain from** MBR over plain beam 4 (≤0.003 pp), beam 8 over beam 4 (dev 5.176% vs 5.177%), checkpoint soups,
  ensembling Phase 1 with Phase 2 (dev 5.202%), or probability averaging.

The two-model beam search is far slower than single-model greedy decoding (about 25 minutes for the held-out split on
an A100 shared with seven other jobs) and still has to be timed on Kaggle T4s. If it does not fit, Conformer v2 with
beam 4 (6.065%) and the greedy two-model ensemble (6.048%) are faster fallbacks that both beat the greedy submission.

Metrics for every row: [`results/conformer_seed2/summary.json`](../results/conformer_seed2/summary.json); held-out
hypotheses of the selected system: `results/conformer_seed2/ens_tm_s2best_beam4_mbr_test.jsonl`. The seed 2
checkpoint is `conformer_seed2/best.pt` in the private Hugging Face model repo `karimzakzouk/franco-egyptian-arabic`.
