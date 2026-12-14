# Franco (Arabizi) to Egyptian Arabic

CMP 4019 Natural Language Processing, Fall 2026, Cairo University.

Character-level sequence-to-sequence models, trained from scratch on the course dataset only, that turn Egyptian
Arabizi (`ana 3ayez a2ol`) into Egyptian Arabic script (`أنا عايز أقول`). The submitted system is an ensemble of two
Conformers (Conformer v2 and a second seed) decoded with beam 4, minimum-Bayes-risk reranking and Latin output letters
banned; every digit and `,` `?` `;` `%` in the output is written in its Arabic form (`٠-٩`, `،` `؟` `؛` `٪`), as the TA
asked. The submission is a CSV with the header `ID,Egyptian`, one row per test record, in the test file's order
(see [Predicting the hidden test set](#predicting-the-hidden-test-set)). It scores 5.997% CER on the held-out split
(5.909% against answers with Arabic digits). Before it, the submitted system was an ensemble of four Transformers;
both are compared below.

## Quick start: run the final model

The trained models are in the private Hugging Face repo
[`karimzakzouk/franco-egyptian-arabic`](https://huggingface.co/karimzakzouk/franco-egyptian-arabic). Ask Karim to add
your Hugging Face account to it, then create a read token at <https://huggingface.co/settings/tokens>.

```
git clone https://github.com/SeniorYearProjects/nlp && cd nlp
pip install torch -r requirements.txt gradio

hf auth login                       # paste the read token
hf download karimzakzouk/franco-egyptian-arabic conformer_v2/conformer_v2_fp16.pt conformer_seed2/best.pt \
    conformer_v2/vocab.json --local-dir hf_model      # about 765 MB
M=hf_model
```

**Transliterate a CSV** (the test file: an ID column and a Franco column, any capitalization). The output is
`ID,Egyptian`, one row per input row, in the same order. If the CSV also has an Egyptian column, CER/WER are printed.

```
python -m scripts.predict --input test.csv --output submission.csv --vocab $M/conformer_v2/vocab.json \
    --checkpoint $M/conformer_v2/conformer_v2_fp16.pt $M/conformer_seed2/best.pt --beam 4 --alpha 0.6 --mbr \
    --arabic-only --arabic-digits --arabic-punct --pack-lines --max-len 512 --batch-tokens 80000
```

This is the competition system. It needs a GPU to be practical: about 55 minutes for 1,835 long records on one
Kaggle T4. `--batch-tokens 80000` fits a 16 GB GPU; on a 6–8 GB laptop GPU use `--batch-tokens 20000` (20 records took
81 seconds on an RTX 3060 laptop GPU). For the test day, use Kaggle instead (two T4s, nothing to install):
[`reports/test_day_checklist.md`](reports/test_day_checklist.md). A faster run, one model and greedy decoding
(6.15% instead of 6.00% held-out CER): `--checkpoint $M/conformer_v2/conformer_v2_fp16.pt --beam 1` and drop
`--alpha 0.6 --mbr`.

**Web demo** (type Franco, get Arabic; `--share` also gives a public link):

```
python -m scripts.demo --checkpoint $M/conformer_v2/conformer_v2_fp16.pt $M/conformer_seed2/best.pt \
    --vocab $M/conformer_v2/vocab.json --pack-lines --max-len 512
```

The same demo is hosted as a private Hugging Face Space:
[`karimzakzouk/franco-egyptian-arabic-demo`](https://huggingface.co/spaces/karimzakzouk/franco-egyptian-arabic-demo).

**Conformer v2 vs. 4-Transformer Final System, test-shaped records**

A single **127.4M-parameter Pre-RMSNorm Conformer** (`--pack-lines --max-len 512`, `--skeleton-v2`, length-bucketed self-NLL filtering, two-phase cosine training with a zero-label-smoothing cooldown) decoded with **greedy search** beats the 4-Transformer ensemble (333.3M parameters, beam 4 + MBR) on every overall metric while running **10.2× faster** on an NVIDIA T4 GPU.

| Split | 4-Transformer Ensemble (beam 4 + MBR) CER | 4-Transformer Ensemble WER | **Conformer v2 Single (greedy) CER** | **Conformer v2 Single WER** | Delta (CER / WER) |
|---|---|---|---|---|---|
| Dev (1,887 records, used for every decision) | 5.47% | 10.76% | **5.26%** | **10.08%** | **-0.21 pp / -0.68 pp** |
| Held-out (1,835 records, never used for a decision) | 6.40% | 11.79% | **6.15%** | **11.02%** | **-0.25 pp / -0.77 pp** |
| Held-out, without the 5.4% cut-off records (own mask: 1,735 / 1,736 recs) | 3.47% *(3.42% in v1 README)* | 8.73% | **3.28%** | **8.04%** | **-0.19 pp / -0.69 pp** |
| Held-out, without the 5.4% cut-off records (shared 1,735-rec mask) | 3.47% | 8.73% | **3.27%** | **8.03%** | **-0.20 pp / -0.69 pp** |

**Best result: two Conformers, beam 4 + MBR, test-shaped records**

A second Conformer (same recipe, seed 43 / 103, trained on 8 GPUs with `torchrun`) ensembled with Conformer v2 and
decoded with beam 4 + MBR is the best system so far. It was selected on dev; the held-out split confirms it.

| System | Decoding | Dev CER | Held-out CER | Held-out WER | Held-out CER, no cut-off (1,735) | Held-out WER, no cut-off |
|---|---|---|---|---|---|---|
| **Conformer v2 + Conformer seed 2** | **beam 4 + MBR** | **5.103%** | **5.997%** | **10.72%** | **3.109%** | **7.74%** |
| Conformer v2 + Conformer seed 2 | greedy | 5.172% | 6.048% | 10.79% | 3.189% | 7.82% |
| Conformer v2 | beam 4 | 5.182% | 6.065% | 10.93% | 3.172% | 7.94% |
| Conformer seed 2 | beam 4 + MBR | 5.193% | 6.074% | 10.94% | 3.185% | 7.96% |
| Conformer v2 | greedy | 5.255% | 6.147% | 11.02% | 3.269% | 8.03% |
| Conformer seed 2 | greedy | 5.253% | 6.155% | 11.03% | 3.283% | 8.05% |
| 4-Transformer ensemble | beam 4 + MBR | 5.465% | 6.397% | 11.79% | 3.470% | 8.73% |

Checkpoint soups, beam 8, and ensembling Phase 1 with Phase 2 did not help (all rows in
[`results/conformer_seed2/summary.json`](results/conformer_seed2/summary.json)). The seed 2 checkpoint is
`conformer_seed2/best.pt` in the Hugging Face model repo. On one Kaggle T4 the two-model beam search + MBR takes
55 minutes for the 1,835 held-out records (the single Conformer with beam 4, 26 minutes), with the same scores as on
the A100.

Full head-to-head report, architecture details, and held-out error analysis: [`reports/conformer_v2_report.md`](reports/conformer_v2_report.md).
Structured metrics and logs: [`results/conformer_v2/`](results/conformer_v2/).
Checkpoints, vocab, and full predictions on Google Drive: [franco-nlp-v2](https://drive.google.com/drive/folders/1YtLAcmgI5VkvgQcC_vI8jAApXufKXVcn?usp=drive_link) (`MyDrive/franco-nlp-v2/`).

**Stage 1, all dev records** (before the test shape was announced)

| System | Dev CER | Dev WER |
|---|---|---|
| Rules + word lexicon (baseline) | 14.31% | 29.00% |
| BiLSTM + attention, beam 4 | 9.83% | 17.97% |
| Transformer 8+4, greedy | 9.06% | 16.05% |
| Ensemble of 3 Transformers, beam 4 + MBR | 8.66% | 15.04% |

CER and WER are pooled over records (total edits / total reference characters or words). The full write-up is in
[`report.md`](report.md) ([PDF](report.pdf)); the special-case analysis is in Section 3.5 and the error breakdown in
Section 9.7. `reports/` has the test-day checklist and a discussion cheat sheet.

## What Changed vs. `arabic-only-transliteration`

The `conformer-v2` branch, now merged into `main`, diverged from `arabic-only-transliteration` (`d62a141`) with architecture, data-pipeline, training, and decoding upgrades while keeping **full backwards compatibility** with all existing Transformer/LSTM checkpoints and v1 commands.

### High-level differences

| Area | `arabic-only-transliteration` (`d62a141`) | `conformer-v2` |
|---|---|---|
| **Architecture** | 4 Pre-LN Transformers (2× 12+4 @ 768d, 8+4 @ 512d, 6+6 @ 512d), sinusoidal PE, GELU FFN, tied embeddings (**333.3M** total params) | 1 Pre-RMSNorm **Conformer** (`12+4` @ 768d, 12 heads), RoPE in self- & cross-attention, SwiGLU (`ff=2048`), depthwise Conv1d (`k=7`, SiLU) in encoder layers 0–5, untied LM head (**127.4M** params, **2.62× smaller**) |
| **Segmentation** | Sentence-split, `--max-len 400` (10.12M train segments) | Line-packed `--pack-lines --max-len 512` (5.11M train segments, ~2× longer context per segment) |
| **Rule cleaning** | Script-clean + `--skeleton-max 0.4` (8.70M kept) | Script-clean + expanded Egyptian Arabizi consonant equivalences (`--skeleton-v2 --skeleton-max 0.35 --min-skeleton-len 12`, 4.29M kept) |
| **Self-NLL filtering** | Scored all 10.1M pairs with global 5% cutoff (v1 stage 1) | `--keep` subset scoring (`score_pairs.py`) + skeleton-first then 10-bucket length-aware 5% NLL drop (`clean_pairs.py`, 4.07M kept) |
| **Training schedule** | Inverse-sqrt LR, label smoothing `0.1`, multi-stage A100 + Kaggle T4 fine-tuning | Two-phase cosine schedule on 1× A100 (~7.5 h total): 40k steps (`6e-4 -> 2e-4`, LS `0.1`, EMA `0.9997`) + 14k ultra-clean cooldown (`2e-4 -> 1e-6`, **LS `0.0`**, dropout `0.05`, EMA `0.9995`), plus `--keep-last-k` snapshots & `soup_checkpoints.py` |
| **Validation & backup** | First-N dev segments, manual syncing | `--strided-dev`, `--arabic-only-eval`, `--best-metric`, automatic Drive mirroring (`--sync-dir`), optional `--compile` |
| **Decoding & speed (T4)** | 4-model ensemble, beam 4 + MBR, 53.5 min on 1,835 held-out records (`1,194` ch/s) | Single-model pre-allocated KV-cache greedy (`--pack-lines --max-len 512`), **5.3 min** on 1,835 held-out records (**`12,142` ch/s, 10.2× faster**) |
| **Held-out accuracy** | `6.40%` CER / `11.79%` WER (`3.47%` / `8.73%` non-cut-off) | **`6.15%` CER / `11.02%` WER** (**`3.27%` / `8.03%`** on the same 1,735 non-cut-off records) |

### File-by-file changelog (`git diff --stat arabic-only-transliteration..conformer-v2`)

**Model architecture**
- `franco/models/conformer.py` *(new)* — Implements `ConformerSeq2Seq` (`RMSNorm`, `rope_tables`/`apply_rope`, `RoPEAttention` with optional `--qk-norm`, `DepthwiseConvModule` in lower encoder layers, `SwiGLU`, untied `lm_head`, and pre-allocated KV-cache `greedy()` with `banned` token masking).
- `franco/models/__init__.py` *(modified)* — Registers `"conformer": ConformerSeq2Seq` in `MODELS`.
- `franco/models/transformer.py` *(modified)* — Adds optional `banned` token masking to `TransformerSeq2Seq.greedy()` for `--arabic-only-eval`.

**Data preparation, cleaning & NLL scoring**
- `franco/data.py` *(modified)* — Adds `pack_lines=True` mode to `segment_pair()` (keeps short lines whole and packs consecutive sentences/comma clauses up to `max_len` without crossing comma boundaries).
- `scripts/prepare_data.py` *(modified)* — Adds `--pack-lines` CLI flag forwarding to `D.segment_pair()`.
- `scripts/clean_pairs.py` *(modified)* — Adds `--skeleton-v2` (Egyptian Arabizi consonant equivalence folding) and `--min-skeleton-len`; applies skeleton filtering before length-bucketed NLL filtering and records `loss_dropped`, `skeleton_v2`, and `min_skeleton_len` in `summary.json`.
- `scripts/score_pairs.py` *(modified)* — Adds `--keep` flag to score only a pre-filtered index subset while keeping `scores.npy` aligned to full corpus length (with NaN-safe quantiles/medians).

**Training & checkpoint souping**
- `scripts/train.py` *(modified)* — Adds Conformer model support and v2 training flags: `--model conformer`, `--conv-kernel`, `--conv-layers`, `--qk-norm`, `--model-max-len`, `--weight-decay`, `--schedule {invsqrt,cosine,wsd}`, `--min-lr`, `--cooldown-steps`, `--strided-dev`, `--arabic-only-eval`, `--best-metric {cer,wer,loss}`, `--compile`, `--keep-last-k`, and `--sync-dir`; logs `lr` and `dev_loss` in eval metrics and checkpoints. Runs data-parallel under `torchrun` (each rank trains on its own shard with `--max-tokens / world_size`; rank 0 evaluates and saves).
- `scripts/soup_checkpoints.py` *(new)* — Uniform or weighted averaging of same-architecture checkpoints into a single `soup.pt` with `steps` and `soup_sources` metadata.

**Decoding, inference & evaluation**
- `franco/decoding.py` *(modified)* — Extends `stepper()` to support `ConformerSeq2Seq` and adds `--prob-avg` (probability-space ensemble averaging via `logsumexp`) to `beam_nbest()` and `beam_search()`.
- `franco/inference.py` *(modified)* — Adds `pack_lines`, `mbr_temp`, and `prob_avg` to `split_for_model()`, `layout_records()`, `mbr_choice()`, and `Transliterator`, plus a fast single-model `ConformerSeq2Seq.greedy()` path.
- `scripts/evaluate.py` & `scripts/predict.py` *(modified)* — Expose `--pack-lines`, `--mbr-temp`, and `--prob-avg` CLI flags and record them in evaluation JSON outputs.
- `scripts/compare_conformer_vs_transformer.py` *(new)* — Reproducible head-to-head comparison against `ens_ft4_w2211` across dev, held-out, non-cut-off subsets, special-case groups, orthography-folded CER, aligned-line exact match, and paired record wins.

**Tests, reports & saved results**
- `tests/test_models.py` & `tests/test_text.py` *(modified)* — Add unit tests for `ConformerSeq2Seq` incremental/greedy decoding parity and `segment_pair(..., pack_lines=True)`.
- `reports/conformer_v2_report.md` *(new)* — Full Conformer v2 vs. 4-Transformer held-out evaluation report and error analysis.
- `results/conformer_v2/` *(new, 13 JSON/JSONL files)* — Data prep/cleaning summaries, Phase 1 & 2 training args and metrics curves, dev/held-out evaluation JSONs, held-out error analysis, and head-to-head comparison JSON.
- `README.md` *(modified)* — Adds headline comparison table, Google Drive checkpoint link, end-to-end Conformer v2 training/eval guide, and this branch diff summary.

## Layout

```
franco/                 library code
  text.py               normalization, sentence / clause splitting
  data.py               CSV reading, deterministic splits, line alignment, segment pairing and filtering
  vocab.py              shared character vocabulary (Franco and Arabic in one table); SentencePiece target vocabulary
  corpus.py             encoded corpus, token-bucketed batching, collation
  metrics.py            CER / WER (pooled and per-record mean) and exact match
  baselines.py          rule-based and lexicon baselines
  models/transformer.py pre-LN Transformer encoder-decoder with tied embeddings and KV-cached decoding
  models/conformer.py   Pre-RMSNorm Conformer encoder-decoder with RoPE, SwiGLU, depthwise Conv1d, and pre-allocated KV cache
  models/lstm.py        BiLSTM encoder + LSTM decoder with Luong attention; four input-feature variants
  decoding.py           batched beam search over one model or a weighted ensemble (log-prob or prob averaging); n-best output
  inference.py          record-level transliteration: line / sentence splitting, --pack-lines, layout preservation, MBR
scripts/                command-line entry points (train, prepare_data, clean_pairs, score_pairs, soup_checkpoints, evaluate, predict, compare_conformer_vs_transformer)
colab/                  scripts used to run stage 1 on Google Colab GPUs
kaggle/                 Kaggle kernels for stage 2: data prep, fine-tuning, evaluation, submission (kaggle/submit)
hf/                     Hugging Face model card (hf/model) and Gradio demo Space (hf/space)
reports/                Conformer v2 comparison report (conformer_v2_report.md), test-day checklist and discussion cheat sheet
tests/                  python -m tests.test_models, python -m tests.test_vocab, python -m tests.test_text
results/                metrics of every experiment (JSON), Conformer v2 results (results/conformer_v2/), error analyses, results/eda (special cases)
```

## Setup

Python 3.11+, PyTorch 2.x with CUDA (training and fast decoding need a GPU; the demo runs on CPU).

```
pip install torch -r requirements.txt
pip install gradio          # only for the demo
pip install matplotlib markdown sentencepiece   # charts, report PDF, word-piece experiment
```

## Reproducing the pipeline

All commands run from the repository root. Only `dataset.csv` from the course is used.

```
# 0. special cases: 17 groups of unusual records, their share of all and of test-shaped records, one example each,
#    and (with a held-out CSV and a system's output) each group's share of the character errors; ~8 min on 8 cores
python -m scripts.eda_special_cases --csv dataset.csv --out results/eda \
    --heldout heldout_testlike.csv --hyps ens_ft4_w2211.csv --clean-summary runs/clean/summary.json

# 1. split records into train / dev / test (hash of the ID, 0.6% each for dev and test), align lines,
#    pair sentences, filter, and write parquet files
python -m scripts.prepare_data --csv dataset.csv --out prepared

# 2. build the character vocabulary (min count 20) and encode the segments
python -m scripts.encode_data --prepared prepared --out cache

# 3. baselines on the dev records: identity, rules, rules + learned word lexicon
python -m scripts.eval_baselines --data prepared --out results/baselines_dev.json

# 4. models (one A100 each; times are wall clock)
python -m scripts.train --cache cache --out runs/transformer_base --max-tokens 48000 --max-steps 70000 --eval-every 2500
python -m scripts.train --cache cache --out runs/transformer_e8d4 --enc-layers 8 --dec-layers 4 --seed 2 \
    --max-tokens 48000 --max-steps 70000 --eval-every 2500
python -m scripts.train --cache cache --out runs/lstm_base --model lstm --emb 256 --hidden 512 --enc-layers 2 \
    --dec-layers 2 --dropout 0.2 --lr 1e-3 --warmup 2000 --max-tokens 32000 --max-steps 60000 --eval-every 2500

# 5. feature comparison: the same BiLSTM on 1M segments with four encoder inputs
for f in onehot embed ngram charword; do
  python -m scripts.train --cache cache --out runs/features/lstm_$f --model lstm --features $f --emb 256 --hidden 512 \
      --enc-layers 2 --dec-layers 2 --dropout 0.2 --lr 1e-3 --warmup 1000 --max-tokens 32000 --max-steps 12000 \
      --eval-every 3000 --train-limit 1000000
done

# 6. noise filtering: score every training pair with the 8+4 model, drop the 5% with the highest per-character loss,
#    then fine-tune both Transformers on the kept pairs
python -m scripts.score_pairs --checkpoint runs/transformer_e8d4/best.pt --cache cache --out runs/filter_e8d4 --drop 0.05
python -m scripts.train --cache cache --out runs/transformer_e8d4_clean --enc-layers 8 --dec-layers 4 --seed 3 \
    --max-tokens 48000 --max-steps 25000 --lr 3e-4 --warmup 1000 --eval-every 2500 \
    --keep runs/filter_e8d4/keep.npy --init runs/transformer_e8d4/best.pt
python -m scripts.train --cache cache --out runs/transformer_base_clean --seed 4 \
    --max-tokens 48000 --max-steps 25000 --lr 3e-4 --warmup 1000 --eval-every 2500 \
    --keep runs/filter_e8d4/keep.npy --init runs/transformer_base/best.pt

# 7. big Transformer (768 wide, 12 encoder + 4 decoder layers, 123M parameters) on the kept pairs, EMA weights
python -m scripts.train --cache cache --out runs/transformer_big --dim 768 --heads 12 --ff 3072 --enc-layers 12 \
    --dec-layers 4 --lr 5e-4 --warmup 4000 --max-tokens 48000 --max-steps 95000 --eval-every 2500 --ema 0.9998 \
    --keep runs/filter_e8d4/keep.npy --seed 5

# 8. score any checkpoint or ensemble on full dev records (the way the test set is scored)
python -m scripts.evaluate --vocab cache/vocab.json --records prepared/dev_records.parquet \
    --checkpoint runs/transformer_big/best.pt runs/transformer_e8d4_clean/last.pt runs/transformer_base_clean/last.pt \
    --beam 4 --alpha 0.6 --mbr --batch-tokens 240000 --out results/final_dev.json --hyps results/final_dev.jsonl

# 9. error analysis of saved hypotheses
python -m scripts.analyze_errors --records prepared/dev_records.parquet --hyps results/final_dev.jsonl \
    --out results/final_dev_errors.json

# 10. match the hidden test set (Latin-script input, Arabic-script output, transliteration only): keep pairs with
#     no Arabic in the source and no Latin in the target, drop the 5% highest-loss pairs per source-length bucket,
#     fine-tune on what is left, and score only test-shaped dev records with Latin output banned
python -m scripts.clean_pairs --prepared prepared --scores runs/filter_e8d4/scores.npy --drop 0.05 --out runs/clean
python -m scripts.train --cache cache --out runs/clean/big --dim 768 --heads 12 --ff 3072 --enc-layers 12 \
    --dec-layers 4 --lr 2e-4 --warmup 1000 --max-tokens 48000 --max-steps 20000 --eval-every 2500 --ema 0.9998 \
    --keep runs/clean/keep.npy --dev-keep runs/clean/dev_keep.npy --init final/transformer_big.pt --seed 11
python -m scripts.evaluate --vocab cache/vocab.json --records prepared/dev_records.parquet --testlike --arabic-only \
    --checkpoint runs/clean/big/best.pt runs/clean/e8d4/last.pt runs/clean/base/last.pt --beam 4 --alpha 0.6 --mbr

# 11. final cleaning used for the submitted models: drop pairs with Arabic in the source or Latin in the target, and
#     pairs whose consonant skeleton does not match the rule transliteration of the source (MSA rewrites,
#     translations); 8.7M of 10.1M segments remain. The four models were then fine-tuned on Kaggle T4s
#     (kaggle/prep, kaggle/ft_b, kaggle/ft_c) with float16 autocast and gradient accumulation
python -m scripts.clean_pairs --prepared prepared --skeleton-max 0.4 --out runs/clean

# 12. word-piece experiment (negative result): SentencePiece 8K targets, encoders initialized from the character
#     models, then the two systems' beam candidates pooled into one MBR choice or rescored by both ensembles
python -m scripts.encode_pieces --cache cache --prepared prepared --out cache_sp8k
python -m scripts.train --cache cache_sp8k --out runs/pieces/e8d4 --enc-layers 8 --dec-layers 4 --lr 7e-4 \
    --warmup 2000 --max-tokens 36000 --eval-every 2000 --ema 0.9998 --seed 32 \
    --keep runs/clean/keep.npy --dev-keep runs/clean/dev_keep.npy --init final/transformer_e8d4_clean.pt
python -m scripts.nbest --input heldout_testlike.csv --checkpoints final/transformer_big_ft.pt \
    final/transformer_big2_ft.pt final/transformer_e8d4_ft2.pt final/transformer_base_ft.pt --weights 2 2 1 1 \
    --out nb/char.pkl
python -m scripts.nbest --input heldout_testlike.csv --checkpoints runs/pieces/*/best.pt \
    --pieces cache_sp8k/pieces.model --out nb/piece.pkl
python -m scripts.combine --nbest nb/char.pkl nb/piece.pkl --sweep 0 0.1 0.25
```

`colab/chain_clean.sh` runs step 10 for all three models; `colab/chain_scratch.sh` trains another big model from
scratch on the clean pairs.

`train.py` resumes from `last.pt` in the run directory, saves `best.pt` by dev CER and writes `metrics.jsonl`.

## Conformer v2 Training, Evaluation & Prediction

The Conformer pipeline is self-contained end-to-end: teammates can reproduce the full two-phase Conformer v2 training pipeline from `dataset.csv` or download the trained checkpoints (`conformer_phase1/best.pt`, `conformer_phase2/best.pt`, `conformer_phase2/soup.pt`) and `vocab.json` directly from [Google Drive (`franco-nlp-v2`)](https://drive.google.com/drive/folders/1YtLAcmgI5VkvgQcC_vI8jAApXufKXVcn?usp=drive_link).

```
# 1. Data prep (line-packed up to 512 chars), encoding, and skeleton-v2 cleaning
python -m scripts.prepare_data --csv dataset.csv --out prepared_v2 --max-len 512 --pack-lines
python -m scripts.encode_data --prepared prepared_v2 --out cache_v2
python -m scripts.clean_pairs --prepared prepared_v2 --skeleton-v2 --skeleton-max 0.35 --min-skeleton-len 12 --out clean_v2

# 2. Phase 1 training: 127.4M Conformer, 40k steps (~5.5 h on one A100 40 GB; use --max-tokens 12000 --accum 4 on T4)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u -m scripts.train \
    --cache cache_v2 --out runs_v2/conformer_phase1 \
    --model conformer --dim 768 --heads 12 --ff 2048 --enc-layers 12 --dec-layers 4 \
    --conv-kernel 7 --conv-layers 6 --model-max-len 1024 --dropout 0.1 \
    --max-tokens 44000 --lr 6e-4 --min-lr 2e-4 --schedule cosine --warmup 2000 \
    --max-steps 40000 --label-smoothing 0.1 --ema 0.9997 \
    --log-every 100 --eval-every 2500 --save-every-min 15 \
    --dev-loss-segments 6000 --dev-decode-segments 2000 --strided-dev --arabic-only-eval \
    --keep clean_v2/keep.npy --dev-keep clean_v2/dev_keep.npy --seed 42

# 3. Phase 2 self-NLL length-bucketed noise filtering (drop top 5% per length bucket)
python -u -m scripts.score_pairs \
    --checkpoint runs_v2/conformer_phase1/best.pt --cache cache_v2 \
    --keep clean_v2/keep.npy --out nll_filter_v2 --drop 0.05 --max-tokens 160000
python -u -m scripts.clean_pairs \
    --prepared prepared_v2 --scores nll_filter_v2/scores.npy --drop 0.05 --buckets 10 \
    --skeleton-v2 --skeleton-max 0.35 --min-skeleton-len 12 --out clean_v2_ultra

# 4. Phase 2 cooldown: 14k steps, zero label smoothing (~2 h on A100), keeping last 5 eval snapshots
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -u -m scripts.train \
    --cache cache_v2 --out runs_v2/conformer_phase2 \
    --model conformer --dim 768 --heads 12 --ff 2048 --enc-layers 12 --dec-layers 4 \
    --conv-kernel 7 --conv-layers 6 --model-max-len 1024 --dropout 0.05 \
    --max-tokens 44000 --lr 2e-4 --min-lr 1e-6 --schedule cosine --warmup 500 \
    --max-steps 14000 --label-smoothing 0.0 --ema 0.9995 \
    --log-every 100 --eval-every 2000 --save-every-min 15 --keep-last-k 5 \
    --dev-loss-segments 6000 --dev-decode-segments 2000 --strided-dev --arabic-only-eval \
    --keep clean_v2_ultra/keep.npy --dev-keep clean_v2_ultra/dev_keep.npy \
    --init runs_v2/conformer_phase1/best.pt --seed 102

# 5. Optional 5-checkpoint model soup from cooldown snapshots
python -u -m scripts.soup_checkpoints \
    --checkpoints runs_v2/conformer_phase2/ckpt_*.pt --out runs_v2/conformer_phase2/soup.pt

# 6. Held-out test evaluation (1,835 test-shaped records, ~5.3 min on one T4)
python -u -m scripts.evaluate \
    --vocab cache_v2/vocab.json --records prepared_v2/test_records.parquet \
    --checkpoint runs_v2/conformer_phase2/best.pt \
    --beam 1 --arabic-only --testlike --pack-lines --max-len 512 --batch-tokens 80000 \
    --out eval_phase2_best_test_greedy.json --hyps hyps_phase2_best_test_greedy.jsonl

# 7. Reproduce head-to-head comparison against the 4-Transformer final ensemble
python -u -m scripts.compare_conformer_vs_transformer \
    --records prepared_v2/test_records.parquet \
    --transformer-csv results/submit_test/submissions/heldout_testlike/ens_ft4_w2211/ens_ft4_w2211.csv \
    --conformer-hyps hyps_phase2_best_test_greedy.jsonl \
    --transformer-dev-json results/eval_main3/eval_dev_big_big2_e8c_baseb_w2211.json \
    --transformer-test-summary results/submit_test/submissions/heldout_testlike/ens_ft4_w2211/summary.json \
    --conformer-dev-json results/conformer_v2/eval_phase2_best_dev_greedy.json \
    --conformer-test-json eval_phase2_best_test_greedy.json \
    --out results/conformer_v2/conformer_vs_transformer_comparison.json

# 8. Predict on a hidden test CSV (ID, Franco -> ID, Egyptian)
python -m scripts.predict --input test.csv --output submission.csv --vocab cache_v2/vocab.json \
    --checkpoint runs_v2/conformer_phase2/best.pt --beam 1 --arabic-only --pack-lines --max-len 512 --batch-tokens 80000

# 9. Second seed on 8 GPUs: --max-tokens stays the global batch (each rank takes max_tokens / world_size), so steps,
#    batch and schedule match the single-GPU recipe. Phase 1 took ~80 min and Phase 2 ~30 min on 8x A100 40 GB.
#    Phase 2 reuses the Phase 1 NLL filter of Conformer v2 (clean_v2_ultra).
torchrun --standalone --nproc_per_node 8 scripts/train.py --cache cache_v2 --out runs_s2/phase1 <Phase 1 flags> \
    --eval-every 5000 --keep clean_v2/keep.npy --dev-keep clean_v2/dev_keep.npy --seed 43
torchrun --standalone --nproc_per_node 8 scripts/train.py --cache cache_v2 --out runs_s2/phase2 <Phase 2 flags> \
    --keep clean_v2_ultra/keep.npy --dev-keep clean_v2_ultra/dev_keep.npy --init runs_s2/phase1/best.pt --seed 103

# 10. Two-Conformer ensemble, beam 4 + MBR (best system; the submission command)
python -m scripts.predict --input test.csv --output submission.csv --vocab cache_v2/vocab.json \
    --checkpoint runs_v2/conformer_phase2/best.pt runs_s2/phase2/best.pt --beam 4 --alpha 0.6 --mbr \
    --arabic-only --arabic-digits --arabic-punct --pack-lines --max-len 512 --batch-tokens 80000
```

Tip for Colab / Kaggle T4 GPUs (16 GB): pass `--max-tokens 11000 --accum 4` to `scripts.train` to match the A100 44K effective batch size in float16, and pass `--sync-dir /content/drive/MyDrive/franco-nlp-v2/<run>` to mirror checkpoints and logs automatically to Drive.

## Predicting the hidden test set

The final system is the two Conformers with beam 4 + MBR. Their checkpoints: the Conformer v2 Phase 2 checkpoint
(Drive folder above, or `conformer_v2/conformer_v2_fp16.pt` on Hugging Face), `conformer_seed2/best.pt`, and the
Conformer vocabulary `conformer_v2/vocab.json` (753 symbols; the Transformers' `final/vocab.json` does not fit them).

```
python -m scripts.predict --input test.csv --output submission.csv --vocab conformer_vocab.json \
    --checkpoint conformer_v2.pt conformer_seed2.pt --beam 4 --alpha 0.6 --mbr \
    --arabic-only --arabic-digits --arabic-punct --pack-lines --max-len 512
```

`--arabic-digits` writes every number with Arabic-Indic digits (`٢٠٢١`): the TA confirmed that all numbers in the
test's target column are Arabic. Scores printed with it are against references converted the same way; on the
held-out split that is 5.909% CER (5.997% for the same output with the dataset's own mix of digits).
`--arabic-punct` also writes `,` `?` `;` `%` as `،` `؟` `؛` `٪` (the TA said everything in the target is Arabic); it
moves CER by 0.02 points at most, since the model already writes Arabic punctuation 99% of the time.

On test day this runs on Kaggle's two T4s with `kaggle/submit` (final system on one GPU, single Conformer with beam 4
as the fallback on the other); the steps are in [`reports/test_day_checklist.md`](reports/test_day_checklist.md).
`kaggle/conformers` makes the float16 copies it reads (the two Conformers' weights are only on Drive and Hugging Face,
so the kernel fetches them). On the held-out split it took 55 minutes on one T4 and reproduced the 5.997% CER.

The previous four-Transformer system is still available:
`python -m scripts.make_submissions --input test.csv --out-dir submissions --only ens_ft4_w2211` (54 minutes for the
held-out split on one T4).

`scripts.predict` decodes any list of checkpoints:

```
F=final
python -m scripts.predict --input test.csv --output submission.csv --vocab $F/vocab.json \
    --checkpoint $F/transformer_big_ft.pt $F/transformer_big2_ft.pt $F/transformer_e8d4_ft2.pt $F/transformer_base_ft.pt \
    --weights 2 2 1 1 --beam 4 --alpha 0.6 --mbr --arabic-only
```

The input needs an ID and a Franco column (names are matched case-insensitively); the output is `ID,Egyptian` in input
order. If the input also has an Egyptian column, the scores are printed. To split the work over several GPUs, run
with `--shard 0/2`, `--shard 1/2`, ... and combine with `--merge part0.csv part1.csv --output submission.csv`.
On one A100 the stage 1 ensemble decoded about 3 records per second (dev records average 2,300 characters); the big
model alone with greedy decoding is about 10 times faster and 0.06 CER points worse.

## Demo

```
python -m scripts.demo --checkpoint $M/conformer_v2/conformer_v2_fp16.pt $M/conformer_seed2/best.pt \
    --vocab $M/conformer_v2/vocab.json --pack-lines --max-len 512 --share
```

(`$M` is the download folder from the quick start. For the four Transformers, pass their checkpoints and
`$F/vocab.json` and leave out `--pack-lines --max-len 512`.)

Opens a web page (and with `--share` a public link, needed on Colab) that takes Arabizi text, possibly several lines,
and shows the Arabic-script output.

The same demo runs as a Hugging Face Space on ZeroGPU (`hf/space/`, float16 copies of the two Conformers because a
Space holds at most 1 GB); `kaggle/hf_push` uploads them with the app. Both repos are private until the competition
ends. (`scripts/publish_hf.py` uploaded the earlier four-Transformer version.)

## Report PDF

```
python -m scripts.report_pdf report.md     # Markdown to PDF with headless Chrome
```

## Running on Colab

`colab/` holds what was used to train on Colab with the `colab` CLI: `bootstrap.py` (unpack code, install, fetch the
dataset), `run_and_wait.py` (start a long job from the kernel), the job chains (`chain_*.sh`), and two helpers meant to
run on the local machine as systemd user services so they survive editor restarts: `keepalive.sh` (pings the session so
Colab does not reclaim it) and `autostop.sh` (downloads results and stops the session when its chain finishes).

```
systemd-run --user --unit=franco-keepalive bash colab/keepalive.sh SESSION
systemd-run --user --unit=franco-autostop bash colab/autostop.sh SESSION chain.log chain_pattern runs/file.json ...
```
