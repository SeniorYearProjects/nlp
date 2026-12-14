# Franco (Arabizi) to Egyptian Arabic

CMP 4019 Natural Language Processing, Fall 2026, Cairo University.

Character-level sequence-to-sequence models, trained from scratch on the course dataset only, that turn Egyptian
Arabizi (`ana 3ayez a2ol`) into Egyptian Arabic script (`أنا عايز أقول`). The submitted system is an ensemble of four
Transformers fine-tuned on test-shaped pairs (Latin-only input, Arabic-only output), weighted 2:2:1:1 and decoded with
beam search, minimum-Bayes-risk reranking and Latin output letters banned.

**Final system, test-shaped records**

| Split | CER | WER |
|---|---|---|
| Dev (1,887 records, used for every decision) | 5.47% | 10.76% |
| Held-out (1,835 records, never used for a decision) | **6.40%** | 11.79% |
| Held-out, without the 5.4% of records whose reference has text missing from the input | **3.42%** | |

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
  models/lstm.py        BiLSTM encoder + LSTM decoder with Luong attention; four input-feature variants
  decoding.py           batched beam search over one model or a weighted ensemble; n-best output
  inference.py          record-level transliteration: line / sentence splitting, layout preservation, MBR
scripts/                command-line entry points (see below)
colab/                  scripts used to run stage 1 on Google Colab GPUs
kaggle/                 Kaggle kernels for stage 2: data prep, fine-tuning, evaluation, submission (kaggle/submit)
hf/                     Hugging Face model card (hf/model) and Gradio demo Space (hf/space)
reports/                test-day checklist and discussion cheat sheet
tests/                  python -m tests.test_models, python -m tests.test_vocab, python -m tests.test_text
results/                metrics of every experiment (JSON), error analyses, results/eda (special cases)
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

## Predicting the hidden test set

The final system's checkpoints go in `final/`: `transformer_big_ft.pt`, `transformer_big2_ft.pt`,
`transformer_e8d4_ft2.pt`, `transformer_base_ft.pt` and `vocab.json` (also on Hugging Face,
[karimzakzouk/franco-egyptian-arabic](https://huggingface.co/karimzakzouk/franco-egyptian-arabic), private until the
competition ends).

```
python -m scripts.make_submissions --input test.csv --out-dir submissions --only ens_ft4_w2211
```

writes `submissions/ens_ft4_w2211/ens_ft4_w2211.csv` (`ID,Egyptian`, input order) plus two spelling variants that
scored worse and should not be submitted. `ens_ft3_w311` is the fallback (3 models, 27% faster, within 0.01 CER).
On test day this runs on Kaggle's two T4s with `kaggle/submit`, one system per GPU; the steps are in
[`reports/test_day_checklist.md`](reports/test_day_checklist.md). The held-out split (1,835 records) took 54 minutes.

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
python -m scripts.demo --checkpoint $F/transformer_big_ft.pt $F/transformer_big2_ft.pt $F/transformer_e8d4_ft2.pt \
    $F/transformer_base_ft.pt --vocab $F/vocab.json --share
```

Opens a web page (and with `--share` a public link, needed on Colab) that takes Arabizi text, possibly several lines,
and shows the Arabic-script output.

The same demo runs as a Hugging Face Space on ZeroGPU (`hf/space/`, float16 copies of the four models because a
Space holds at most 1 GB). `scripts/publish_hf.py` uploads the model repo and the Space; both are private until the
competition ends.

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
