# Franco (Arabizi) to Egyptian Arabic Script

CMP 4019 Natural Language Processing, Fall 2026, Cairo University

Team 6:

| Name | ID |
|---|---|
| Karim Farid | 9230673 |
| Amira Khalid | 9230245 |
| Mazen Hatem | 9230715 |
| Alyaa Ali | 9230590 |

## 1. Summary

We built a system that converts Egyptian Arabizi (Latin letters and digits, e.g. `ana 3ayez a2ol`) into Egyptian Arabic
script (`أنا عايز أقول`) while keeping the dialect. Everything is trained from scratch on the provided `dataset.csv`;
no external data and no pretrained models are used.

The work has four stages. Stage 1 (Sections 3 to 8) built and compared the representations and models on all records.
Stage 2 (Section 9) adapted the best models to the shape of the hidden test set once it was announced: Latin-script
input only, Arabic-script output only, English words transliterated. Stage 3 (Section 10) replaced the four
Transformers with a character-level Conformer trained on longer, more strictly cleaned segments. Stage 4 (Section 11)
trained wider Conformers and a second encoder type, the E-Branchformer, on 8-GPU cloud machines and combined the
strongest of them.

The final system is an equal-weight ensemble of three character-level encoder-decoders: a 1,280-wide Conformer with
QK-norm (about 363M parameters), a 1,024-wide E-Branchformer (about 303M) and a 1,280-wide E-Branchformer (about
477M). Their next-character log-probabilities are averaged inside one beam search (beam 4) with a ban on Latin output
letters, the final beam is reranked by minimum Bayes risk (MBR), and digits and punctuation are written in their
Arabic forms (Section 12). The public Kaggle leaderboard, which ranks by CER, gives it **0.01689**, which places it
second (the leader is at 0.01635). It replaced an earlier six-model ensemble (0.01728), four of whose six
checkpoints were lost with the machines that trained them (Sections 11.1 and 12).

| System | Held-out CER (1,394 test-shaped records whose lines match) | Public Kaggle score |
|---|---|---|
| **Final: three-model ensemble (stage 4)** | **2.1365%** | **0.01689** |
| Best single model: 1,280-wide Conformer with QK-norm (stage 4) | 2.2505% | |
| Six-model ensemble (stage 4, superseded) | 2.2172% | 0.01728 |
| Two Conformers (stage 3) | 2.4185% | 0.01817 |

Before stage 4, the systems were compared on all test-shaped records:

| Test-shaped records | Stage 3 system (two Conformers) CER | WER | Stage 2 system (four Transformers) CER | WER |
|---|---|---|---|---|
| Dev split (1,887 records, used for all model selection) | 5.10% | 9.79% | 5.47% | 10.76% |
| Held-out test split (1,835 records, not used for any stage 1 to 3 decision) | **6.00%** | **10.72%** | 6.40% | 11.79% |

On all dev records, the stage 1 system cut character errors by 40% compared with the simplest working baseline (rules
plus a word lexicon, 14.31% to 8.66% dev CER). Most of what remains is either orthographic variation the references
themselves are inconsistent about, or text that is present in the Arabic reference but missing from the Arabizi input
(Sections 8 and 9.5).

A special-case analysis of all 542,947 records (Section 3.5) sorts the unusual records into 17 groups, measures how
much of the data and of the stage 2 system's error each one is, and gives each a rule: keep it, normalize it, or leave
it out of training. The largest error source is not a transliteration problem: 5.4% of held-out records have an Arabic
reference with text the Franco input never had, and they cause 53% of all character errors. On the other 94.6% the
stage 2 system's CER is 3.47% (Section 9.7) and the stage 3 system's is 3.11%, about one character error in 32
(Section 10.2). On the 1,394 held-out records whose Franco and Arabic lines match one to one, as the TA said the test
lines do, the final system's CER is **2.14%**, about one character error in 47 (Section 11.8). Leakage checks
(Sections 10.3 and 11.6) found no held-out or Kaggle test record duplicated in training.

## 2. Pipeline

| # | Phase | What happens | Code |
|---|---|---|---|
| 0 | Special-case analysis | find, size and set a rule for each group of unusual records | `scripts/eda_special_cases.py` |
| 1 | Split | records split by hashed ID: train 98.8%, dev 0.6%, test 0.6% | `franco/data.py` |
| 2 | Preprocessing | NFC, line alignment, sentence and clause pairing, filtering | `scripts/prepare_data.py` |
| 3 | Encoding | one character vocabulary (550 symbols) for both scripts, id arrays | `scripts/encode_data.py` |
| 4 | Baselines | identity, rules, rules + word lexicon | `franco/baselines.py` |
| 5 | Feature study | BiLSTM with four encoder input representations | `franco/models/lstm.py` |
| 6 | Models | BiLSTM + attention; Transformers 6+6 and 8+4 | `franco/models/`, `scripts/train.py` |
| 7 | Noise filtering | score every pair with the 8+4 model, fine-tune on the kept 95% | `scripts/score_pairs.py` |
| 8 | Big model | Transformer 12+4, 768 wide, on the filtered data, EMA weights | `scripts/train.py` |
| 9 | Decoding | beam search, ensembles, MBR; record-level inference that keeps the layout | `franco/decoding.py`, `franco/inference.py` |
| 10 | Evaluation | full dev records, error analysis, model selection | `scripts/evaluate.py`, `scripts/analyze_errors.py` |
| 11 | Test-shaped cleaning | drop pairs with Arabic in the source, Latin in the target, or a non-matching consonant skeleton | `scripts/clean_pairs.py` |
| 12 | Fine-tuning | four Transformers fine-tuned on the cleaned pairs, float16 on T4 GPUs | `scripts/train.py`, `kaggle/ft*/` |
| 13 | Line packing and stricter cleaning | consecutive sentences packed up to 512 characters; extended consonant skeleton; NLL filter per length bucket | `scripts/prepare_data.py --pack-lines`, `scripts/clean_pairs.py` |
| 14 | Conformer | 12+4 Conformer, two training phases, second seed on 8 GPUs | `franco/models/conformer.py`, `scripts/train.py` |
| 15 | Wider models and E-Branchformers | 1,024- and 1,280-wide Conformers (QK-norm at 1,280) and E-Branchformers with a joint CTC loss, same two phases, on 8-GPU machines | `franco/models/conformer.py`, `scripts/train.py`, `scripts/h100/` |
| 16 | Submission | three-model ensemble (1,280-wide Conformer with QK-norm, 1,024- and 1,280-wide E-Branchformers) with equal weights in one beam search, beam 4 + MBR, Latin output banned; Arabic-Indic digits and Arabic punctuation, including `٪` | `scripts/predict.py`, `scripts/h100/` |

Stage 1 training ran on single NVIDIA A100 40 GB GPUs on Google Colab; stage 2 ran on two NVIDIA T4 16 GB GPUs per
Kaggle session; stage 3 ran on an A100 (Conformer v2) and 8 A100s (second seed), with submissions on Kaggle T4s;
stage 4 trained and decoded on AWS spot instances with 8 NVIDIA H100 GPUs each, and later 8 NVIDIA B300 GPUs each
(Sections 11.1 and 11.8).

## 3. Data

### 3.1 Splits

`dataset.csv` has 542,947 records (`ID, Franco, Egyptian`). A record is usually a whole multi-line document: dev
records average 2,284 Franco characters. We split by an MD5 hash of the ID (seed 13), which is deterministic and
independent of row order:

| Split | Records | Training segments | Source characters |
|---|---|---|---|
| train | 536,377 | 10,124,070 | 991.1 M |
| dev | 3,357 | 62,982 | 6.1 M |
| test (held out) | 3,213 | 60,907 | 5.9 M |

Dev was used for every decision (checkpoints, architectures, decoding settings, ensembles). The internal test split was
scored only after each stage's choices had been made on dev, to get an unbiased estimate. Stage 4 is the exception: it
chose its ensembles on 1,394 records of this split, and the public Kaggle score served as the independent check
(Sections 11.4 and 11.8).

### 3.2 Observations that shaped the design

- **Line structure.** In 69.2% of records the Franco and Arabic texts have the same number of lines, in 19.5% they
  match after dropping blank lines, and in 11.3% they do not match at all. Inspecting the mismatched records showed
  the Arabic side often contains whole lines that are absent from the Franco side (Section 8.2), so these records cannot
  be used as aligned training pairs and also bound the achievable CER.
- **Arabizi conventions.** Digits stand for Arabic letters (`2` ء/ق, `3` ع, `5` خ, `6` ط, `7` ح, `8` ق/غ, `9` ص);
  an apostrophe after a digit marks the dotted letter (`3'` غ, `7'` خ, `6'` ظ, `9'` ض). Spelling is free: `3ayez`,
  `3ayz` and `3aiz` are all `عايز`, and `el`, `il`, `al` are all the article `ال`.
- **Mixed content.** Inputs contain English words and names, URLs, numbers, bullets and symbols, and occasionally
  lines already written in Arabic script. The references mostly keep URLs and Latin acronyms, write numbers in either
  Western or Arabic-Indic digits, and sometimes translate English terms instead of transliterating them.
- **Some targets drift to Modern Standard Arabic.** A minority of pairs are paraphrases rather than transliterations
  (examples in Section 3.4). These look like artefacts of how the data was produced.

### 3.3 Preprocessing and normalization

| Step | Choice | Why |
|---|---|---|
| Unicode | NFC on the Franco side; outputs are NFC (the Arabic references are already NFC: 0 of 150,000 change) | one code point per character |
| Case | kept | capitals mark names, acronyms and English words that are passed through or transliterated differently |
| Digits | kept as characters | they are letters in Arabizi (`3`, `7`, `2`, ...) and also real numbers; the model decides from context |
| Punctuation and whitespace | kept | the target uses Arabic punctuation (`؟`, `،`) learned from data; line breaks and spacing are part of the output |
| Spelling variants | not normalized | normalizing `3ayz`/`3ayez` would need a dictionary; a character model learns the mapping from all variants |
| Line alignment | pair lines when counts match exactly or after removing blank lines; skip mismatched records for training | avoids teaching the model to hallucinate missing text |
| Segmentation | split paired lines into sentences on `. ! ? ؟` when both sides have the same number of sentences; lines over 400 characters are split on commas the same way | shorter, well aligned training pairs; same splitting is reused at inference |
| Filtering | drop pairs with an empty side (3,591), over 400 characters (10,609), or target/source length ratio outside 0.45 to 1.5 for sources of 15+ characters (15,432); a check for model chatter (e.g. "Here is the transliteration") found none | removes broken alignments cheaply |
| Tokenization | characters, one vocabulary for both scripts: the 546 characters seen at least 20 times in a 3M-segment sample, plus 4 special symbols | Arabizi spelling varies too much for words (Section 4.2); a shared table lets the input and output embeddings be tied |
| Unknown characters | rare symbols become `<unk>`; at inference the source's unknown characters are copied back in order where the model outputs `<unk>` | keeps emoji and rare symbols (138 such characters in the whole dev set) |

### 3.4 Model-based noise filtering

After training the 8+4 Transformer, we scored all 10.1M training pairs with its per-character loss (998 s on one
A100). The median loss is 0.104 nats per character; the 95th percentile is 0.353 and the 99th 0.704. We dropped the 5%
with the highest loss and kept 9,617,866 pairs.

| Band | Example source | Example target | Verdict |
|---|---|---|---|
| worst 1% (loss 0.96) | doss 3ala logo el Apple fe el rone el awly 3ala el yemeen ... | انقر على شعار Apple في الركن الأيسر العلوي كما هو موضح في الصورة أدناه | MSA paraphrase, and "right" became "left" |
| worst 1% (loss 0.85) | Part 3azef ll piano - 12 saf7a | جزء مصاحب للبيانو - ١٢ صفحة | translation, not transliteration |
| just dropped (loss 0.39) | 2roh mara wara eltanya. | اقرأه مرة تلو الأخرى. | MSA rewrite |
| just dropped (loss 0.43) | - Tayeb, aywa 7a2dar gay. | - طيب، ايوا حاضر جاي. | valid, short |

The worst percent is almost all mismatched pairs, but near the 5% cut about half of the dropped pairs are valid short
lines: per-character loss is higher for short segments because the model has less context (dropped pairs average 75
source characters against 99 for kept ones). Fine-tuning both medium Transformers for 25K more steps on the kept pairs
lowered dev CER (Section 7), but we did not run a control that continues training on all pairs, so that gain mixes
filtering with extra training. A length-aware threshold would be the next refinement.

### 3.5 Special cases: a human transliterator against a rule-following agent

A human transliterator handles every unusual record by judgment: they notice that the Franco text stops halfway and do
not invent the rest, they decide case by case whether `4 ayam` should be `4 أيام` or `أربعة أيام`, and they know
whether the reader wants English words translated or spelled out. Our system is an agent that follows rules. Part of
the rules are explicit (what goes into training, what the decoder may emit), and the rest the model learns from the
training pairs. Whatever is inconsistent in those pairs, the model learns as noise. Our job is therefore not to map
inputs to outputs by hand but to find every kind of special case, measure how often it occurs, and give the agent one
rule for it.

`scripts/eda_special_cases.py` scans all 542,947 records and flags 17 groups of special cases. The hidden test set has
the same distribution as `dataset.csv` restricted to test-shaped records (Latin-only input, Arabic-only output), which
are 309,470 records (57.0%). The second percentage column is therefore the one that predicts how often a case appears
in the test set. Full counts, one example record per group and the charts are in `results/eda/`.

| Group | What it is | % of all records | % of test-shaped records | Rule |
|---|---|---|---|---|
| Lines match exactly | same number of lines on both sides | 69.2% | 76.7% | pair line by line |
| Lines match without blanks | same count once blank lines are dropped | 19.5% | 16.4% | drop blank lines, then pair |
| Lines misaligned | different number of non-blank lines | 11.3% | 6.9% | leave out of training (Section 3.3) |
| ... Arabic has extra lines | titles or paragraphs with no Franco counterpart | 10.3% | 6.3% | same; cannot be recovered at test time |
| ... Arabic has fewer lines | merged or dropped lines | 1.1% | 0.6% | same |
| Arabic letters in the Franco input | partly converted inputs | 17.1% | 0.0% | drop those segments: test input is Latin only |
| Latin letters in the Arabic target | English words, names, URLs kept in Latin | 33.0% | 0.0% | drop those segments and ban Latin output |
| URL or e-mail | links in the input | 5.1% | 0.0% | none needed: references keep links in Latin, so no test-shaped record has one |
| Real numbers in the input | digits that are numbers, not letters | 76.8% | 70.6% | keep digits as characters; the model tells `3` the number from `3` the letter |
| Numbers written as words | input has a number, reference has no digit at all (`4 ayam` to `أربعة أيام`) | 1.0% | 1.2% | no special rule: the model follows the majority and keeps digits |
| Arabic-Indic digits | reference writes `٢٠٢١` instead of `2021` | 11.8% | 13.5% | the TA confirmed the test answers write every number this way, so the submission converts all digits (Section 12) |
| English sentences | 3 or more English function words in the input | 1.0% | 0.3% | keep; English is spelled out in Arabic letters as the task requires |
| Bullets and numbered lists | lines starting with `-`, `*` or `1.` | 23.1% | 19.8% | keep; markers are copied |
| Emoji and symbols | `☛`, `➔`, emoji | 1.1% | 1.3% | keep; copied back through `<unk>` (Section 3.3) |
| Short-vowel marks in the reference | almost all tanween on adverbs (`جداً`, `أيضاً`), 2.3 marks per 1,000 characters | 83.3% | 82.5% | keep; learned per word |
| Model chatter | `In Arabizi:` left in the text | 4 records | 0 | ignore |
| Empty side | | 12 records | 0 | drop |

Two more groups are found at the level of sentence pairs rather than records: targets rewritten into Modern Standard
Arabic or translated instead of transliterated (351,549 segments, 3.9% of the test-shaped segments, removed by the
consonant-skeleton check in Section 9.2), and pairs with an implausible length ratio (Section 3.3).

The decisions follow the TA's guideline: a group that is frequent in the test-shaped data gets a rule the model can
learn from consistent examples, and a group that is rare or absent there is either removed from training or left to
the majority behaviour. Numbers written as words are a good example. They are 1.0% of the records (`Ba2alhom 4 ayam`
to `بقالهم أربعة أيام`, record 190), the references write the same numbers as digits far more often, so we add no rule
and the model writes digits. Even a perfect rule for this group could remove at most its 2.1% share of the stage 2
system's errors (Section 9.7), about 0.13 CER points.

Some choices cannot be made into rules because the references themselves disagree from word to word. The references
put a hamza on 80.9% of word-initial alefs (excluding the article `ال`) and write a word-final `ة` rather than `ه` in
80.6% of the cases. In both, the remaining fifth is not a rule but the same words spelled the other way by other
writers. A human writer picks one habit; the model can only follow the majority per word, and rewriting its output in
either direction made CER worse (Section 9.5).

| Situation | What a human would do | What our agent does |
|---|---|---|
| The Arabic reference has a title the Franco input lacks | notice it and not invent it | cannot know the title exists; trained only on aligned pairs, so it never invents text |
| `el meeting` | transliterate, as the task asks | Latin output is banned, Latin targets are out of training, so it writes `الميتنج` |
| `4 ayam` | either `4 أيام` or `أربعة أيام` | the majority rule: digits stay digits |
| hamza on alef | one personal habit, applied consistently | the references' majority, word by word |
| reference rewritten in MSA | keep the dialect | pairs whose consonant skeleton differs from the input are removed, so it learns the dialect |

![Special cases in dataset.csv](results/eda/special_cases.png)

## 4. Feature representations

### 4.1 Four encoder inputs on the same BiLSTM

To compare representations under identical conditions we trained the same BiLSTM encoder-decoder (Section 5.2) on the
first 1M training segments for 12K steps, changing only what the encoder reads for each character:

1. **One-hot** character vectors (550 dimensions, not trained).
2. **Learned character embeddings** (256 dimensions).
3. **Character + n-gram embeddings**: the character embedding plus hashed embeddings of the bigram and trigram ending at
   that character (2^18 buckets each), summed.
4. **Character + word embeddings**: the character embedding concatenated with a hashed embedding (2^20 buckets, 128
   dimensions) of the whole space-delimited word the character belongs to, so every character also sees its word.

| Encoder input | Dev CER | CER (mean) | WER |
|---|---|---|---|
| One-hot | 11.42% | 9.11% | 21.89% |
| Learned character embedding | 10.93% | 8.62% | 20.68% |
| Character + n-gram | **10.86%** | **8.53%** | **20.63%** |
| Character + word | 10.90% | 8.57% | 20.73% |

Greedy decoding on all dev records. ![Dev curves of the four feature variants](results/figures/feature_curves.png)

Learned embeddings are clearly better than one-hot inputs (0.5 CER points; the one-hot model also converges more
slowly). Adding n-gram or word identity on top of character embeddings changes the result by less than 0.1 point, which
is within run-to-run noise: a bidirectional LSTM already builds this local context from the character sequence. The
Transformers use learned character embeddings (tied between encoder input, decoder input and output layer) plus
sinusoidal positions, and get their context from self-attention, which is consistent with this result.

### 4.2 Character level versus word level

Word-level representations face two problems here. First, Arabizi has no fixed spelling, so the Franco vocabulary is
much larger than the Arabic one and many test words never appear in training with that exact spelling. Second, many
words map to different Arabic forms depending on context (`2ayam` can be `أيام` or `قيم`). Our word-level system, a
lexicon mapping each Franco word to its most frequent Arabic word (learned from 2M segment pairs with equal word
counts) with character rules as a fallback, reaches 14.31% CER and 29.0% WER. Character-level sequence-to-sequence
models handle unseen spellings and use the whole sentence as context: 10.9% for the small BiLSTM above and 8.66% for the
final system. Feeding word identity into a character model (variant 4) did not help either. We conclude that
character-level modelling with sentence context is the better fit for this task.

## 5. Models

### 5.1 Baselines

| Baseline | Dev CER | WER |
|---|---|---|
| Identity (copy the input) | 95.67% | 105.18% |
| Rules: digit letters, digraphs (`sh`, `kh`, `3'`), vowels by position, article and conjunction prefixes, Arabic punctuation, pass-through for URLs, acronyms and Arabic text | 28.11% | 72.58% |
| Rules + word lexicon (Section 4.2) | 14.31% | 29.00% |

### 5.2 BiLSTM encoder-decoder with attention

Two-layer bidirectional LSTM encoder (512 units per direction), two-layer LSTM decoder (512 units) initialized from the
mean encoder state, Luong dot-product attention, dropout 0.2, 17.0M parameters. Trained on all 10.1M segments for 60K
steps with batches of 32K characters (learning rate 1e-3).

### 5.3 Transformer encoder-decoder

Pre-layer-norm Transformer, 8 attention heads (12 for the big model), GELU feed-forward layers, sinusoidal positions,
dropout 0.1, one embedding matrix shared by the encoder input, decoder input and output projection. Three sizes:

| Model | Width | Encoder + decoder layers | Parameters |
|---|---|---|---|
| Transformer 6+6 | 512 | 6 + 6 | 44.4 M |
| Transformer 8+4 | 512 | 8 + 4 | 42.3 M |
| Big Transformer | 768 | 12 + 4 | 123.3 M |

Moving layers from the decoder to the encoder (8+4) gave a slightly better model than 6+6 at the same cost, and decodes
faster because decoding is sequential only in the decoder. The big model follows the same shape.

### 5.4 Training

- AdamW (betas 0.9 / 0.98, weight decay 0.01), inverse-square-root learning rate with warmup (peak 7e-4 for the
  medium Transformers, 5e-4 for the big one, 1e-3 for the BiLSTM), gradient clipping at 1.0, label smoothing 0.1.
- Batches are bucketed by length to about 48K characters (32K for the BiLSTM) to keep padding low; bf16 mixed
  precision.
- Every 2,500 steps: dev loss on 4,000 dev segments and greedy CER/WER on 600 dev segments; the checkpoint with the best
  dev CER is kept as `best.pt` and a resumable `last.pt` is written every 10 to 20 minutes.
- The big model keeps an exponential moving average of its weights (decay 0.9998); the average is what is evaluated
  and saved.

| Run | Steps | Wall clock (A100) | Throughput |
|---|---|---|---|
| BiLSTM | 60K | about 1 h | |
| Transformer 6+6 | 70K | about 3.8 h | |
| Transformer 8+4 | 70K | 3.4 h | 220K target characters/s |
| 6+6 and 8+4 fine-tuning on filtered data (lr 3e-4) | +25K each | about 1.3 h each | |
| Big Transformer, filtered data | 95K | about 10 h | 104K target characters/s |

![Dev loss and dev segment CER during training](results/figures/training_curves.png)

The dev loss (left) separates the models clearly: big < 8+4 < 6+6 < BiLSTM, and both fine-tuned models drop below their
parents. The big model was still improving when we stopped at 95K steps.

## 6. Decoding

- **Record-level inference.** Each record is split into lines; blank lines, indentation and line breaks are copied
  through, so the output always has the input's layout. Lines are split into sentences (and, beyond 400 characters, at
  commas and spaces) exactly as in training, decoded in length-sorted batches, and joined back with their original
  separators.
- **Beam search** with GNMT length normalization (alpha 0.6), batched over sentences and beams, with cached keys and
  values. We made it 1.4 times faster (identical CER) by not reordering the encoder-side caches between beam steps and
  encoding each sentence once instead of once per beam.
- **Ensembles** average the members' log-probabilities at every step (optionally weighted).
- **MBR reranking** picks, among the final beam hypotheses, the one with the lowest expected edit distance to the
  others, weighted by their probabilities. This targets CER directly.

Decoding choices on the first 600 dev records (8+4 model):

| Decoding | CER | CER (mean) | WER | Time |
|---|---|---|---|---|
| Beam 4 | 10.055% | 7.789% | 16.916% | 133 s |
| Beam 4 + MBR | **10.039%** | **7.780%** | **16.911%** | 137 s |
| Beam 8 | 10.073% | 7.796% | 16.947% | 245 s |
| Beam 8 + MBR | 10.121% | 7.847% | 16.991% | 229 s |

Beam 4 is better than beam 8, so all final settings use beam 4; MBR helps slightly and costs almost nothing.

## 7. Results

All numbers are on the 3,357 full dev records, scored the way the test set is: CER and WER pooled over all records
(total edits / total reference characters or words), the mean of per-record CER, and exact match of whole records.
Whole records are long documents, so record exact match stays below 0.5% for every system; Section 8 reports exact
match per line instead.

| System | Decoding | CER | CER (mean) | WER | Record exact match |
|---|---|---|---|---|---|
| Identity | | 95.67% | 97.35% | 105.18% | 0.03% |
| Rules | | 28.11% | 26.49% | 72.58% | 0.03% |
| Rules + word lexicon | | 14.31% | 11.96% | 29.00% | 0.06% |
| BiLSTM | greedy | 10.05% | 7.76% | 18.38% | 0.06% |
| BiLSTM | beam 4 | 9.83% | 7.52% | 17.97% | 0.03% |
| Transformer 6+6 | greedy | 9.15% | 6.92% | 16.24% | 0.15% |
| Transformer 8+4 | greedy | 9.06% | 6.84% | 16.05% | 0.21% |
| Transformer 8+4 | beam 4 | 8.99% | 6.75% | 15.85% | 0.21% |
| 6+6 + 8+4 ensemble | beam 4 | 8.93% | 6.68% | 15.69% | 0.21% |
| 6+6 + 8+4 + BiLSTM ensemble | beam 4 | 9.02% | 6.76% | 15.99% | 0.27% |
| 6+6 fine-tuned on filtered data (final checkpoint) | greedy | 8.91% | 6.68% | 15.63% | 0.24% |
| 8+4 fine-tuned on filtered data (final checkpoint) | greedy | 8.83% | 6.62% | 15.42% | 0.15% |
| Both fine-tuned models (dev-selected checkpoints) | beam 4 | 8.76% | 6.52% | 15.26% | 0.24% |
| Big Transformer, 70K steps | greedy | 8.84% | 6.62% | 15.41% | 0.30% |
| Big Transformer, 70K steps | beam 4 | 8.79% | 6.56% | 15.31% | 0.33% |
| Big Transformer, 90K steps (EMA) | greedy | 8.72% | 6.52% | 15.12% | 0.33% |
| Big (70K) + both fine-tuned (dev-selected checkpoints) | beam 4 | 8.73% | 6.50% | 15.17% | 0.27% |
| same, weights 2:1:1 | beam 4 | 8.72% | 6.50% | 15.16% | 0.30% |
| same | beam 4 + MBR | 8.72% | 6.49% | 15.19% | 0.27% |
| **Final: big (90K) + both fine-tuned (final checkpoints)** | **beam 4 + MBR** | **8.66%** | **6.43%** | **15.04%** | 0.30% |
| Final system on the held-out test split | beam 4 + MBR | 8.31% | 6.06% | 14.55% | 0.19% |

Findings:

- Every neural model beats the strongest rule-based system by a wide margin, and Transformers beat the BiLSTM by about
  1 CER point (they also took about 3.5 times longer to train).
- Ensembling helps only when members are of similar quality: adding the weaker BiLSTM to the two Transformers made the
  ensemble worse (8.93% to 9.02%).
- For the fine-tuned models the last checkpoint was better than the one picked by the 600-segment dev check (8.83% vs
  8.85% and 8.91% vs 8.99%), so the final ensemble uses the last checkpoints; the noisy 600-segment check is a weak
  selector late in training.
- Longer training of the big model kept paying off: 8.84% at 70K steps, 8.72% at 90K.
- Weighting the ensemble 2:1:1 or adding MBR each moved CER by at most 0.01 point.
- The test split scores lower than dev only because the two random splits differ: in the test split fewer reference
  characters fall in the mismatched records of Section 8.2 (20.7% against 21.7%), and its aligned records also score a
  little better.

## 8. Error analysis

The analysis below is for the final system on dev (`results/final_dev_error_analysis.json`; the same analysis on the
test split is in `results/final_test_error_analysis.json` and gives the same picture).

### 8.1 Where the errors are

| Record type | Records | CER | Share of all edits | Share of reference characters |
|---|---|---|---|---|
| Lines match exactly | 2,308 | 4.33% | 29.6% | 59.1% |
| Lines match after dropping blank lines | 651 | 5.95% | 13.2% | 19.2% |
| Lines do not match | 398 | 22.89% | **57.2%** | 21.7% |

Over all aligned lines (29,878 lines), 31.9% are exactly right and the line-level CER is 4.94%. For comparison, the
original 8+4 Transformer had 4.70% CER on the first record type, against 4.33% for the final system.

### 8.2 Missing input text

The 12% of records whose lines do not match produce 57% of all character edits. On the 8+4 model's output we checked
what happens in them: in 362 of the 398 records the Arabic reference has more non-empty lines than the Franco input,
and 888 reference lines (136K characters) have no counterpart at all in the output, against 80 extra output lines (13K
characters). Edits in these records are mostly insertions (260K insertions, 29K deletions, 46K substitutions). The
Arabizi conversion dropped parts of the text, so the references contain sentences the input never had. No system can
produce them: these records alone contribute 5.0 of the final system's 8.66 CER points, and most of that is out of
reach for any submission on data like this.

### 8.3 Orthographic variation

Folding variants that do not change the word (hamza forms of alef `أ إ آ` to `ا`, `ى` to `ي`, `ة` to `ه`, Arabic-Indic to
Western digits, diacritics and tatweel) lowers CER from 8.66% to 8.23%: 0.43 points of the remaining error are spelling
conventions on which the references themselves are inconsistent. The most frequent substitutions (output to reference,
aligned records):

| Output | Reference | Count | Note |
|---|---|---|---|
| أ | ا | 2,767 | hamza written, reference omits it |
| إ | ا | 2,588 | same |
| ي | ى | 1,493 | final yaa vs alef maqsura (`على`/`علي`) |
| ي | ا | 1,021 | vowel choice (`ي`/`ا` in Egyptian verb forms) |
| ا | ي | 984 | same |
| ا | ة | 878 | final `a`: alef or taa marbuta |
| 1, 0, 2 | ١, ٠, ٢ | 2,148 | Western vs Arabic-Indic digits |
| ة | ه | 750 | taa marbuta vs haa |
| ا | إ | 541 | hamza omitted, reference writes it |

The output also adds tanween fath (`ً`, as in `أهلاً`) 2,144 times where the reference has none. Many of the missing
and extra spaces (11,718 and 3,714) are particles written attached in one text and separate in another (`وإيه` vs
`و إيه`).

### 8.4 Examples

Correct outputs:

| Franco | Output |
|---|---|
| - Ameen ya rab. Ana bas ba7eb at2amen 3aleeky, enty 3amla eh fe shoghlek? | - آمين يا رب. أنا بس بحب أطمن عليكي، إنتي عاملة إيه في شغلك؟ |
| ☛ 3ayz tb2a mtaba3 le25barna? eshterk fe nshrtna elyomya. | ☛ عايز تبقى متابع لأخبارنا؟ اشترك في نشرتنا اليومية. |
| - Tab we eh ra2yek fe tarbeya el3eyal? | - طب وإيه رأيك في تربية العيال؟ |
| ta7keyat el2mtesas lelghaz elmethan fe el7'am. | تحقيقات الامتصاص للغاز الميثان في الفحم. |

Errors, by type:

| Type | Franco | Output | Reference |
|---|---|---|---|
| hamza convention | Ezay te7tfel be-yom el-ensania el-3alami | ازاي تحتفل بيوم الإنسانية العالمي | إزاي تحتفل بيوم الإنسانية العالمي |
| reference drops hamzas | teqneiat entag elmashatel l-el2anwa3 elratba el2ilzamya | تقنيات إنتاج المشاتل للأنواع الرطبة الإلزامية | تقنيات انتاج المشاتل للانواع الرطبة الالزامية |
| name spelling | ... 3omala Bisco Masr ... | ... لعمال بيسكو مصر ... | ... لعمال بسكو مصر ... |
| ambiguous word | [fe gelsa shay ma3 sod2et'ha] | [في جلسة شاي مع صداقتها] | [في جلسة شاي مع صديقاتها] |
| model drifts to MSA | ... aw raya7a el beit we el 3ayla | ... أو رعاية المنزل والعائلة | ... أو رعاية البيت والعائلة |
| English term translated in the reference | masdar el sora: library of congress. | مصدر الصورة: ليبراري أوف كونجرس. | مصدر الصورة: مكتبة الكونجرس. |
| reference does not match the input | El-byanat el-magmaa da mnaseb el-byanat el-mestakhdama | البيانات المجمعة دي مناسبة البيانات المستخدمة | البيانات المجمعة مقابل البيانات المستخدمة |

The `المنزل` case shows the model occasionally reproducing the MSA rewrites present in the training data; the filtering
in Section 3.4 targets exactly these pairs.

## 9. Stage 2: tuning for the test set

The teaching assistants later fixed the shape of the hidden test set: the input is Franco (or English) in Latin
letters only, the output must be Arabic script only, and English words are transliterated, not translated
("Ana 3ayz el book da" becomes "انا عايز البوك دا"). Everything in this section targets that setting.

### 9.1 A test-shaped dev subset and an Arabic-only output

- **Test-like dev.** We score only the dev records whose input has no Arabic letters and whose reference has no Latin
  letters: 1,887 of the 3,357 dev records (55,901 segments). All numbers below are on this subset, with beam 4,
  length normalization 0.6 and MBR.
- **Latin ban.** At every decoding step the Latin letters of the vocabulary get probability zero, so English words
  must come out in Arabic letters. This lowered the stage 1 system's CER from 5.66% to 5.55% on test-like dev
  (WER 11.11% to 10.99%).

### 9.2 Cleaning the training pairs for the test shape

From the 10,124,070 training segments we dropped 564K with Arabic in the source, 539K with Latin in the target, and
352K whose target is not a transliteration of the source. For the last group we transliterate the source with the rule
system (Section 5.1), reduce both sides to a consonant skeleton (no short or long vowels, hamza seats and
taa marbuta folded) and drop the pair when the normalized edit distance between skeletons is 0.4 or more. This catches
translations and MSA rewrites without a model. 8,700,802 segments remain (`scripts/clean_pairs.py --skeleton-max 0.4`).

### 9.3 Fine-tuning on Kaggle T4 GPUs

The three stage 1 Transformers were fine-tuned on the cleaned pairs on Kaggle (two T4 16 GB GPUs per session, one
model per GPU). The T4 has no bfloat16, so training uses float16 autocast with dynamic loss scaling
(`franco/precision.py` picks the type per GPU); gradient accumulation keeps the stage 1 batch size on the smaller
memory. Sessions stop before Kaggle's 12-hour limit and the next session resumes from `last.pt`.

| Run | Init | Learning rate | Batch (characters x accumulation) | Steps | Best greedy CER on 600 clean dev segments |
|---|---|---|---|---|---|
| Big, EMA 0.9998 | stage 1 big | 2e-4 | 12K x 4 | 20K | 4.64% at 12.5K |
| Big, second seed | stage 1 big | 2e-4 | 12K x 4 | 14K | 4.79% at 12.5K |
| 8+4 | stage 1 8+4 | 3e-4 | 24K x 2 | 32K | 4.78% at 30K |
| 6+6 | stage 1 6+6 | 3e-4 | 24K x 2 | 32K | 4.83% at 25K |

Throughput on one T4 was 12.5K target characters per second for the big model and about 32K for the medium ones. The
big model's dev CER rose again after 12.5K steps, so its best checkpoint is used.

### 9.4 Ensembles and decoding

| System (test-like dev) | CER | CER (mean) | WER |
|---|---|---|---|
| Stage 1 final system, Latin allowed | 5.66% | 4.44% | 11.11% |
| Stage 1 final system, Latin banned | 5.55% | 4.33% | 10.99% |
| Fine-tuned big (pilot run) + stage 1 three | 5.52% | | |
| same, weights 2:1:1:1 | 5.51% | | |
| Three fine-tuned models | 5.49% | | |
| Three fine-tuned models, weights 3:1:1 | 5.48% | 4.26% | 10.79% |
| **Final: big, big second seed, 8+4, 6+6 (all fine-tuned), weights 2:2:1:1** | **5.465%** | **4.26%** | **10.76%** |

Decoding settings that did not help (stage 1 ensemble plus the pilot fine-tuned big): length normalization 0.3 or 1.0
instead of 0.6 (no change, since MBR does the final ranking), the EMA copy instead of the raw weights (no change), and
beam 8 (5.54% against 5.52%).

**Right-to-left reranking (negative result).** We trained two Transformers on reversed targets (8+4 and 6+6, up to 32K steps
from the left-to-right weights; 5.34% and 5.61% greedy CER on the 600 clean segments) and added their log-probability of
each beam hypothesis to the ensemble's score before MBR. Weight 0.1 gave 5.474% against 5.476% without reranking; 0.5
gave 5.51% and 1.0 gave 5.53%. The reversed models are weaker than the ensemble, so they add noise rather than catch its
errors (`results/eval_rerank/`).

### 9.5 Error analysis and post-processing on test-like dev

| Record type | Records | CER | Share of all edits |
|---|---|---|---|
| Lines match exactly | 1,442 | 2.67% | 33.8% |
| Lines match after dropping blank lines | 307 | 4.48% | 14.0% |
| Lines do not match | 138 | 21.16% | **52.2%** |

On the 15,681 aligned lines, 34.1% are exactly right and line-level CER is 2.98%. As in Section 8, half the remaining
error sits in the 7% of records whose reference contains text the input does not have. Folding spelling conventions
(Section 8.3) lowers CER from 5.48% to 5.04%; the top confusions are still hamza on alef (أ or إ written, ا in the
reference: 2,759 times; the reverse: 494).

Because hamza is the top confusion, we tested blanket rewrites of the output (`scripts/postproc_variants.py`):

| Output rewrite | CER |
|---|---|
| none | **5.48%** |
| `أ إ آ` to `ا` | 7.29% |
| `إ` to `ا` only | 6.00% |
| `ى` to `ي` | 5.88% |
| `ة` to `ه` | 7.81% |
| Western to Arabic-Indic digits | 5.93% |

Every rewrite is worse: the references use hamza and taa marbuta most of the time, and the model already writes them
per word the way the references usually do. The errors are per-word inconsistency in the references, not a bias the
output could be corrected for. (The digit rewrite was later adopted for the submission, not because it helps on
this data but because the TA confirmed that the test answers use Arabic-Indic digits throughout; see Section 12.)

### 9.6 Held-out check

The internal test split (Section 3.1) played no part in any stage 2 decision. On its 1,835 test-like records:

| System | CER | CER (mean) | WER | Record exact match |
|---|---|---|---|---|
| Stage 1 final system, Latin banned | 6.47% | 4.63% | 12.01% | 0.16% |
| Three fine-tuned models, 3:1:1 | 6.41% | 4.57% | 11.83% | 0.16% |
| **Stage 2 four-model ensemble, 2:2:1:1** | **6.40%** | **4.56%** | **11.79%** | 0.22% |

The ranking of the systems is the same as on dev. Absolute CER is higher than on dev for every system, so the two
random splits differ in difficulty; only differences within a split are comparable.

A probe of mixed Franco and English sentences (`results/submit_test/submissions/probe_mixed/`) shows English words
transliterated as required (`el meeting` to `الميتنج`, `check el WhatsApp group` to `تشيك الواتساب جروب`), three of the
four examples in the project document reproduced exactly, and the fourth differing only in hamza (`انت عامل ايه؟`
against `أنت عامل إيه؟`). A few common English nouns are still translated (`app` to `التطبيق`, `file` to `الملف`), as
they are in many training references.

Another team published a 10,000-passage held-out set with 3.78% CER for their model. 113 of those passages come from
records in our own held-out split, which none of our models trained on; on these 113 the stage 2 ensemble scores 3.77%.
Their number covers all 10,000 passages, so this is a rough comparison only.

### 9.7 Where the held-out errors come from

The special-case groups of Section 3.5 were also scored on the held-out split with the stage 2 system's output, adding
one group that only a system output can reveal: **cut-off records**, whose reference is more than 10% longer than the
output. These are records where the Franco input stops early (or skips a title or paragraph) but the Arabic reference
is complete.

| Group (held-out, 1,835 test-shaped records) | % of records | % of all character errors | CER inside the group |
|---|---|---|---|
| All records | 100% | 100% | 6.40% |
| **Cut-off records** | **5.4%** | **52.8%** | 26.0% |
| All records except cut-off ones | 94.6% | 47.2% | **3.47%** |
| Lines misaligned | 8.2% | 55.6% | 22.0% |
| Lines match exactly | 76.4% | 32.5% | 3.01% |
| Lines match without blanks | 15.4% | 11.9% | 5.16% |
| Bullets and numbered lists | 18.7% | 28.3% | 8.86% |
| Arabic-Indic digits in the reference | 12.6% | 8.6% | 4.86% |
| Numbers written as words | 1.3% | 2.1% | 11.05% |
| English sentences | 0.2% | 1.9% | 30.6% |
| Emoji and symbols | 1.3% | 0.3% | 1.82% |

The groups overlap: most cut-off records are also misaligned, and bulleted documents are cut off twice as often as the
rest (10.8% against 5.4%). That is why the bullet group's CER is high; without its cut-off records it is 4.12%. Record 488554 shows what a cut-off record looks like: against the part of the
reference that the input covers, the output has 1.0% CER; against the full reference it has 30.1%, because the
reference has 171 more characters of text that is not in the input. The 26% CER of this group is therefore mostly
missing text, not wrong transliteration. A human would not be able to produce the missing text either, so about half
of the remaining error is out of reach for any system trained and tested on data like this. On the records whose
reference matches the input, the stage 2 system makes about one character error in 29 (the stage 3 system of Section 10, one in 32).

![Share of held-out records and of character errors per group](results/eda/error_sources.png)

### 9.8 Word-piece targets (negative result)

To check whether the character decoder limits the system, we trained four models with a SentencePiece unigram
vocabulary of 8,000 pieces on the Arabic side (`scripts/encode_pieces.py`; Franco input still read as characters).
Each kept the shape of one character model and started from its encoder weights, and was trained on the cleaned
pairs of Section 9.2 with EMA weights, one model per NVIDIA L40S GPU. We then combined them with the character
ensemble in two ways: pooling both systems' beam candidates into one MBR choice (`scripts/nbest.py`,
`scripts/combine.py`), and rescoring the pooled candidates with both ensembles (`scripts/rescore.py`).

| System (held-out, 1,835 records) | CER |
|---|---|
| **Character ensemble (stage 2 system)** | **6.40%** |
| Word-piece ensemble, 4 models, beam 4 + MBR | 6.81% |
| Pooled MBR, word-piece candidates weighted 0.1 | 6.40% |
| Pooled MBR, word-piece candidates weighted 0.25 | 6.42% |
| Candidates rescored by both ensembles, word-piece weight 0.15 | 6.42% |
| same, word-piece weight 0.5 | 6.52% |

The word-piece models are clearly weaker on their own (greedy CER 5.13% to 5.45% in the training-time dev check,
against 4.64% to 4.83% for the character models), and every combination is equal to or worse than the character
ensemble alone. The characters already capture the word context the pieces would add, and the remaining error is
dominated by the missing text of Section 9.7, which no output vocabulary can fix.

## 10. Stage 3: a Conformer, beam search and a second seed

Fine-tuning the Transformers had saturated (Section 9.4). Stage 3 changed the model, the segmentation and the cleaning
together, then reused the stage 2 decoding ideas on the new model. Every decision was again made on the 1,887
test-shaped dev records; the held-out split was only scored afterwards.

### 10.1 What changed

| | Stage 2 (Transformers) | Stage 3 (Conformer) |
|---|---|---|
| Model | 4 Transformers, 333.3M parameters in total | 1 Conformer encoder-decoder, 127.4M parameters |
| Blocks | Pre-LN, sinusoidal positions, GELU feed-forward | Pre-RMSNorm, rotary positions (RoPE) in self- and cross-attention, SwiGLU feed-forward (2,048), depthwise convolution (kernel 7) in encoder layers 0 to 5 |
| Shape | 12+4 and 8+4/6+6 layers | 12 encoder + 4 decoder layers, 768 wide, 12 heads, untied output layer |
| Segments | sentences up to 400 characters (10.1M) | consecutive sentences of a line packed up to 512 characters (5.1M), so the model sees more context |
| Cleaning | script filter + consonant skeleton at 0.4 (8.7M kept) | script filter + a skeleton with more Arabizi consonant equivalences at 0.35, checked only on segments with 12+ skeleton letters (4.29M kept) |
| Training | inverse-square-root schedule, fine-tuning on T4s | Phase 1: 40K steps, cosine 6e-4 to 2e-4, label smoothing 0.1, EMA 0.9997. Phase 2: 14K steps on the 95% of Phase 1 data with the lowest loss per length bucket (4.07M), cosine 2e-4 to 1e-6, no label smoothing, dropout 0.05, EMA 0.9995 |

The convolution gives the encoder a local view of neighbouring characters, and rotary positions let attention work
with relative distances, which suits long packed segments. Both phases used 44K target tokens per step; on one A100
they took about 5.5 and 2 hours (`franco/models/conformer.py`, `scripts/clean_pairs.py --skeleton-v2`,
`scripts/score_pairs.py --keep`).

### 10.2 Decoding and a second seed

With greedy decoding the single Conformer already beat the four-Transformer ensemble (6.15% against 6.40% held-out
CER), but 5 of the 1,835 held-out records fell into a repetition loop (one letter generated hundreds of times),
costing about 0.06 CER points. Beam search with 4 candidates removes all five loops.

A second Conformer was trained with the same recipe and data and different seeds, data-parallel on 8 A100 GPUs
(`torchrun`; the 44K-token batch is split across the GPUs, so steps and schedule are unchanged; about 80 and 30
minutes). Its dev curve stayed within seed noise of the first model's (strided dev CER 3.73% against 3.71% after
Phase 1, 3.58% against 3.55% after Phase 2). Averaging the two models' next-character log-probabilities (the same
ensembling as Section 6) combines them.

| System (test-shaped records) | Dev CER | Held-out CER | Held-out WER | Held-out CER, no cut-off records |
|---|---|---|---|---|
| **Two Conformers, beam 4 + MBR** | **5.10%** | **6.00%** | **10.72%** | **3.11%** |
| Two Conformers, beam 4 | 5.11% | 6.00% | 10.72% | 3.11% |
| Two Conformers, greedy | 5.17% | 6.05% | 10.79% | 3.19% |
| One Conformer, beam 4 | 5.18% | 6.07% | 10.93% | 3.17% |
| One Conformer, greedy | 5.26% | 6.15% | 11.02% | 3.27% |
| Second Conformer alone, greedy | 5.25% | 6.16% | 11.03% | 3.28% |
| Four Transformers, beam 4 + MBR (stage 2) | 5.47% | 6.40% | 11.79% | 3.47% |

"No cut-off records" is the same 1,735-record subset as Section 9.7 for every system. Beam 8, MBR over plain beam 4,
averaging checkpoints from the last 6K steps ("soups"), and ensembling Phase 1 with Phase 2 gave no gain (dev
5.18% or worse for single-model variants, 5.19% to 5.20% for the other pairs). The two-Conformer system makes 6% fewer
character errors than the stage 2 system overall and 10% fewer on the records whose reference matches the input.

### 10.3 Leakage checks

The split is by hashed record ID (Section 3.1), so no record is in two splits, but the dataset is not de-duplicated,
so a copy of a held-out record under another ID could be in training. We checked all 536,377 training records:

| Check against the 1,835 held-out records | Result |
|---|---|
| Whole Franco text, or whole Egyptian text, also a training record | 0 records |
| Lines of 40+ characters that appear verbatim in training | 19 of 15,496 lines (0.12%), in 17 records |
| Share of each record's 8-word Franco phrases found in training (letters only) | at most 14%; no record at 20% or more |
| Same on the Arabic side (hamza and alef forms folded) | 37 records at 20% or more, 2 at 50%, none at 80% |

The Arabic-side overlap without matching Franco overlap comes from common Arabic phrases, not copied records.
Removing either group of records changes the stage 3 system's held-out CER from 6.00% to 6.03% or 6.04%, so overlap
explains at most 0.05 points and changes no ranking.

## 11. Stage 4: wider models, E-Branchformers and the final ensemble

Stage 4 kept the stage 3 data, cleaning, two-phase training recipe and decoding (Section 10), and spent more compute
on wider models, a second encoder type and more seeds, combined in one ensemble. Sections 11.1 to 11.7 describe the
models trained on H100 machines and their six-model ensemble; Section 11.8 describes the rebuild on B300 machines that
produced the final three-model ensemble.

### 11.1 Hardware, data and held-out set

Training moved to three AWS p5.48xlarge spot instances with 8 NVIDIA H100 GPUs each (24 GPUs). Each model was trained
data-parallel on the 8 GPUs of one machine, like the second Conformer seed in Section 10.2. A 10-hour safety shutdown
timer, set at launch, fired at about 1:00 AM and stopped all three machines. Their disks were deleted with them, and
all checkpoints were lost except two that had been backed up to Google Drive. The work was then rebuilt on three
p6-b300.48xlarge spot instances with 8 NVIDIA B300 GPUs each. The training data and splits were rebuilt identically
from `dataset.csv`:

| Data | Count |
|---|---|
| Records: train / internal test / dev | 536,377 / 3,213 / 3,357 |
| Training segments (sentences of a line packed up to 512 characters) | 5,109,538 |
| Kept by the script and consonant-skeleton filter (Phase 1 data) | 4,285,277 |
| Kept by the NLL filter (Phase 2 data) | 4,071,009 |

**Held-out set.** Stage 4 is scored on a stricter held-out set than Section 10: the 1,394 of the 1,835 test-shaped
held-out records (Section 9.6) whose Franco and Arabic texts have the same lines, blank lines included, as the TA said
the test lines do. No model was trained or tuned on them. Most records whose reference has text missing from the input
are left out (Section 9.7), so CER is much lower than in Section 10: the stage 3 system scores 2.4185% on this set,
against 6.00% on all 1,835 records. Unlike in earlier stages, the set was also used to choose which models to
ensemble, so the public Kaggle score is the independent check (Section 11.4). All held-out numbers in this section use
beam 4, MBR and the Latin ban.

### 11.2 Models

All models are trained from scratch on `dataset.csv` only, with no pretrained models and no external data, as the
course rules require and the TA confirmed. They keep the stage 3 shape: a character-level encoder-decoder with 12
encoder and 4 decoder layers, RMSNorm, rotary positions (RoPE) and SwiGLU feed-forward layers. Two encoder types are
used:

- **Conformer** (Section 10.1): self-attention in every layer, plus a depthwise convolution (kernel 7) in the lower 6
  layers.
- **E-Branchformer:** every layer runs a self-attention branch and a convolutional-gating MLP branch (an MLP whose
  hidden units are gated by a depthwise convolution) in parallel and merges them, between two half-step feed-forward
  layers (macaron style). Training adds a joint CTC loss (weight 0.3) on the encoder output upsampled 2x, so that
  targets longer than the source still have a valid alignment.

| Model | Encoder | Width | Parameters | Held-out CER | Dev CER |
|---|---|---|---|---|---|
| s3 | Conformer, third seed of the stage 3 model | 768 | 127M | 2.501% | |
| big | Conformer (16 heads, feed-forward 2,816) | 1,024 | 230M | 2.353% | 3.46% |
| big2 | same as big, second seed | 1,024 | 230M | 2.331% | **3.39%** |
| ebr | E-Branchformer | 768 | 168M | 2.365% | 3.46% |
| ebr2 | E-Branchformer, second seed | 768 | 168M | not scored alone | 3.52% |
| ebr3 | E-Branchformer, third seed | 768 | 168M | 2.375% | 3.45% |
| bigebr | E-Branchformer | 1,024 | | **2.318%** | 3.42% |

Dev CER is the greedy check on 2,000 dev segments at the end of Phase 2. The 1,024-wide Conformers beat the 768-wide
one by 0.15 to 0.17 points, and the 768-wide E-Branchformer is about as good as the wide Conformer with fewer
parameters (2.365% at 168M against 2.353% at 230M). The wide E-Branchformer is the best of these models on held-out. Dev
and held-out rank the models differently (big2 is best on dev, bigebr on held-out); apart from s3, all models are
within 0.06 points of each other on held-out and 0.13 points on dev.

### 11.3 Training

Both phases follow stage 3 (Section 10.1), with 44,000 target tokens per step:

| | Phase 1 | Phase 2 |
|---|---|---|
| Data | after the script and skeleton filter (4,285,277 segments) | after the NLL filter (4,071,009 segments) |
| Steps | 40K to 65K, by model | 14K |
| Learning rate (cosine) | peak 3e-4 to 6e-4 by model, down to 2e-4 | 2e-4 down to 1e-6 |
| Label smoothing | 0.1 | none |
| Dropout | 0.1 | 0.05 |
| EMA decay | 0.9997 | 0.9995 |

**Stability.** A Conformer widened to 1,280 (about 360M parameters) diverged twice: its training loss jumped from
about 1.04 to 2.1 near step 26K at a peak learning rate of 4e-4, and it diverged again before step 10K when restarted
at 2.5e-4. Normalizing queries and keys with RMSNorm before attention (QK-norm) fixed it: with QK-norm it reached
3.79% dev CER at step 25K, against 3.94% for big2 at the same step. This model is not part of the six-model ensemble;
retrained on the B300 machines (hugeqk), it became the best single model of the project (Section 11.8).

### 11.4 Ensembles

Ensembles average the members' next-character log-probabilities with equal weights inside one beam search
(Section 6), with beam 4 and the Latin ban; MBR with edit distance then picks the output from the final beam.

| System | Held-out CER | Public Kaggle score |
|---|---|---|
| Stage 3 system: two 768-wide Conformers | 2.4185% | 0.01817 |
| big alone | 2.3531% | 0.01809 |
| s3 + big + ebr | 2.3078% | 0.01769 |
| big + ebr | 2.2787% | 0.01767 |
| big + ebr + ebr2 | 2.2602% | 0.01757 |
| big + big2 + ebr + ebr2 | 2.2394% | 0.01733 |
| All six: big, big2, ebr, ebr2, ebr3, bigebr | 2.2240% | |
| **All six, percent sign written as `%`** | **2.2172%** | **0.01728** |

Every lower held-out CER gave a lower public Kaggle score, in the same order. Pairing the two encoder types gave the
largest step (big + ebr is 0.074 points better than big alone), and adding the weaker 768-wide Conformer s3 made that
pair worse (2.3078% against 2.2787%), as the BiLSTM did in stage 1 (Section 7). More models kept helping, in smaller
steps: a second E-Branchformer seed gained 0.0185 points, a second wide Conformer seed 0.0208 more, and ebr3 and
bigebr together 0.0154. The references write the percent sign as `%` about 75% of the time, while `--arabic-punct`
writes `٪` (Section 12); writing `%` lowered held-out CER from 2.2240% to 2.2172%. The public leaderboard later showed
that the test answers use `٪` (Section 11.8). Before that change the six-model ensemble had 6.21% held-out WER, with
56.6% of lines exactly right.

Compared with the stage 3 system, the six-model ensemble makes 8% fewer character errors on held-out (2.2172% against
2.4185%) and scores 5% lower on the public leaderboard (0.01728 against 0.01817).

### 11.5 What did not help

| Attempt | Result |
|---|---|
| Output rewrites probed on the public leaderboard: stripping diacritics, word-final `ى` to `ي`, Western instead of Arabic-Indic digits, the Arabic decimal separator `٫` | each made the public score worse; Arabic-Indic digits and Arabic punctuation stay |
| R-Drop in Phase 2 on big2 (a KL penalty between two dropout passes, weight 2.5; dropout 0.1) | 2.388% held-out CER, against 2.331% without |
| Rescoring the six-model beam with the CTC heads of the four E-Branchformers, weight 0.2 / 0.3 / 0.5 / 1.0 | 2.2255% / 2.2298% / 2.2324% / 2.2380%, against 2.2240% without |
| Word-level voting across the models' outputs | 2.2185%, against 2.2172% |
| A word correction table learned on half of the held-out set, tested on the other half | changes within ±0.02 points, which is noise |
| Forcing one hamza style per document | worse: 2.2231% at the gentlest threshold, against 2.2172% |
| Self-training on the test inputs (tried earlier, from the stage 3 Conformers) | no gain |

The per-document hamza rate of our output already correlates 0.89 with the references', so there is little
document-level style left to enforce.

### 11.6 Leakage and overlap checks

| Check | Result |
|---|---|
| Held-out record IDs that are in the internal test split | all 1,394 |
| Held-out record IDs that are in the training split | none |
| Held-out or Kaggle test records that appear whole in the training data | none |
| Franco sentences of 30+ characters that appear verbatim in training | 0.55% of held-out, 0.77% of Kaggle test |
| Held-out Arabic reference sentences that appear in the training targets | 8.03% |
| Held-out sentences whose predicted Arabic matches a training target | 7.70% |

Copies of training data do not explain the held-out scores, and the Kaggle test inputs overlap training about as
little as the held-out inputs. On the Arabic side, our predictions already match a training target almost as often as
the references do (7.70% against 8.03% of sentences), so looking answers up in the training data has almost nothing
left to fix.

### 11.7 Where the remaining errors are

On held-out, 43% of the six-model ensemble's character errors are in records that are already 97 to 100% correct. The
most frequent edits are the conventions of Sections 8.3 and 9.5: a missing or extra alef, hamza on alef (the output
has `إ` where the reference has `ا` 908 times, and `أ` 843 times), `ي` against `ى`, tanween, and `ة` against `ه`. As
in Section 9.5, the references are inconsistent about these word by word, and none of the rewrites above removed them.

### 11.8 Rebuild on B300s and the final three-model ensemble

After the H100 machines stopped (Section 11.1), the work was rebuilt on three AWS p6-b300.48xlarge spot instances
with 8 NVIDIA B300 GPUs each and PyTorch 2.14, plus a fourth B300 machine used only for evaluation and test decoding.
The rebuilt data matched the original exactly (the split and filter counts in Section 11.1). At the same batch size,
training on 8 B300s was about 1.4 to 1.7 times as fast as the 8-H100 runs. Splitting a machine into two 4-GPU jobs was
much slower: each job processed 76K to 159K target tokens per second, against 364K to 452K for one 8-GPU job, so each
machine ran one 8-GPU job at a time.

All models below are trained from scratch on `dataset.csv` with the two-phase recipe of Section 11.3. The 1,280-wide
models use 20 attention heads and a feed-forward size of 3,584, and the E-Branchformers have the joint CTC loss with
weight 0.3. big and ebr are the two H100 checkpoints restored from the Google Drive backup. Held-out CER is on the
1,394 records of Section 11.1 with beam 4, MBR and the Latin ban; for this held-out scoring only, the Arabic percent
sign `٪` in the output is normalised to `%`, the form the held-out references mostly use (see "Output conventions"
below). With this normalisation big and ebr score 2.3463% and 2.3578%, against 2.353% and 2.365% in Section 11.2.

| Model | Encoder | Width | Parameters | Peak learning rate | Phase 1 steps | Dev CER | Held-out CER |
|---|---|---|---|---|---|---|---|
| **hugeqk** | Conformer with QK-norm | 1,280 | about 363M | 3e-4 | 60K | 3.40% | **2.2505%** |
| hugeebr | E-Branchformer | 1,280 | about 477M | 4e-4 | 65K | | 2.2568% |
| bigebr, rebuilt with a new seed | E-Branchformer | 1,024 | about 303M | 5e-4 | 60K | | 2.2584% |
| big (H100, restored) | Conformer | 1,024 | 230M | | | 3.46% | 2.3463% |
| ebr (H100, restored) | E-Branchformer | 768 | 168M | | | 3.46% | 2.3578% |
| big3, another seed of big | Conformer | 1,024 | 230M | | | | 2.3661% |
| big2b, another seed of big | Conformer | 1,024 | 230M | | | | 2.3701% |
| ebr2b | E-Branchformer | 768 | 168M | | 40K | 3.41% | not scored alone |

The parameter counts of the three new large models are their float32 checkpoint sizes divided by 4 bytes. Dev CER is
the greedy check of Section 11.2; hugeqk had 3.52% at the end of Phase 1 and 3.40% after Phase 2. hugeqk is the best
single model of the project: on its own it is within 0.033 points of the six-model ensemble (2.2505% against 2.2172%).
The three large models are within 0.008 points of each other on held-out and 0.09 to 0.12 points better than the three
1,024-wide Conformers.

| Ensemble (equal weights unless stated) | Held-out CER | Public Kaggle score |
|---|---|---|
| Six-model H100 ensemble (Section 11.4) | 2.2172% | 0.01728 |
| big + ebr + hugeqk | 2.2080% | |
| big + ebr + hugeqk + bigebr | 2.1795% | 0.01703 |
| big + ebr + hugeqk + bigebr + hugeebr | 2.1664% | 0.01699 |
| hugeqk + hugeebr | 2.1678% | |
| hugeqk + bigebr + hugeebr + ebr2b | 2.1626% | |
| hugeqk + bigebr + hugeebr + big2b | 2.1604% | |
| hugeqk + bigebr + hugeebr + big3 | 2.1516% | |
| hugeqk + bigebr + hugeebr, hugeqk at weight 1.5 | 2.1404% | |
| hugeqk + bigebr + hugeebr + big2b at weight 0.4 | 2.1397% | |
| **hugeqk + bigebr + hugeebr (final)** | **2.1365%** | 0.01693 with `%`, **0.01689** with `٪` |

Adding the new large models to the two restored ones lowered held-out CER at every step (2.2080%, 2.1795%, 2.1664%),
and each lower held-out CER again gave a lower public score. The three large models alone are better still (2.1365%):
past a point, adding weaker models hurts. Each weaker fourth model made the three-model ensemble worse (big3 by 0.015
points, big2b by 0.024 and ebr2b by 0.026); giving big2b a weight of only 0.4, or hugeqk a weight of 1.5, came close
but did not beat equal weights; and dropping bigebr cost 0.031 points. The best ensemble is the three strongest models
with equal weights. It makes 3.6% fewer character errors on held-out than the six-model ensemble (2.1365% against
2.2172%) and 12% fewer than the stage 3 system (2.4185%); its public score is 2% lower than the six-model ensemble's
(0.01689 against 0.01728) and 7% lower than the stage 3 system's (0.01817).

**Output conventions.** Probes on the public leaderboard (here and in Section 11.5) show that the test answers use
Arabic-Indic digits, the Arabic comma, question mark and semicolon, and the Arabic percent sign `٪`. Writing `٪`
instead of `%` improved the public score of the final ensemble from 0.01693 to 0.01689. The held-out references follow
the training data and prefer `%` (Section 11.4), so this is a difference in convention between the training data and
the test answers, like the digits (Section 12), and it is why held-out scoring normalises `٪` to `%`. Replacing
straight quotes with the Arabic guillemets `« »` made the public score much worse (0.01802), so quotes stay as `"`.

**Checks of the final output.** No record has an empty output, every output has the same number of lines as its input,
the punctuation counts match the inputs, and numbers are preserved: on held-out, 71 multi-digit numbers of the source
are missing from the output, against 86 missing from the references themselves.

## 12. Final model selection

We submit the equal-weight ensemble of the three strongest models of Section 11.8: the 1,280-wide Conformer with
QK-norm (hugeqk, about 363M parameters), the 1,024-wide E-Branchformer (bigebr, about 303M) and the 1,280-wide
E-Branchformer (hugeebr, about 477M). It is decoded with beam 4, the Latin ban and MBR reranking, and writes
Arabic-Indic digits and Arabic punctuation, including `٪`. Its held-out CER is **2.1365%** and its public Kaggle score
**0.01689**, second on the public leaderboard (the leader is at 0.01635). Reasons:

1. It has the lowest held-out CER of everything we tried (2.1365%), and the lowest public score of the systems in
   Sections 11.4 and 11.8.
2. Held-out CER and the public score rank the ten systems of Sections 11.4 and 11.8 that have a public score in the
   same order, so the choice made on held-out holds on the leaderboard.
3. Every larger ensemble and every unequal weighting we tried scored worse on held-out (Sections 11.4 and 11.8), and
   CTC rescoring, word voting and output rewrites did not help (Section 11.5).
4. There is no limit on model size or prediction time (confirmed by the TA).
5. All three checkpoints are saved (Section 13), so the submission can be reproduced.

The six-model ensemble of Section 11.4 (public 0.01728) was our submission before the rebuild and is superseded; four
of its six checkpoints were lost with the H100 machines (Section 11.1).

**Digits and punctuation.** The dataset writes numbers mostly with Western digits (85% of the records that contain
digits; 13% use Arabic-Indic digits only, 2% mix both), and the model follows that majority. The TA confirmed that all
numbers in the test's target column are Arabic, so the submission converts every digit in the output to Arabic-Indic
digits, `٠` to `٩` (`scripts/predict.py --arabic-digits`). The conversion is one-to-one, so no retraining is needed. With the held-out
references converted the same way, the stage 3 system scores 5.91% CER (10.53% WER) on the 1,835 test-shaped records;
without the conversion the same output would score 6.52% against such references. Reading the TA's answer as
"everything in the target is Arabic", the submission also writes `,` as `،`, `?` as `؟`, `;` as `؛` and `%` as `٪`
(`--arabic-punct`); this changed CER by 0.02 points at most either way, because the model already writes the Arabic
forms 99% of the time. The percent sign is different: the references write `%` about 75% of the time, so the
six-model submission wrote it back as `%` (Section 11.4), but on the public leaderboard `٪` scored better (0.01689
against 0.01693 for the final ensemble), so the final submission keeps `٪`. Probes on the public leaderboard also
confirmed the digit conversion (Western digits made the score worse, Section 11.5) and kept straight quotes (Arabic
guillemets made it worse, Section 11.8). On one Kaggle T4 the stage 3 system takes 55 minutes for the 1,835 held-out
records and a single Conformer 26; the stage 4 ensembles were decoded on the AWS machines.

## 13. Deliverables

All deliverables are uploaded to the course Google Drive folder, in the subfolder `Team 6`: this report
(`report.pdf`), an archive of the code, the checkpoints of the final system (Section 12), the final submission CSV and
the demo.

- **Code:** this repository; `README.md` lists every command, from splitting the data to producing the submission.
  `scripts/h100/` holds the scripts that trained, scored and decoded the stage 4 models on the AWS machines.
- **Weights:** PyTorch `.pt` files, each holding the architecture config and the `state_dict`, plus a `vocab.json`.
  Final system (Section 12): `b300_hugeqk.pt`, `b300_bigebr.pt` and `b300_hugeebr.pt` (float32; 1.45, 1.21 and
  1.91 GB), in the team Google Drive folder `Franco NLP Model/checkpoints/`, with the Conformer vocabulary (753
  symbols, `hf_model/conformer_v2/vocab.json`) that every stage 3 and stage 4 model uses. Stage 3: the Conformer v2
  Phase 2 checkpoint (team Drive folder `franco-nlp-v2`) and `conformer_seed2/best.pt` (Hugging Face);
  `kaggle/conformers/` makes the float16 copies used on Kaggle. Stage 2: `transformer_big_ft.pt`,
  `transformer_big2_ft.pt`, `transformer_e8d4_ft2.pt`, `transformer_base_ft.pt` with the 550-symbol vocabulary.
  Stage 1: `transformer_big.pt`, `transformer_e8d4_clean.pt`, `transformer_base_clean.pt`.
- **Submission:** the final submission CSV (`submissions/b300_3model_arabic_percent.csv`), `ID,Egyptian` with one row
  per test record (5,668) in input order.
- **Prediction:** `python -m scripts.predict --checkpoint b300_hugeqk.pt b300_bigebr.pt b300_hugeebr.pt --vocab
  hf_model/conformer_v2/vocab.json --beam 4 --mbr --arabic-only --arabic-digits --arabic-punct --pack-lines --max-len
  512 ...` writes `ID,Egyptian` in input order; the final submission is this output unchanged (the full command for
  the stage 3 system is in `README.md`). `predict` decodes any checkpoint list and can be split across GPUs
  (`--shard` and `--merge`). `kaggle/submit/` runs the stage 3 system on Kaggle, and the stage 2 system is still
  available through `python -m scripts.make_submissions --only ens_ft4_w2211`.
- **Hugging Face:** the two stage 3 Conformers with their vocabulary, the stage 2 checkpoints, the `franco/` package
  and a model card are in [karimzakzouk/franco-egyptian-arabic](https://huggingface.co/karimzakzouk/franco-egyptian-arabic)
  (private until the competition ends).
- **Demo:** `python -m scripts.demo --checkpoint ... --share` (`scripts/demo.py`) serves a web page that takes
  Arabizi text (one or more lines) and shows the Arabic-script output; several checkpoints are decoded as an ensemble.
  The same demo runs on a free ZeroGPU Hugging Face Space,
  [karimzakzouk/franco-egyptian-arabic-demo](https://huggingface.co/spaces/karimzakzouk/franco-egyptian-arabic-demo)
  (`hf/space/`; float16 copies of the two stage 3 Conformers, private until the competition ends).
- **Special-case analysis:** `python -m scripts.eda_special_cases` writes `results/eda/special_cases.json` and the
  charts of Sections 3.5 and 9.7.

![Demo](results/demo_screenshot.png)

## 14. Workload division

The work was shared equally. All four members took part in every phase: data analysis and preprocessing,
feature representations and baselines, model training and the experiments, evaluation and error analysis, and the
report and demo.

| Member | Contributions |
|---|---|
| Karim Farid (9230673) | Data, modelling, experiments, evaluation, report (shared equally) |
| Amira Khalid (9230245) | Data, modelling, experiments, evaluation, report (shared equally) |
| Mazen Hatem (9230715) | Data, modelling, experiments, evaluation, report (shared equally) |
| Alyaa Ali (9230590) | Data, modelling, experiments, evaluation, report (shared equally) |

## 15. Limitations and future work

- Transformer fine-tuning had saturated: a second big model, longer training of the medium models and right-to-left
  reranking each moved test-like dev CER by 0.01 points or less, and word-piece decoders did not help (Section 9.8).
  The gain in stage 3 came from changing the architecture, the segment length and the cleaning together; we did not
  measure each change on its own, so we cannot say how much each one contributes.
- More models helped in stage 4 only up to a point: on the H100 machines big + ebr was 0.074 points better than big
  alone and each later step gained 0.015 to 0.021 points (Section 11.4), but once the three large models were in,
  every weaker fourth model made the ensemble worse (Section 11.8). Going wider needs care: a 1,280-wide Conformer
  only trained stably with QK-norm (Section 11.3).
- Stage 4 chose its ensembles on held-out records, so its held-out numbers may be slightly optimistic; the public
  leaderboard ranked every choice the same way (Sections 11.4 and 11.8).
- The superseded six-model ensemble cannot be re-run, because four of its checkpoints were lost with the H100
  machines (Section 11.1); its predictions are kept. The three checkpoints of the final system are saved (Section 13).
- About half the remaining error is reference text that is absent from the input (5.4% of records, Section 9.7), and
  much of the rest is hamza and similar spelling the references are inconsistent about (Section 11.7). Neither can be
  fixed by a better model trained on this data.
- The noise filter is biased against short segments; thresholds per length bucket would keep more valid data.
- English terms are sometimes translated and sometimes transliterated in the references; with no consistent rule in
  the data, the model cannot learn which to do.
- A right-to-left reranker did not help here (Section 9.4); a stronger reversed model might.
