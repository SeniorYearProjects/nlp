# Character-level sequence transduction from scratch (transliteration / G2P / inflection / text normalization): what gives the lowest CER

Scope: models trained from scratch (no ByT5/mT5/BERT), ~500K paragraph-level training pairs (multi-line rows, sentences up to a few hundred chars), free GPUs (Kaggle 2×T4 fp16, Colab). All numbers below were read directly from the primary PDFs (downloaded from arXiv / ACL Anthology) unless flagged otherwise.

Source key (used inline below):
- Wu, Cotterell & Hulden 2021, "Applying the Transformer to Character-level Transduction" (EACL) — https://arxiv.org/abs/2005.10213 / https://aclanthology.org/2021.eacl-main.163/
- Roark et al. 2020, Dakshina dataset (LREC) — https://arxiv.org/abs/2007.01176
- Chen et al. 2018, Report of NEWS 2018 Named Entity Transliteration Shared Task — https://aclanthology.org/W18-2409/
- Grundkiewicz & Heafield 2018, "Neural Machine Translation Techniques for Named Entity Transliteration" (NEWS 2018 winner) — https://aclanthology.org/W18-2413/
- Gorman et al. 2020, SIGMORPHON 2020 Task 1 (multilingual G2P) — https://aclanthology.org/2020.sigmorphon-1.2/
- Ashby et al. 2021, SIGMORPHON 2021 Task 1 (G2P) — https://aclanthology.org/2021.sigmorphon-1.13/
- Vylomova et al. 2020, SIGMORPHON 2020 Task 0 (inflection) — https://aclanthology.org/2020.sigmorphon-1.1/
- Goldman et al. 2023, SIGMORPHON–UniMorph 2023 Task 0 (inflection) — https://aclanthology.org/2023.sigmorphon-1.13/
- Zhang, Sproat et al. 2019, "Neural Models of Text Normalization for Speech Applications" (Computational Linguistics; covers the Kaggle TN data) — https://aclanthology.org/J19-2004/
- Madhani et al. 2022/23, Aksharantar / IndicXlit — https://arxiv.org/abs/2205.03018
- Shazal, Usman & Habash 2020, "A Unified Model for Arabizi Detection and Transliteration using Seq2Seq Models" (WANLP) — https://aclanthology.org/2020.wanlp-1.15/
- Wu & Cotterell 2019, "Exact Hard Monotonic Attention for Character-Level Transduction" — https://arxiv.org/abs/1905.06319
- Kasai et al. 2021, "Deep Encoder, Shallow Decoder" (ICLR) — https://arxiv.org/abs/2006.10369
- Popel & Bojar 2018, "Training Tips for the Transformer Model" — https://arxiv.org/abs/1804.00247
- Gao et al. 2022, "Revisiting Checkpoint Averaging for NMT" — https://arxiv.org/abs/2210.11803
- Liang et al. 2021, "R-Drop" (NeurIPS) — https://arxiv.org/abs/2106.14448
- Eikema & Aziz 2021/22, "Sampling-Based Approximations to MBR Decoding for NMT" — https://arxiv.org/abs/2108.04718
- Libovický, Schmid & Fraser 2022, "Why don't people use character-level MT?" (Findings ACL) — https://aclanthology.org/2022.findings-acl.194/

---

## Q1. What wins in shared tasks and benchmarks (NEWS, Dakshina, SIGMORPHON 2020–2023, Kaggle Text Normalization)?

### Takeaway
Across every benchmark the winning recipe is a well-regularized neural encoder–decoder at character level, plus **ensembling** (4–10 models, majority vote or score averaging) and often **n-best reranking** (right-to-left models or a language model). Architecture matters less than tuning: properly tuned char Transformers now beat BiLSTM-attention, but tuned LSTMs remained competitive in SIGMORPHON 2020 G2P, and ensembles consistently win the top spot.

### Cited Findings
**NEWS 2018 transliteration (word/named-entity level, ~3K–81K pairs per pair)**
- All participating systems except the organizers' Sequitur/Moses baselines were neural; 6 teams, 424 runs. The Edinburgh (EDI) system "is competitive, outperforming other teams in most of the tasks it participated in" — [NEWS 2018 report](https://aclanthology.org/W18-2409/)
- EDI system (ranked first in most tracks): Marian, deep BiDeep **GRU** attentional encoder-decoder (4 bidirectional alternating stacked encoders with 2-layer transition cells; 4 stacked decoders, transition depth 4/2), hidden 1024, embeddings 512, layer norm, skip connections, all embeddings tied to output layer; characters treated as "words", whitespace replaced by a special symbol — [Grundkiewicz & Heafield 2018](https://aclanthology.org/W18-2413/)
- EDI dev-set accuracy ablation (Acc, top-1), selected pairs: EnHi no-dropout 0.466 → baseline w/ dropout 0.481 → ensemble×4 0.504 → +R2L rerank 0.515; PeEn 0.365 → 0.390 → 0.407 → 0.436; EnVi 0.390 → 0.458 → 0.478 → 0.494; ChEn 0.306 → 0.347 → 0.366 → 0.365 — [Grundkiewicz & Heafield 2018](https://aclanthology.org/W18-2413/)
- Other NEWS 2018 systems: UJUS used RNN and CNN NMT with both BPE and character segmentation plus majority-frequency ensembling; UALB combined DirecTL+, Sequitur, OpenNMT, seq2seq and RL-NMT — [NEWS 2018 report](https://aclanthology.org/W18-2409/)

**Google Dakshina (Roark et al. 2020) — Latin→native, 12 South Asian languages**
- Single-word romanized→native, CER% (mean over 5 runs) for pair-6-gram FST / Transformer / LSTM: hi 14.7 / 13.4 / 13.9; bn 14.2 / 13.2 / 13.9; ta 9.3 / 9.4 / 8.4; ur 20.0 / 19.5 / 19.4; sd 20.5 / 22.0 / 20.6. Transformer best on 8 of 12 languages; all three systems within 2% absolute CER; Perso-Arabic scripts (ur, sd) were hardest — [Dakshina](https://arxiv.org/abs/2007.01176)
- Word-level Transformer config: character tokens, model dim 128, FFN 1024, 4 heads, 4 layers enc & dec, dropout 0.36, Adam. LSTM config: char embeddings 512, encoder = 1 BiLSTM layer (256 each way) + 1 forward LSTM layer (256), decoder 3-layer LSTM with 128 units, Luong attention, Adam, batch 1024, lr 0.01, grad clip 5.0, max output 50 chars — [Dakshina](https://arxiv.org/abs/2007.01176)
- Full-sentence transliteration (WER%, pass-through eval) e.g. Hindi: single-word Transformer 28.6, noisy channel (pair 6-gram + word trigram LM over k-best) 15.3, whitespace-tokenized Transformer 21.2, full-string Transformer 25.7; Malayalam 37.0 / 23.7 / 22.2 / 22.9; Tamil 31.9 / 19.9 / 20.1 / 19.6. Adding sentence context (noisy channel or Transformer) gives a "large reduction in error rate" vs. word-by-word; noisy channel best in 9/12 languages — [Dakshina](https://arxiv.org/abs/2007.01176)
- Caveat: the sentence-level Transformer's parallel training data was **synthetic** (native sentences romanized by sampling from an 8-best native→Latin word model), so the sentence-level numbers understate what real paired sentence data would give — [Dakshina](https://arxiv.org/abs/2007.01176)
- Follow-up IndicXlit (Aksharantar): multilingual Transformer trained from scratch (fairseq; 6 enc + 6 dec layers, 256-dim embeddings, FFN 1024, 4 heads, GELU, dropout 0.5; input vocab 28, output vocab 780 chars) "improves accuracy by 15% on the Dakshina test set" and is SOTA on all 12 Dakshina languages; reranking top-4 with a unigram word LM (score = 0.9·translit + 0.1·LM) improved accuracy by ~12% on average, mostly for native/high-resource words, not named entities — [Aksharantar](https://arxiv.org/abs/2205.03018)

**SIGMORPHON 2020 Task 1 (G2P, 15 languages, ~3.6K train words/language)**
- Winner IMS (self-training + ensembles of the baseline models, ensemble components selected by genetic algorithm): lowest average WER, 3% absolute (18% relative) below the LSTM baseline, and lowest PER, 1% absolute (31% relative) lower. CLUZH 2nd, DeepSPIN-3 (a Transformer with sparse entmax attention) 3rd — [SIGMORPHON 2020 G2P](https://aclanthology.org/2020.sigmorphon-1.2/)
- Baselines: LSTM baseline (1-layer BiLSTM enc + 1-layer LSTM dec, fairseq, beam 5) was best on 9/15 languages, Transformer baseline (4+4 layers, pre-LN, inverse-sqrt after 1,000-step warmup) best on 4; organizers speculated more data or more tuning would favor transformers — [SIGMORPHON 2020 G2P](https://aclanthology.org/2020.sigmorphon-1.2/)
- UZH: decomposing Korean hangul into jamo gave a 46% relative WER reduction; their ensemble picking the higher-posterior prediction beat its components on most languages; CU ensembled Transformers from different random seeds by majority vote — [SIGMORPHON 2020 G2P](https://aclanthology.org/2020.sigmorphon-1.2/)

**SIGMORPHON 2021 Task 1 (G2P)**
- High-resource US English: baseline WER 41.94; Dialpad-1 (7-model heterogeneous ensemble) 37.43 = 4.5 abs / 11% rel reduction; Dialpad-2 (3-model ensemble) 41.72; Dialpad-3 (single Transformer) 41.58 — [SIGMORPHON 2021 G2P](https://aclanthology.org/2021.sigmorphon-1.13/)
- The 2021 baseline was the CLUZH imitation-learning neural transducer with a **majority-vote 10-component ensemble**, beam 4, NFD Unicode processing; CLUZH submissions explored larger ensembles, input dropout, mogrifier LSTMs, adaptive batch sizes — [SIGMORPHON 2021 G2P](https://aclanthology.org/2021.sigmorphon-1.13/)
- Organizers note a non-trivial portion of top-system errors are gold-data errors — [SIGMORPHON 2021 G2P](https://aclanthology.org/2021.sigmorphon-1.13/)

**SIGMORPHON inflection 2020 & 2023**
- 2020: the top-ranked systems across language families were `uiuc` (Transformer + synthetic/hallucinated data) and the organizers' single Transformer baseline `trm-single` — [SIGMORPHON 2020 Task 0](https://aclanthology.org/2020.sigmorphon-1.1/)
- 2023: the neural baseline was the Wu et al. (2021) character Transformer; all neural systems beat non-neural ones on average; best was IL4 (Illinois, Canby & Hockenmaier), a Transformer variant studying decoder directionality (incl. decoding left-to-right and right-to-left simultaneously) — [SIGMORPHON 2023 Task 0](https://aclanthology.org/2023.sigmorphon-1.13/)

**Kaggle Text Normalization Challenge (2017, English & Russian; Google data)**
- Google's own models on the Kaggle test sets (~70K sentences/~1M tokens each): English sentence accuracy 89.58% (token 99.17%), Russian 89.02%; covering-grammar decoding raises English sentence acc to 90.09% — [Zhang et al. 2019](https://aclanthology.org/J19-2004/)
- A plain sentence-to-sentence Transformer (treating TN as MT on ~10M tokens) got 96.53% sentence accuracy on the standard English test vs. 97.75% for their best structured model (Russian 93.35% vs 95.46%), and was "prone to unrecoverable errors": hallucinated substitutions (Yahoo! → "o m l"), letter-sequence errors, and **stopping problems** — [Zhang et al. 2019](https://aclanthology.org/J19-2004/)
- Context representations compared (English standard, sentence acc): sliding-window char 97.99%, context char 97.87%, wordpiece 97.76%, word-feature 98.20% — [Zhang et al. 2019](https://aclanthology.org/J19-2004/)

**Arabizi (Franco-Arabic) → Arabic script — closest analogue to the target task**
- Character-level seq2seq on full utterances, augmented with FastText word embeddings; best system 80.6% word accuracy, 58.7 BLEU on blind test (+9.9 / +15.9 absolute over a robust baseline) on the LDC BOLT Egyptian Arabizi corpus — [Shazal et al. 2020](https://aclanthology.org/2020.wanlp-1.15/)
- Data properties: one Arabic word (Hbyby "my beloved") appears with 24 different Arabizi spellings; word splits/merges between Arabizi and CODA Arabic are modeled with explicit [+]/[-] symbols — [Shazal et al. 2020](https://aclanthology.org/2020.wanlp-1.15/)
- Preprocessing that helped handle noise: lowercase, collapse character repetitions >2 to 2 (Habiiiiiibiiiiii → habiibii), strip accents to 7-bit ASCII, map emojis/emoticons/punctuation to a placeholder; foreign (English/French) words mapped to a placeholder on the output side during training so the model learns to detect them — [Shazal et al. 2020](https://aclanthology.org/2020.wanlp-1.15/)

### Inferences
- For a ~500K-pair paragraph task, the competition-winning pattern is: strong single char model → 3–7 diverse models (different seeds/architectures, incl. R2L) → ensemble + rerank. Expect ensembling to be worth roughly 2–5% relative error reduction and R2L reranking another small increment (per EDI's ablation), larger on harder pairs.
- Sentence/line context is worth far more than any architecture choice for ambiguous transliteration (Dakshina: word-level WER ~28% vs ~15–21% with context for Hindi). Your data is already paragraph-level, so keep context (do not split to single words).
- Arabizi/Franco is noisier than Indic romanization (many-to-many spellings, code-switching), so preprocessing normalizations like repetition-collapsing and explicit handling of Latin/foreign tokens are likely high-value.

### Gaps
- Could not retrieve the Kaggle TN challenge winners' architectures/scores: the official summary (Sproat & Gorman 2018, Kaggle blog, linked from Zhang et al. 2019) and Kaggle discussion pages are not accessible to my fetch tools. From memory (unverified), top Kaggle TN solutions were largely rule/lookup-dictionary heavy with ML for ambiguous classes — treat as unconfirmed.
- No NEWS 2018 per-team top-1 table extracted beyond EDI dev numbers (the report's appendix has 19 tables; not transcribed here).
- The specific Shazal et al. architecture hyperparameters (layers, beam, context window) were not extracted.
- SIGMORPHON 2022 overview numbers not extracted (only the CLUZH 2022 system paper was downloaded, not read).

---

## Q2. Transformer vs BiLSTM-attention; hard monotonic attention, copy, deep-encoder/shallow-decoder, model size

### Takeaway
A **small pre-LN Transformer (≈4 layers, d=256, FFN 1024, 4 heads)** beats BiLSTM-attention on character transduction **only when trained with large batches (≥128 sequences, ideally ~400) and warmup**; with small batches it loses. Hard monotonic attention gives a strong inductive bias for short, monotonic word-level tasks, but for long sentence-level inputs a well-tuned Transformer is the default. Deep-encoder/shallow-decoder keeps accuracy while cutting decode latency.

### Cited Findings
- Wu et al. Transformer for char tasks: N=4 encoder and 4 decoder layers, 4 heads, d_model=256, d_FF=1024, **pre-layer-norm** ("slightly better than the original"), ~7.37M params excluding embeddings/output projection; greedy decoding — [Wu et al. 2021](https://arxiv.org/abs/2005.10213)
- **Batch size is the key hyperparameter**: Transformer performance rises steadily with batch size and only outperforms the recurrent baseline at batch ≥128; they use batch 400 (≈4% of a 10K training set) vs. 20 for the RNN baseline. Applying the Transformer's LR schedule to the RNN did not help the RNN — [Wu et al. 2021](https://arxiv.org/abs/2005.10213)
- Results: inflection (SIGMORPHON 2017, 52 langs) Transformer 95.59 acc vs. hard monotonic attention (Wu & Cotterell 2019) 94.40–94.81 and best prior ensemble 95.32; historical normalization 91.85 acc (dropout 0.1) vs. 91.78 prior best; G2P (CMUDict/NETtalk) WER 27.63 vs 28.20; **transliteration (NEWS 2015 dev) acc 43.39 (dropout 0.3) vs 41.35 (dropout 0.1) vs RNN baselines 41.10/41.20** — [Wu et al. 2021](https://arxiv.org/abs/2005.10213)
- The Transformer's advantage **shrinks as output words get longer** (error analysis over 52 languages) — [Wu et al. 2021](https://arxiv.org/abs/2005.10213)
- SIGMORPHON 2020 G2P (~3.6K words/language, limited tuning budget): LSTM baseline beat Transformer baseline on 9/15 languages, Transformer won 4 — [SIGMORPHON 2020 G2P](https://aclanthology.org/2020.sigmorphon-1.2/)
- Dakshina single-word transliteration (~25K words/language): Transformer best CER on 8/12 languages, but within 2% absolute of LSTM and a pair-n-gram FST — [Dakshina](https://arxiv.org/abs/2007.01176)
- Hard monotonic attention: G2P, transliteration and inflection "consist almost exclusively of monotonic transductions"; enforcing monotonicity in a hard-attention model improves results; at publication it was the best individual (non-ensemble) inflection system — [Wu & Cotterell 2019](https://arxiv.org/abs/1905.06319); summarized in [Wu et al. 2021](https://arxiv.org/abs/2005.10213), which notes it is "not evident how to enforce monotonicity on multi-headed self-attention"
- Imitation-learning neural transducers (CLUZH; edit-action/copy-based) won/placed highly in SIGMORPHON G2P and were the 2021 baseline (runs efficiently on CPU) — [SIGMORPHON 2021 G2P](https://aclanthology.org/2021.sigmorphon-1.13/)
- Deep encoder, shallow decoder: "given a sufficiently deep encoder, a single-layer autoregressive decoder can substantially outperform strong non-autoregressive models with comparable inference speed"; decode time is dominated by the decoder (AR decoder O(N²) per sequence), encoder is parallel. Setup: base Transformer dims (512/2048/8 heads), dropout tuned in {0.1, 0.2, 0.3}, beam 5, length penalty 1.0, fp16, averaged 5 best checkpoints; configs compared include 6-6 vs 12-1 — [Kasai et al. 2021](https://arxiv.org/abs/2006.10369)
- Larger character models do pay off with more data: IndicXlit uses 6+6 layers (d=256, dropout 0.5) on a much larger multilingual corpus; Dakshina's sentence-level model used 6 layers, d=512, FFN 2048, 8 heads, dropout 0.1 — [Aksharantar](https://arxiv.org/abs/2205.03018); [Dakshina](https://arxiv.org/abs/2007.01176)
- EDI's NEWS 2018 winner was a large deep RNN (hidden 1024, 4+4 deep stacks) — i.e., capacity well beyond the "small" char models when data permits (and with back-translation up to ~150K pairs) — [Grundkiewicz & Heafield 2018](https://aclanthology.org/W18-2413/)

### Inferences
- At ~500K paragraph pairs (likely tens of millions of characters) you are in "MT-scale" territory, not SIGMORPHON-scale (≈10K). This regime favors Transformers; a reasonable starting point is a pre-LN Transformer with d=384–512, FFN 4×, 8 heads, ~8–12 encoder layers and 2–4 decoder layers (deep-shallow), ~30–60M params, which fits T4 fp16. Validate by scaling d/depth up until dev CER stops improving.
- Deep-encoder/shallow-decoder matters doubly for you: decoding paragraphs char-by-char is the throughput bottleneck on T4, and beam search/ensembling multiplies decoder cost.
- Transliteration is near-monotonic; if hallucination/skip/repeat errors dominate at sentence length, consider auxiliary monotonic biases (e.g., a CTC loss on the encoder, or alignment-guided attention) — these are inferences, not results verified in the sources above.
- Copy/pointer mechanisms: Franco→Arabic has little literal copying except digits/Latin/foreign tokens/punctuation; a placeholder strategy (as in Shazal et al.) may beat a learned copy mechanism.

### Gaps
- No source found comparing Transformer vs BiLSTM specifically at ~500K sentence-level character pairs.
- No numbers collected for pointer/copy mechanisms on transliteration (Makarov & Clematide's copy-based transducers and Aharoni & Goldberg 2017 were not fetched).
- Did not extract exact BLEU deltas for 12-1 vs 6-6 from Kasai et al. (only qualitative claims above).

---

## Q3. Training recipe: label smoothing, dropout, LR schedule, batch size, EMA/checkpoint averaging, R-Drop, fp16, training length

### Takeaway
Use Adam (β2=0.98), inverse-sqrt or similar schedule with warmup, label smoothing 0.1, dropout 0.1–0.3 (higher for smaller data; 0.3 was better for transliteration in Wu et al.), **large token batches**, and **always average the last/best checkpoints (or keep an EMA)**. R-Drop is a reliable extra regularizer at this data scale (~+2 BLEU on 170K-pair IWSLT) at ~2× compute per step.

### Cited Findings
- Optimizer/schedule (char Transformer): Adam lr 0.001, inverse-square-root schedule with **4k warmup steps**, 20k updates, evaluate every 400 updates and select best of 50 checkpoints by dev accuracy — [Wu et al. 2021](https://arxiv.org/abs/2005.10213)
- Label smoothing & β2 (avg dev acc, 5 hard inflection languages): LS 0/β2 0.999 → 89.34 (vanilla) / 89.80 (feature-invariant); LS 0.1/β2 0.98 → **89.98 / 90.28** (best). Both LS 0.1 and β2 0.98 help char-level transduction — [Wu et al. 2021](https://arxiv.org/abs/2005.10213)
- Dropout: 0.3 significantly better for transliteration (43.39 vs 41.35 acc), 0.1 better for G2P and historical normalization; "as the dataset decreases in size, a model with a larger dropout value performs slightly better" — [Wu et al. 2021](https://arxiv.org/abs/2005.10213)
- Other dropout settings that won: Dakshina word Transformer dropout 0.36, sentence Transformer 0.1; IndicXlit 0.5 — [Dakshina](https://arxiv.org/abs/2007.01176); [Aksharantar](https://arxiv.org/abs/2205.03018)
- EDI NEWS 2018: variational dropout 0.2 on RNN inputs/states plus **source/target character dropout 0.1** (drop whole tokens); removing dropout cost up to ~7 acc points (EnVi 0.458 → 0.390) — [Grundkiewicz & Heafield 2018](https://aclanthology.org/W18-2413/)
- EDI also used **exponential smoothing of parameters (EMA) with factor 0.0001**, combined with ensembles of independently trained models; they note ensembles of independent models beat ensembles of checkpoints from one run due to diversity. Adam lr 0.003, ×0.9 decay on no improvement, validate every 500 batches, early-stop after 5 non-improving validations, select by dev accuracy; max input length 80 chars — [Grundkiewicz & Heafield 2018](https://aclanthology.org/W18-2413/)
- Checkpoint averaging: "Use it. Averaging 8 checkpoints takes about 5 minutes, so it is a 'BLEU boost for free'" — [Popel & Bojar 2018](https://arxiv.org/abs/1804.00247)
- Revisited: results "confirm the necessity of applying checkpoint averaging for optimal performance", but the loss landscape between converged checkpoints is flat, so weighted/fine-tuned averaging gives little over a simple mean — [Gao et al. 2022](https://arxiv.org/abs/2210.11803)
- Batch size/LR/warmup tips: larger batch can be beneficial and can be raised by excluding over-long training sentences (max_length); on divergence, add gradient clipping and/or more warmup, else lower LR; decreasing warmup at fixed LR raises the peak LR under the noam schedule; on multi-GPU keep the single-GPU-optimal LR — [Popel & Bojar 2018](https://arxiv.org/abs/1804.00247)
- Training length: results after the first hours can mislead; large datasets keep improving for days; convergence time does not transfer between dataset sizes — [Popel & Bojar 2018](https://arxiv.org/abs/1804.00247)
- R-Drop (KL between two dropout-perturbed forward passes, α=5 for translation): >2.0 BLEU gains on 8 IWSLT tasks (~170K training pairs each); WMT14 En→De 29.12 → 30.91 with vanilla Transformer. It needs more training to converge but reaches a better optimum; cost per step is similar to doubling the batch — [R-Drop](https://arxiv.org/abs/2106.14448)
- Back-translation / synthetic data: EDI's back-translations dramatically improved systems *into* English (ThEn dev 0.534 → 0.728, ChEn 0.365 → 0.759), while forward-translations for the other direction gave little or slightly negative change — [Grundkiewicz & Heafield 2018](https://aclanthology.org/W18-2413/)
- Data augmentation/self-training used by winners in low-resource G2P: IMS self-training (winner 2020); CUZ substring-recombination nonce examples; UBC self-training on Wikipedia did *not* help — [SIGMORPHON 2020 G2P](https://aclanthology.org/2020.sigmorphon-1.2/)
- fp16: Kasai et al. trained and decoded in half precision in fairseq (V100) — [Kasai et al. 2021](https://arxiv.org/abs/2006.10369)

### Inferences
- Practical default for 500K pairs on 2×T4: pre-LN Transformer, Adam(0.9, 0.98), peak LR ~5e-4–1e-3 with 4k–8k warmup then inverse-sqrt or cosine, LS 0.1, dropout 0.1–0.2 (go to 0.3 if dev CER plateaus early), **token-based batches of roughly 25K–50K chars per update via gradient accumulation**, length-bucketed batching, grad clip 1.0; average the last 5–10 checkpoints or keep an EMA (decay ~0.999–0.9999) and evaluate the EMA weights.
- Add R-Drop (α≈1–5) or source-character dropout as a second regularizer once the baseline overfits; budget ~1.5–2× compute.
- Back-translation-style augmentation is plausible if extra monolingual Arabic text is allowed (Arabic→Franco reverse model generating synthetic Franco); EDI's result suggests the gain is largest when the synthetic side is the *source* (i.e., generate Franco inputs from real Arabic outputs).
- On T4 (no bf16), use fp16 autocast with dynamic loss scaling (torch.cuda.amp GradScaler); keep softmax/LayerNorm/loss in fp32 (default under autocast). This is standard practice, not verified in the sources above.

### Gaps
- No source found with a controlled comparison of EMA vs. checkpoint averaging on character tasks.
- No source quantifying R-Drop specifically on character-level transduction.
- Did not find T4-specific fp16 loss-scaling guidance in a citable primary source within the tool budget.

---

## Q4. Decoding: beam size, length normalization, MBR, ensembling, R2L reranking, n-best reranking — typical gains

### Takeaway
Ensembling independent models is the single most reliable decode-time gain (+~1–2.5 abs accuracy at word level in NEWS; 4.5 abs WER in SIGMORPHON 2021 English), R2L reranking adds a further ~0–3 points on some pairs, and LM reranking helps when the LM has good coverage. Beam sizes 4–10 with length normalization are standard; MBR is a principled way to optimize CER directly but no character-task gains were verified.

### Cited Findings
- EDI: ensemble of 4 independently trained L2R models (each with EMA weights) → 20-best list → rescored with 2 right-to-left models; beam 10 with scores normalized by length. Gains on dev (Acc): ensemble×4 over single: EnHi +2.3, EnTa +1.4, EnKa +2.0, ThEn +2.3, ChEn +1.9; R2L reranking on top: PeEn +2.9 (0.407→0.436), EnVi +1.6, EnHi +1.1, ChEn −0.1, EnTh −0.2 — [Grundkiewicz & Heafield 2018](https://aclanthology.org/W18-2413/)
- SIGMORPHON 2021: 7-model ensemble (Dialpad-1) reduced US-English WER 41.94 → 37.43, whereas a 3-model ensemble only reached 41.72 and a single Transformer 41.58 — ensemble size/diversity mattered — [SIGMORPHON 2021 G2P](https://aclanthology.org/2021.sigmorphon-1.13/)
- Majority-vote ensembles of different random seeds (CU 2020), 10-component majority-vote baseline (2021), genetic-algorithm-selected ensembles (IMS, 2020 winner), and posterior-based selection between two models (UZH-3, beat components on most languages) — [SIGMORPHON 2020 G2P](https://aclanthology.org/2020.sigmorphon-1.2/); [SIGMORPHON 2021 G2P](https://aclanthology.org/2021.sigmorphon-1.13/)
- Beam sizes used: 5 (SIGMORPHON 2020 baselines; Kasai et al. with length penalty 1.0), 4 (2021 baseline), 10 (EDI); Wu et al. got SOTA with **greedy** decoding on word-level tasks — [SIGMORPHON 2020 G2P](https://aclanthology.org/2020.sigmorphon-1.2/); [SIGMORPHON 2021 G2P](https://aclanthology.org/2021.sigmorphon-1.13/); [Grundkiewicz & Heafield 2018](https://aclanthology.org/W18-2413/); [Wu et al. 2021](https://arxiv.org/abs/2005.10213)
- Character-level models' translation quality "does not degrade with increasing beam size at decoding time" (unlike subword models) — [Libovický et al. 2022](https://aclanthology.org/2022.findings-acl.194/)
- LM reranking: IndicXlit's unigram word-LM reranking of top-4 gave ~12% average accuracy improvement (helps native frequent words, not rare words/named entities); Dakshina's noisy channel (char pair-LM + word trigram LM over k-best) beat a sentence Transformer in 9/12 languages — [Aksharantar](https://arxiv.org/abs/2205.03018); [Dakshina](https://arxiv.org/abs/2007.01176)
- Covering grammars (constraining decoding to a finite-state set of permissible outputs) gave statistically significant small gains in text normalization (English Kaggle sentence acc 89.58 → 90.09) and reduce "silly" errors — [Zhang et al. 2019](https://aclanthology.org/J19-2004/)
- MBR: "a robust decision rule for NMT"; quality improves with more computation (larger hypothesis space / more samples for Monte Carlo estimation of expected utility); main challenges are building the hypothesis space and keeping utility computation tractable — [Eikema & Aziz](https://arxiv.org/abs/2108.04718)
- Bidirectional decoding (L2R+R2L simultaneously) was the focus of the best 2023 inflection system — [SIGMORPHON 2023 Task 0](https://aclanthology.org/2023.sigmorphon-1.13/)

### Inferences
- Recommended decode stack (in order of expected value per GPU-hour): (1) checkpoint-average/EMA each model; (2) ensemble 3–5 independently trained models by averaging log-probs at each step (requires identical vocab); (3) beam 4–8 with length normalization (α≈0.6–1.0); (4) rescore an n-best (e.g., union of ensemble beams, n≈8–16) with R2L models and optionally a char-level Arabic LM trained on the target side; (5) MBR over the pooled n-best with utility = −character edit distance, which directly targets CER.
- For sentence-level CER, MBR/consensus on the n-best tends to fix local character errors where beam candidates differ only slightly; with paragraph-length outputs, segment-level MBR (per line) keeps the n² edit-distance cost manageable.
- Ensembling heterogeneous models with different tokenizations (e.g., char vs. BPE) can't use logit averaging; use n-best pooling + MBR/rerank or a ROVER-style character vote after alignment instead.

### Gaps
- No primary source found quantifying MBR-with-edit-distance gains on transliteration/G2P CER specifically (only NMT evidence verified).
- No source found quantifying length-normalization α sensitivity for character-level outputs.
- Logit-averaging vs. majority-vote ensembling was not compared head-to-head in the sources read.

---

## Q5. Long inputs: segmentation into sentences/lines, reassembly, max lengths

### Takeaway
Prior systems almost always operate on short units: words, or sentences segmented by newline then a sentence splitter. Sentence-level Transformers suffer hallucination/stopping errors that grow with length, so split rows at newlines (and long lines at sentence/punctuation boundaries) and cap training/inference segments, then reassemble deterministically.

### Cited Findings
- Dakshina segmentation: first use existing newline segmentation, then the ICU sentence segmenter per locale, plus NFC normalization; sentences filtered by script-character ratios — [Dakshina](https://arxiv.org/abs/2007.01176)
- Max lengths used: EDI capped training inputs at 80 characters; Dakshina's LSTM capped output at 50 characters (word level) — [Grundkiewicz & Heafield 2018](https://aclanthology.org/W18-2413/); [Dakshina](https://arxiv.org/abs/2007.01176)
- Transformer advantage over RNN shrinks as output length grows (word level) — [Wu et al. 2021](https://arxiv.org/abs/2005.10213)
- Sentence-to-sentence Transformer for TN made "unrecoverable" errors incl. stopping problems and hallucinated substitutions; Google's production approach instead normalizes token-by-token with sentence context, which was more accurate (97.75% vs 96.53% sentence acc) — [Zhang et al. 2019](https://aclanthology.org/J19-2004/)
- Excluding overly long training sentences allows a larger batch, which can be beneficial — [Popel & Bojar 2018](https://arxiv.org/abs/1804.00247)
- Character-level models are much slower due to sequence length (5.6× training, 4.7× inference slowdown vs subwords reported by Libovický & Fraser 2020) — [Libovický et al. 2022](https://aclanthology.org/2022.findings-acl.194/)
- Shazal et al. transliterate complete utterances (with word merges/splits encoded by special symbols) rather than isolated words, for Arabizi — [Shazal et al. 2020](https://aclanthology.org/2020.wanlp-1.15/)

### Inferences
- For paragraph rows: split on newline first (always realign 1:1 if both sides have the same number of lines; check this on training data), then split long lines at sentence punctuation into chunks of ≲128–256 chars; train on chunks; at inference decode chunks independently (batched by length) and rejoin with the original separators. Keep the newline/separator as a non-model, deterministic piece of the pipeline so line structure is never hallucinated.
- If training pairs can't be reliably aligned below the row level, train on rows with length cap + bucketing, and add a small fraction of concatenated multi-sentence examples so the model also handles long contexts; at test time still prefer splitting.
- Attention cost is O(L²): halving segment length roughly quarters attention memory, allowing much larger token batches on 16 GB T4s — which Q2/Q3 evidence says matters for Transformer quality.
- Guard against stopping failures with a max output length ≈ 1.5–2× input length plus a length-ratio check, and fall back to a second model/beam when output/input length ratio is anomalous.

### Gaps
- No source found that directly measures CER vs. segment length for sentence-level transliteration, or compares "segment-then-reassemble" vs. whole-paragraph decoding.
- No source found on sliding-window/overlap decoding for character transduction.

---

## Q6. Word vs character vs subword (BPE/unigram) vocabularies for transliteration

### Takeaway
Character vocabularies are the standard and best-supported choice for transliteration (inputs are noisy, non-standard spellings; outputs are near-monotonic character mappings). Subwords are used mainly for speed at sentence level (Dakshina used 32K wordpieces for its sentence model) and win in translation, but character models are more robust to source noise and less beam-sensitive. Word-level context features help (FastText embeddings in Arabizi; word features in TN).

### Cited Findings
- Dakshina: single-word Transformer used single characters as tokens; full-sentence Transformer used a joint 32K wordpiece vocabulary (and still lost to a char-pair-LM + word-LM noisy channel in 9/12 languages) — [Dakshina](https://arxiv.org/abs/2007.01176)
- EDI NEWS 2018 winner: characters as tokens, with whitespace mapped to a special symbol; source and target vocab identical — [Grundkiewicz & Heafield 2018](https://aclanthology.org/W18-2413/)
- UJUS (NEWS 2018) trained both BPE and character-segmented RNN/CNN systems and ensembled them — [NEWS 2018 report](https://aclanthology.org/W18-2409/)
- Arabizi: modeling as **character-level** seq2seq "to mitigate the noise and variability", plus word-level FastText embeddings for broader context — [Shazal et al. 2020](https://aclanthology.org/2020.wanlp-1.15/)
- Text normalization context encoders: char 97.87%, wordpiece 97.76%, word-feature 98.20% sentence acc (English standard) — the word-feature model best, char and wordpiece similar — [Zhang et al. 2019](https://aclanthology.org/J19-2004/)
- Character-level MT (large data) still lags subword MT and shows no better domain robustness or morphological generalization, but it **is more robust to source-side noise** and quality does not degrade with larger beams; char models are ~5× slower; a convolutional sublayer halved the char–subword gap at +30% params (Gao et al. 2020) — [Libovický et al. 2022](https://aclanthology.org/2022.findings-acl.194/)
- Decomposing complex symbols into smaller units helps: hangul→jamo gave 46% relative WER reduction in Korean G2P — [SIGMORPHON 2020 G2P](https://aclanthology.org/2020.sigmorphon-1.2/)
- NFD decomposition used internally by the 2021 G2P baseline; Dakshina applied NFC — [SIGMORPHON 2021 G2P](https://aclanthology.org/2021.sigmorphon-1.13/); [Dakshina](https://arxiv.org/abs/2007.01176)

### Inferences
- For Franco→Arabic, use character tokens on both sides (source vocab ~ Latin letters + digits 2/3/5/7/8/9 + punctuation; target ~ Arabic letters/diacritics + punctuation). CER is computed on characters, and char outputs avoid subword segmentation artifacts.
- If speed limits model size/ensembles, a reasonable compromise is **subword (small BPE/unigram, e.g., 1–4K) on the source side only, characters on the target side**, which shortens encoder sequences without changing CER-relevant output granularity — this is an inference; not directly validated in the sources read.
- Allowed pretrained *embeddings* (e.g., FastText trained on Arabizi/Arabic) can be injected as word-level features concatenated to char embeddings of each word's characters, as in Shazal et al. and Zhang et al.'s word-feature encoder.
- Normalize Unicode consistently (NFC or NFKC for Arabic presentation forms; unify alef/yaa/taa-marbuta variants only if the metric/references do) before computing CER; scoring mismatches can dominate small model gains (cf. NEWS 2018 Persian/Arabic character-encoding mismatch issue in the test set — [NEWS 2018 report](https://aclanthology.org/W18-2409/)).

### Gaps
- No controlled study found comparing char vs BPE vs unigram tokenization specifically for sentence-level romanized→native transliteration at ~500K pairs.
- No source found on Franco-Arabic (Egyptian/Levantine "3, 7, 2" numerals) tokenization specifics beyond Shazal et al.'s preprocessing.
