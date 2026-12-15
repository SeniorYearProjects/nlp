# Win the Franco CER race on data

The lowest achievable CER on this competition will come from the data pipeline, not from a bigger model or a cleverer decoder. The team's own first attempt shows this. On a held-out test-like split, a weighted 4-model Transformer ensemble scored **6.40% CER overall but only 3.01% on rows whose line counts match**. The roughly 24% of rows whose targets are rewritten or MSA-ized text produce about two thirds of all errors. Meanwhile, extra seeds, beam 8, length-penalty sweeps and right-to-left reranking each moved CER by **0.01 points or less** (all team's own measurements). A from-scratch rebuild should therefore spend its first weeks on four data tasks: locking down the scorer and the rules; auditing and tagging the five noise classes; building a deduplicated, multi-slice dev set; and setting up line-level training with a "train on everything, then fine-tune on clean test-like rows" curriculum. Every rubric experiment should then double as a component of the final system: three encoder representations, a character-level vs word-level study, and BiLSTM vs Transformer. That leaves a small, rehearsed decoding stack for test day: Arabic-only constrained beam search, a 3–5 model ensemble, MBR selection, and optionally a single distilled student as a fast fallback. The binding constraints are rules, compute and scoring, not modelling ideas. Any pretrained model or external dataset scores zero. The hidden test arrives one day before delivery and must be decoded on Kaggle T4s. And nobody yet knows whether the competition pools CER or averages it per row, which on the team's held-out split is the difference between **6.40% and 4.56%**.

## Rewritten rows set a floor that no transliterator can cross

Start from the error budget, because it changes what "winning" means. In the team's held-out test-like split, about two thirds of the 6.40% pooled CER comes from rows whose reference is a rewritten text with a different line count from the source. That leaves roughly **2 points of "transliteration error" and about 4 points of "the reference says something else"** (team's own measurements; the split is approximate because the two-thirds figure was measured on test-like dev). Even a perfect transliterator would still score around 4% on that distribution. A 20% relative improvement on clean rows, which is a large gain in this literature, buys only about 0.4 points. Every other team faces the same floor, so rankings will be decided by three things: who squeezes the matched rows hardest, who avoids blowing up on the mismatched ones (hallucinated lines, runaway repetition, Latin leakage), and whether the hidden test is even as noisy as the training data.

That last point is genuinely unknown, and it should shape model selection. The TA's statement that test input is Latin-only implies the test set was filtered on at least the source side. If the targets were filtered too, the relevant regime is the 3.01% matched-row world, and transliteration quality decides the ranking. If not, the floor dominates. The literature supports evaluating on several deliberately different dev sets rather than one random split. Random splits "lead to overly optimistic performance estimates", and Søgaard et al. recommend "multiple biased splits" when the test construction is unknown ([Søgaard et al. 2021](https://arxiv.org/abs/2005.00636)). The practical rule: only promote a change if it helps on both a strict clean slice and a natural test-like slice.

Scoring is the second unknown. The standard implementations (jiwer, torchmetrics and HuggingFace `evaluate`) all compute **corpus-pooled CER**: total edits divided by total reference characters, with internal spaces counted ([torchmetrics cer.py](https://github.com/Lightning-AI/torchmetrics/blob/master/src/torchmetrics/functional/text/cer.py); [jiwer process.py](https://github.com/jitsi/jiwer/blob/master/src/jiwer/process.py); [HF evaluate cer.py](https://github.com/huggingface/evaluate/blob/main/metrics/cer/cer.py)). Pooled CER is therefore the right default to optimize. The team's gap between pooled (6.40%) and per-row mean (4.56%) CER shows that errors concentrate in long rows, which is consistent with rewritten paragraphs. Per-line scoring is hard to imagine when reference and hypothesis line counts differ, so the output must preserve the source's line structure deterministically under every scoring hypothesis. Unicode details can also swing scores. NEWS 2018 had a Persian/Arabic character-encoding mismatch in its test set ([NEWS 2018 report](https://aclanthology.org/W18-2409/)). So emit NFC text that follows the majority conventions of the training targets.

Published Egyptian work gives no CER benchmark to aim at. The strongest Egyptian system, a character-level GRU seq2seq on LDC BOLT data with in-domain fastText word features, reports **80.6% word accuracy and 58.7 BLEU** on blind test, +9.9 points over a dictionary baseline ([Shazal et al. 2020](https://aclanthology.org/2020.wanlp-1.15/)). Human annotators on that corpus agree on only **86.4% of words**, and 60% of their disagreements are spelling-convention choices such as hamza and Alif/Ya ([Bies et al. 2014](https://aclanthology.org/W14-3612/)). Exact-character CER punishes every one of those convention mismatches. Matching the training targets' majority spelling is a first-class objective, not a cosmetic detail.

## Phase 1: cleaning, aligning and splitting set the ceiling

### Five noise classes, each with a different treatment

The team measured that **about 33% of targets contain Latin letters, about 17% of sources contain Arabic script, and about 24% of test-like rows have rewritten targets with mismatched line counts**. A peer team in the same course independently reports the same 33% Latin figure. It also reports that targets keep diacritics in 83% of rows, that non-empty lines align in 88% of rows, and that a typical row is a whole document (median about 2,000 Franco characters and 13 lines) ([mostafasamiir/arabizi-transliteration](https://github.com/mostafasamiir/arabizi-transliteration)). That README is self-reported and unverified, but its numbers match the team's own.

The MT noise literature says these classes are not equally harmful. **Copy noise, where the target is left in the source script, is catastrophic for neural seq2seq.** Five percent of it cut NMT by 9.6 BLEU (27.2 → 17.6) ([Khayrallah & Koehn 2018](https://arxiv.org/abs/1805.12282)), and just 1% cost 3.3 BLEU at beam 20 ([Ott et al. 2018](https://arxiv.org/abs/1803.00047)). Wrong-language or untranslated *source* noise cost at most 0.7 BLEU ([Khayrallah & Koehn 2018](https://arxiv.org/abs/1805.12282)). Latin spans in targets are partial copy noise, and they are also directly penalized because the output must be Arabic-only. So they come first. Arabic-script sources are a mild train/test mismatch: keep them in stage-one training with a tag and exclude them from the final fine-tune set. Rewritten targets teach translation behaviour. Detect them with line-count mismatch, a character length-ratio band (the peer team reports 0.72–1.04 for clean rows), and the edit distance between a rule-romanized target and the Franco source. All three are cheap, Bicleaner-style adequacy features ([Sánchez-Cartagena et al. 2018](https://aclanthology.org/W18-6488/)). Once an Arabic→Franco model exists, add **dual conditional cross-entropy**, the method that won the WMT18 filtering task ([Junczys-Dowmunt 2018](https://aclanthology.org/W18-6478/)). Do not use the LASER/LaBSE-style embedding filters that won WMT19: they are pretrained models, so they are disallowed here.

Do not simply delete the noisy rows. HintedBT shows that **tagging data by quality bin instead of filtering it** lets the model learn from noisy data, and a single-token tag on synthetic data matches or beats noising ([Ramnath et al. 2021](https://arxiv.org/abs/2109.04443); [Caswell et al. 2019](https://arxiv.org/abs/1906.06442)). Here the noise classes are detectable by deterministic rules, so prepend tags such as `<clean>`, `<rewritten>`, `<latin_tgt>` and `<arabic_src>`, then decode with `<clean>`. Decoding the natural test-like dev slice with and without the tag is a cheap experiment that tests whether any rewriting behaviour is predictable from the source.

### Preprocessing choices that survive a justification paragraph

The rubric requires *justified* preprocessing, so every step should be a dev ablation.

On the source side, the recommended steps are:

- **Lowercase and NFC-normalize.** Every Arabizi system does this.
- **Keep the letter-digits 2, 3, 5, 7 and the Egyptian 3' (غ) and 8.** They carry phonemes: in Egyptian Franco, 2 = ء/ق, 3 = ع, 5 = خ, 7 = ح and 3' = غ ([arXiv 2608.02555](https://arxiv.org/pdf/2608.02555)). Numerals in context (2020, "3 days") stay as they are and the model learns from context.
- **Collapse runs of three or more identical characters to two**, as Darwish, 3ARRIB and Shazal all did ([Shazal et al. 2020](https://aclanthology.org/2020.wanlp-1.15/)). Treat this as an ablation, not a default. References may keep long laugh runs (ههههه), and the peer team chose not to squash for that reason.

On the target side, **do not normalize Alif/Ya or hamza**. Shazal found normalization lowered accuracy by 0.1% and did not apply it. The peer team estimates that Alif/Ya variants are 2.47% of target characters, every one of which counts under exact CER. Keep diacritics wherever the training majority keeps them. LipiMix, the closest CER-measured analogue (romanized Nepali → Devanagari), is a useful justification: normalization moved CER from **8.64% to 6.03%**, while a 4× variant-dictionary augmentation added only about 0.07 points ([LipiMix](https://arxiv.org/abs/2611.41692)). Preprocessing is worth more than augmentation.

### Line-level training with deterministic reassembly

Split rows on newlines. Train on line pairs from rows whose line counts match, which is about 88% of rows per the peer README. Cut long lines at punctuation into chunks of at most 256 characters. At inference, decode each line independently and rejoin with the source's separators, so the model can never hallucinate line structure. Wherever results were compared, the evidence favours short units. Sentence-level Transformers for text normalization suffered "unrecoverable" stopping and hallucination errors ([Zhang et al. 2019](https://aclanthology.org/J19-2004/)), and EDI capped training inputs at 80 characters ([Grundkiewicz & Heafield 2018](https://aclanthology.org/W18-2413/)). Context still matters: Dakshina's sentence-context systems roughly halved Hindi word error rate relative to word-by-word transliteration ([Dakshina](https://arxiv.org/abs/2007.01176)). Lines are the right unit, not words. Keep a small fraction of multi-line examples so the model handles newline-free run-on text. For unequal line counts, a Gale-Church-style dynamic-programming aligner with 1–1, 1–2 and 2–1 moves can recover line pairs. It should use romanized-edit-distance cost, not embeddings ([Thompson & Koehn 2019](https://aclanthology.org/D19-1136/)). Rows that still align poorly *are* the rewritten class.

### A dev set that cannot leak and cannot lie

Near-duplicates leak across random splits: **over 4% of validation sets** in standard NLP datasets overlapped with training ([Lee et al. 2022](https://arxiv.org/abs/2107.06499)). Normalize Franco sources, cluster near-duplicates with MinHash over character 5-grams (Jaccard ≥ 0.8, confirmed by edit similarity ≥ 0.8), and assign whole clusters to train or dev. Then build three dev slices:

- **A, strict test-like:** Latin-only source, Arabic-only target, matched line counts, high similarity.
- **B, natural test-like:** Latin-only source, with rewritten rows at their natural rate of about 24%.
- **C, a long-row slice.**

Report pooled CER, per-row-mean CER, WER and exact match on each, plus the matched/mismatched split. The team's own numbers show these diverge sharply. Because many pipeline deltas are tiny, use paired bootstrap tests, as Gorman & Bedrick recommend for small differences ([Gorman & Bedrick 2019](https://aclanthology.org/P19-1267/)). The first attempt's 0.01-point moves are indistinguishable from noise.

## Phase 2: rubric experiments that also build the final system

Each rubric requirement can be an ablation whose winner goes straight into the final system. Two papers from NYU Abu Dhabi's CAMeL Lab supply ready-made experiment templates. Watson et al. compared "no word features vs word2vec vs fastText" inside a character seq2seq. **fastText word features lifted F1 from 66.49 to 70.15**, while **word2vec features scored *below* no word features at all (63.33)**, because word2vec cannot handle OOV, noisy words ([Watson et al. 2018](https://aclanthology.org/D18-1097/)). Shazal et al. compared a word-level dictionary, a whole-line character seq2seq and a word-in-context character seq2seq on Egyptian Arabizi. The dictionary scored 76.7% word accuracy, line-level 74.8% and word-in-context 84.2%. The dictionary was "almost as good" on seen words but lost badly on unseen ones ([Shazal et al. 2020](https://aclanthology.org/2020.wanlp-1.15/)).

The three-plus feature representations should all feed the encoder of one architecture, so they form a clean ablation:

1. **Learned character embeddings** (the one-hot baseline).
2. **Hashed character n-gram embeddings** (2–4-grams summed per character, fastText-style).
3. **An in-domain fastText vector of the Arabizi word each character belongs to**, concatenated at every timestep. This is Shazal's exact recipe: window 2, minimum n-gram 2, trained only on the provided Franco text.
4. Optionally, word2vec in place of fastText as a contrast that reproduces Watson's negative result.
5. **Pretrained Arabic-script embeddings**, which the TA allows, used on the output side. Every downloadable option is Arabic-script only. The researchers found no Arabizi tokens in a 60,000-row sample of `cc.arz.300` ([fastText crawl vectors](https://fasttext.cc/docs/en/crawl-vectors.html)), so these vectors cannot represent the input. Their legitimate uses are as an n-best reranking feature (in-vocabulary rate, frequency) or as a tie-breaker between hamza and taa-marbuta variants. The Egyptian `cc.arz.300.vec.gz` is the practical choice at 208 MB and 356K words, under CC BY-SA 3.0. AraVec has no licence file ([GitHub API](https://api.github.com/repos/bakrianoo/aravec)). No published result shows these vectors helping Arabizi, so treat any gain as something to prove on dev.

The **character-level vs word-level investigation** runs three systems: a word-level most-frequent-mapping dictionary (MLE) with character fallback, a pure character Transformer, and the character Transformer plus word features. Report CER separately for seen and unseen source words, which is where Shazal's effect shows. The **two-model comparison** is already half-measured: the team's character BiLSTM-attention scored **9.83% vs 8.79%** for a pre-LN Transformer on full dev (team's own measurement). Re-running both with the cleaned data and the same representations gives a fair comparison. Wu et al. warn that a character Transformer beats BiLSTM-attention **only with large batches (≥128 sequences, ideally around 400) and warmup** ([Wu et al. 2021](https://arxiv.org/abs/2005.10213)), so document batch size as part of the comparison. A classical third baseline makes the table richer at low cost: rule-based digit/letter mapping candidates ranked by a KenLM character n-gram trained on the target side only. 3ARRIB's FST + morphology + 5-gram LM is the Egyptian precedent (69.4% vs 63.1% on blind test) ([Al-Badrashiny et al. 2014](https://aclanthology.org/W14-1604/)).

| Rubric item | Experiment to run | What goes in the report | Also improves the score? |
|---|---|---|---|
| Preprocessing (justified) | Ablate lowercase, elongation collapse, NFC, tagging, line splitting; show that Alif/Ya normalization hurts | Noise-class statistics (33% / 17% / 24%), one dev-CER delta per step, why digits 2/3/5/7 stay | Yes: the cleaned and tagged data is the final training set |
| ≥3 feature representations | Character embeddings vs + hashed n-grams vs + in-domain fastText word vectors (± word2vec contrast); `cc.arz` as a reranking feature | CER table on dev A and B; OOV argument for fastText over word2vec | Yes: the best combination is the final encoder input |
| Character vs word investigation | MLE dictionary vs character Transformer vs character + word features; seen/unseen split | Seen/unseen CER and WER; why character-level wins on OOV | Partly: the dictionary becomes a reranking or ensemble signal |
| ≥2 models on own dev | BiLSTM-attention vs deep-shallow Transformer (+ rules+KenLM baseline) | CER, WER, exact match, parameters, training hours, decode speed | Yes: diverse members for ensembling or reranking |
| Testing | Frozen `predict.py` on dev slices, then the hidden test | Pooled and mean CER, matched/mismatched split, final leaderboard | Yes |
| Error analysis | Categorize 200+ errors: rewritten reference, hamza/Alif/Ya, ة/ه, ى/ي, English-word Arabization, word joins, diacritics, Latin leakage | Category shares, worked examples, floor estimate | Yes: it guides the final data fixes |
| Understanding and workload | One owner per pipeline stage, all four rehearse the full pipeline | Contribution table | Indirectly |

## Phases 3–4: a right-sized Transformer, a curriculum, and a short decoding stack

### Train smaller and faster, then anneal toward clean data

The first attempt's best single model was a roughly 123M-parameter pre-LN Transformer (12 encoder layers, 4 decoder layers) trained on Kaggle T4s, because Colab A100s were unavailable (team's own measurement). The literature suggests a **deep-encoder/shallow-decoder model of about 30–60M parameters** (d = 384–512, 8–12 encoder layers, 2–4 decoder layers). Decode time is dominated by the autoregressive decoder, and "given a sufficiently deep encoder, a single-layer autoregressive decoder can substantially outperform strong non-autoregressive models with comparable inference speed" ([Kasai et al. 2021](https://arxiv.org/abs/2006.10369)). The point is not that small beats big. It is that a smaller model buys **many more experiments per GPU-hour and a test-day decode that fits the time window**. Verify on dev A that it matches the 123M model before committing.

The training recipe comes from the character-transduction literature:

- Adam with β2 = 0.98, warmup of about 4k steps then inverse-sqrt decay, and label smoothing 0.1. Both settings helped character tasks ([Wu et al. 2021](https://arxiv.org/abs/2005.10213)).
- Dropout 0.1–0.3. 0.3 was best for transliteration in Wu et al.
- Token batches of 25–50K characters via gradient accumulation, length-bucketed, with fp16 autocast.
- Checkpoint averaging or an exponential moving average (EMA) of weights. Popel & Bojar call averaging "a BLEU boost for free" ([Popel & Bojar 2018](https://arxiv.org/abs/1804.00247)), and Gao et al. confirm it is necessary for optimal performance ([Gao et al. 2022](https://arxiv.org/abs/2210.11803)).
- R-Drop as an optional second regularizer: more than +2 BLEU on 170K-pair tasks, at about twice the compute per step ([Liang et al. 2021](https://arxiv.org/abs/2106.14448)).

Schedule training as a curriculum. Stage one uses all non-catastrophic data with quality tags. Stage two fine-tunes on the strict clean test-like subset. Fine-tuning a noisy-trained model on a small trusted set gave **+2.4 to +7.5 BLEU**, and gradual noise annealing added another +0.4 to +2.2 ([Wang et al. 2018](https://arxiv.org/abs/1809.00068)). The team already saw the direction of this effect: fine-tuning on cleaned test-like data plus weighted ensembling moved test-like dev from 5.55% to 5.465% (team's own measurement). The rebuild should make the curriculum the plan from week one rather than a late fix.

### One reverse model, three jobs

Train an **Arabic→Franco model** early. It is allowed because it uses only the provided data, and it pays off three times. First, it supplies the reverse direction for dual cross-entropy filtering. Second, it **back-transliterates the Arabic side of rewritten rows** into synthetic Franco, which turns roughly a quarter of the data from noise into tagged `<bt>` pairs. Sample several variants rather than taking the beam output, because sampled back-translation beats beam back-translation ([Edunov et al. 2018](https://arxiv.org/abs/1808.09381)). For EDI's transliteration systems, back-translated sources raised Thai→English dev accuracy from 0.534 to 0.728 ([Grundkiewicz & Heafield 2018](https://aclanthology.org/W18-2413/)). Salvaging the rewritten rows this way is the notes' untested inference, so ablate it. Third, it provides the channel score p(source | hypothesis) for **noisy-channel reranking**, which reached up to +3.2 BLEU and "consistently outperform[s]" both right-to-left reranking and ensembles of direct models ([Yee et al. 2019](https://arxiv.org/abs/1908.05731)). The first attempt never tried this, and it is the one decode-side idea with evidence that it beats what was already saturated.

### Repair Latin targets with a teacher, then distill

Once a clean-fine-tuned ensemble exists, decode every training source with it. Then **replace the Latin spans in targets with the teacher's Arabic renderings**, and drop pairs whose teacher-vs-reference CER exceeds a dev-tuned threshold. The MT analogue keeps pairs with TER < 0.8 against the reference; it removed about 12% of data and gained +2 BLEU over the single baseline ([Freitag et al. 2017](https://arxiv.org/abs/1702.01802)). Training one student on the ensemble's outputs (sequence-level knowledge distillation) recovers most of the ensemble gain in a single model: **+1.4 BLEU from forward translation alone**, and **+2 BLEU** when combined with the TER filter. Kim & Rush found that distillation "seem[s] to eliminate the need for beam search" ([Kim & Rush 2016](https://arxiv.org/abs/1606.07947)). This is the test-day compute hedge: a distilled student decoded greedily is a near-ensemble submission that finishes in a fraction of the time. Mix distilled targets with the originals (as Gordon & Duh do) rather than replacing everything. A competition scored against annotators' spellings still rewards minority conventions where the references use them ([Gordon & Duh 2019](https://arxiv.org/abs/1912.03334)).

### Decoding: a few steps that matter

Rank decoding steps by measured value, not by sophistication. **Constrain the output vocabulary to Arabic script from the first model**: banning Latin tokens cut test-like dev CER from 5.66% to 5.55% (team's own measurement), and the TA requires Arabic-only output. **Ensemble 3–5 independently trained models** by averaging log-probabilities. EDI's 4-model ensembles gained 1.4–2.3 accuracy points per language pair ([Grundkiewicz & Heafield 2018](https://aclanthology.org/W18-2413/)), and the team's 3-Transformer ensemble with beam 4 and MBR moved full-dev CER from 8.79% to 8.66%. **Select with MBR using character edit distance as the utility**, which optimizes expected CER directly ([Eikema & Aziz 2021](https://arxiv.org/abs/2108.04718)) and is more robust than beam search to residual copy noise ([Müller & Sennrich 2021](https://arxiv.org/abs/2105.08504)). Add Shazal's runaway-repetition cap (six or more repeats cut to five) and a maximum output length of 1.5–2× the input. Stop there unless noisy-channel or character-LM reranking shows a significant dev gain. The first attempt already showed that beam size, length penalty and right-to-left reranking are worth 0.01 points or less here.

| Lever | Evidence | Realistic effect here | Priority |
|---|---|---|---|
| Clean, tag, line-align, curriculum fine-tune | Wang 2018 (+2.4–7.5 BLEU); copy-noise studies; team: matched rows 3.01% vs 6.40% overall | Largest controllable gain; mainly on matched rows | 1 |
| Arabic-only constrained decoding | Team: 5.66% → 5.55% | About −0.1 points | 1 (free) |
| 3–5 model ensemble + MBR | EDI +1.4–2.3 accuracy; team: 8.79% → 8.66% | About −0.1 to −0.15 points | 2 |
| Teacher repair of Latin targets + distilled student | Freitag +2 BLEU; Kim & Rush | Cleaner labels plus a fast fallback model | 2 |
| Back-transliterated rewritten rows | Edunov; EDI back-translation; untested here | Unknown; ablate | 3 |
| Noisy-channel / target-side character-LM reranking | Yee +3.2 BLEU (with large LMs) | Small; target-only LMs are unproven | 3 |
| Seeds, beam 8, length penalty, R2L rerank | Team: ≤0.01 points each | Noise | Skip |

## Rules, test-day compute and unknown scoring are the real risks

The fastest way to lose is a rule violation, and the temptations are close at hand. Public Egyptian Franco artifacts include a fine-tuned MarianMT checkpoint (`mohamedtolba/opus-mt-tc-big-en-ar-finetuned-franco-to-arabic`), ByT5 Arabizi models, and Arabizi datasets on HuggingFace. Even the Nile-Chat transliteration data was generated partly with an LLM ([HF model search](https://huggingface.co/api/models?search=franco); [Nile-Chat](https://aclanthology.org/2025.arabicnlp-main.25.pdf)). Any of these, used for training, cleaning, teaching or reranking, is a zero. So is using an LLM to repair targets. Three grey areas need a written TA answer before use. First, whether fastText `cc.arz`/AraVec/BPEmb count as allowed "embeddings": they are, but fastText `.bin` files are full subword models. Second, whether a non-neural tool like KenLM is fine (it should be, since it is trained on provided data). Third, whether training fastText on *unlabelled test inputs* is allowed: avoid it unless explicitly cleared. Pin the list of allowed resources in the report's first page.

Test-day compute is the second risk. The hidden test is released one day before delivery, and only the final submission counts. The team trains on Kaggle T4s, whose weekly GPU quota (commonly cited as about 30 hours) the researchers could not verify. Rows are long: a median of about 2,000 characters per the peer README. Character decoding is around 5× slower than subword decoding ([Libovický et al. 2022](https://aclanthology.org/2022.findings-acl.194/)), and beam search times ensemble size multiplies decoder cost. The defence is a rehearsed runbook:

- Benchmark characters per second on a T4 for three tiers: distilled student greedy, single model with beam 4, and full ensemble with MBR.
- Estimate the test size the day it lands and pick the largest tier that finishes with a 50% margin.
- Shard decoding across both Kaggle T4s.
- Submit the fast tier within the first hour as insurance.
- Do a full dry run on a dev slice of test-like size in week 12, and diff outputs against the expected file byte for byte.

Scoring ambiguity is the third. The ranking metric, pooled or per-row, cannot be optimized directly while unknown. But the error budget shows where it bites: under per-row averaging, short rows weigh more, and a hallucinated insertion on a three-character line can cost more than 100% CER for that row. The runaway-repetition guard and length caps matter more there. If the competition exposes a public score, use a couple of the allowed submissions as **controlled one-variable probes** for ambiguous conventions, such as plain vs hamzated Alif or Western vs Indic digits. The first attempt prepared exactly such variant files. Treat the deltas as weak evidence: repeated adaptive submissions overfit a public holdout ([Blum & Hardt 2015](https://arxiv.org/abs/1502.04585)). Make the final pick by dev CER unless the probe moves a large, convention-sized number of characters.

## The phase-by-phase plan, with owners

This schedule assumes roughly ten working weeks ending in the week-13 delivery. If the team starts late, compress phases 2 and 3 but never phases 1 and 6.

| Weeks | Phase | Concrete outputs | Exit criterion |
|---|---|---|---|
| 3 | 0. Lock rules and scorer | Written TA answers (embeddings, KenLM, scoring, normalization); `metrics.py` with pooled/mean CER, WER, exact match and the matched/mismatched split; pinned environment and seeds | Every metric reproducible from one command |
| 3–5 | 1. Data | Noise flags and tags for all five classes; MinHash group split; dev slices A/B/C; line splitting, chunking and alignment; preprocessing ablations | Statistics table and clean/test-like subsets frozen |
| 5–7 | 2. Rubric baselines | MLE dictionary, rules+KenLM, BiLSTM-attention, small deep-shallow Transformer; representation ablation (char, n-gram, fastText, word2vec); seen/unseen analysis | Rubric tables filled; best representation chosen |
| 7–10 | 3. Main system | Tagged stage-one training → clean fine-tune; Arabic→Franco reverse model; back-transliteration ablation; teacher repair of Latin targets; 3–5 diverse members with EMA/averaging; distilled student | Dev A and B both improve over Phase 2 with bootstrap significance |
| 10–11 | 4. Decode and freeze | Arabic-only constrained beam, ensemble, MBR, repetition/length guards; optional channel/LM rerank; timing table per tier; frozen `predict.py` and weights | Code freeze at end of week 11 |
| 12 | 5. Report, demo, rehearsal | Error analysis of 200+ errors; Gradio demo; full test-day dry run; weights uploaded | Dry run reproduces dev CER exactly |
| 13 | 6. Test day and discussion | Fast-tier submission within an hour, then the best tier; one-variable convention probes if useful; final pick by dev | Final submission locked with time to spare |

Split the work by pipeline stage so each member can defend a rubric item from first-hand experience. One member owns **data and preprocessing**: noise flags, alignment, dedup, splits and the error-analysis taxonomy. A second owns **features and the character-vs-word study**: fastText, n-gram hashing, the MLE dictionary, KenLM and the `cc.arz` reranking feature. A third owns **models and training**: BiLSTM, Transformer, the curriculum, the reverse model and distillation. The fourth owns **decoding, inference and delivery**: ensembling, MBR, constraints, timing, `predict.py`, the demo and submissions. Each writes their own report section, and all four rehearse the end-to-end pipeline, since grading covers individual understanding. For the demo, a local Gradio app with `share=True` is the lowest-risk option. Its links expire after one week ([Gradio guide](https://github.com/gradio-app/gradio/blob/main/guides/01_getting-started/02_key-features.md)), and HuggingFace now charges to create Gradio Spaces apart from two free ZeroGPU Spaces ([HF Spaces overview](https://huggingface.co/docs/hub/spaces-overview)).

Another team in the same course has published its plan at [github.com/mostafasamiir/arabizi-transliteration](https://github.com/mostafasamiir/arabizi-transliteration). It proposes an n-gram/dictionary baseline, a character BiLSTM with CTC, an LSTM seq2seq with attention, and a character Transformer on aligned chunks of at most 256 characters; its results section was still empty. Their dataset statistics corroborate the team's own and are worth citing as independent confirmation. Their plan leans on model variety, while this plan argues the gap will be won on data.

## What to do differently from the first attempt

1. **Lock the rules and the scorer in week 3.** Get written TA answers on embeddings, KenLM and the CER definition before writing model code, and report pooled CER, per-row-mean CER, WER and exact match from day one.
2. **Audit the data before training anything.** The noise classes (33% Latin targets, 17% Arabic sources, 24% rewritten rows) should drive the design, not be discovered after the first models.
3. **Make the curriculum the plan, not a patch.** Use tagged stage-one training on everything non-catastrophic, then a clean test-like fine-tune, instead of adding cleaned-data fine-tuning late.
4. **Repair Latin targets with a teacher and constrain decoding to Arabic from the first model.** The Latin ban was worth about 0.1 points; fixing the labels attacks the cause.
5. **Train at line level with deterministic newline reassembly.** Line structure should be something the model cannot get wrong.
6. **Right-size the model.** A deep-encoder/shallow-decoder model of about 30–60M parameters, verified against the 123M baseline, buys more experiments on Kaggle T4s and a feasible test-day decode.
7. **Stop sweeping decoding knobs and seeds.** At 0.01 points or less each, that compute belongs to data work, the reverse model and distillation.
8. **Train an Arabic→Franco model early.** Reuse it for filtering, back-transliteration and noisy-channel reranking.
9. **Design rubric experiments as ablations of the final system.** The representations, the character-vs-word study and BiLSTM vs Transformer should each feed the submission, not sit beside it.
10. **Use a group-split, multi-slice dev set with significance tests.** Never promote a change that helps only one slice or moves CER within noise.
11. **Rehearse test day.** Prepare a timed tier table, a distilled fast fallback, a first-hour insurance submission, and a byte-for-byte dry run in week 12.
12. **Assign ownership by pipeline stage** so every member can defend their rubric item in the discussion.

## Web-search update (Dec 13, 2026)

Live web and GitHub searches filled several of the gaps the research notes could not reach.

**Two course teams have public repos.** [TheMentorIo/egyptian-arabizi-nlp](https://github.com/TheMentorIo/egyptian-arabizi-nlp) is far along: 18 commits, a report, a demo and a submission script. Its promoted model is a 6+6-layer Pre-LN Transformer, and it has three notable design choices:

- The output vocabulary is an 8,192-piece SentencePiece model with atomic "protected-span" tokens, not characters.
- Training uses 2.5M sentence pairs, cut from about 8.9M aligned sentences extracted from `dataset.csv`.
- URLs, emails, dates, times and numbers are masked as protected spans and copied through verbatim.

Its self-reported scores are on its own sentence-level splits:

- **3.78% CER** on a 10,000-sentence held-out set (3.53% on the subset with no Latin in the reference).
- 2.45% on a high-similarity subset.
- 1.25% on 500 hand-checked sentences.

Its previous best, a lexicon + 3-gram-LM Viterbi hybrid, scored 6.23% on the same set. These numbers are **not comparable to the team's 6.40% row-level held-out CER**. The closest like-for-like figure from the first attempt is per-line CER on line-matched rows, **3.55%**, so the two systems look roughly level on aligned text. A direct comparison would need their public dev TSVs and a model that never trained on those rows. [mostafasamiir/arabizi-transliteration](https://github.com/mostafasamiir/arabizi-transliteration) has 85 commits but an empty results table, and its `predict.py` and demo are "not written yet".

What this changes in the plan:

- **Sentence-level alignment is now proven on this dataset.** It is the single largest jump the leading peer team reports (6.23% to 3.78%). It strengthens the line-level-training recommendation and suggests going one level finer, to aligned sentences within lines.
- **Protected spans are a cheap win to copy.** Mask URLs, emails, numbers and dates with placeholders, then restore them after decoding.
- **Characters vs subwords is open again.** A subword target vocabulary worked for the peer team, so add an 8K SentencePiece target vocabulary to the representation ablation.

**Kaggle compute (2026).** Several guides checked against Kaggle's docs between October and December 2026 agree on the following ([fastero](https://fastero.com/blog/kaggle-gpu); [aipricingindex, checked Dec 3](https://aipricingindex.com/deals/kaggle-free-gpu)):

- The free GPU has been **T4 x2 (16 GB each) since 15 September 2026**, and the P100 is retired.
- The quota is **about 30 GPU hours a week** with **12-hour sessions**.

A Kaggle product-feedback thread from 22 Nov 2026 reports **T4 x2 jobs stuck QUEUED for 4+ hours** with a full quota ([Kaggle discussion](https://www.kaggle.com/discussions/product-feedback/760923)). The test-day runbook therefore needs a second compute path: Colab, or a CPU path like the peer team's int8 CPU inference. It must not depend on Kaggle allocating a GPU on time.

**Kaggle Text Normalization Challenge (2017).** The organizers' summary ([Sproat & Gorman, Kaggle blog](https://medium.com/kaggle-blog/a-brief-summary-of-the-kaggle-text-normalization-challenge-11797b7e696f)) found two things. The top English systems relied on hand-built rules per semiotic class plus classifiers, while the top Russian systems were mostly or entirely machine learning. And Google's RNN baseline halved its error on the hardest class when a finite-state filter constrained its output. Both point the same way: hard output constraints such as the Arabic-only mask and protected spans remove "silly errors" that the model alone does not.

**MBR with edit distance.** No transliteration-specific study turned up. The idea comes from speech recognition, where MBR over edit distance and consensus/ROVER-style system combination are standard (Stolcke et al. 1997, as cited in [Xu et al. 2011](https://www.sciencedirect.com/science/article/pii/S0885230811000192)). The direct analogue here is MBR over a **pooled n-best from several different models**, not just one ensemble's beam.

## Conclusion

The first attempt answered the modelling question more thoroughly than it needed to. Transformers beat BiLSTMs, ensembles help a little, and decoding is saturated. The question that remains open is about the data and the scorer. Roughly two thirds of the residual error lives in rows whose references are not transliterations at all. So the competitive margin comes from three places: transliterating the clean rows faster and better, not breaking on the rewritten rows, and correctly guessing which regime the hidden test is in. A team that makes data cleaning, a multi-slice dev set and a rehearsed test-day pipeline its core work will likely beat a team with a larger model.

The less obvious implication concerns grading as well as ranking. The rubric's mandated experiments (multiple representations, character vs word, two models) are cheap to satisfy, and when designed as ablations of the final system they cost almost nothing extra. The real scarce resources are GPU-hours on T4s and the single day between test release and delivery. Budget both as carefully as model capacity.
