# Data cleaning, filtering, augmentation and splitting for noisy seq2seq training data (Franco/Arabizi → Arabic script)

Scope note: Numbers below come from the primary papers, read as full PDFs, unless marked otherwise. Web search was not available during this research. Papers were retrieved by their known arXiv or ACL Anthology IDs, and the arXiv API was used for discovery. Most evidence comes from MT, measured in BLEU, rather than from CER-ranked transliteration, so transfer to this task is marked as inference.

Dataset facts from the assignment, used in the Inferences sections: 542,947 rows with columns ID, Franco and Egyptian, mostly multi-line paragraphs.
- About 33% of targets contain untransliterated Latin letters, i.e. partial copy noise.
- About 17% of sources contain Arabic script.
- In about 24% of test-like rows the target is a rewritten or translated text, often MSA, with a different line count from the source.
- Per the TA, test input is Latin-only, and output must be Arabic-only and transliterate English words.

---

## 1. Filtering methods for noisy parallel corpora (script/LangID, length ratio, dual conditional cross-entropy, model-score filtering, WMT 2018–2020 findings, copy noise)

### Takeaway
Copy noise (target = source, untranslated) is by far the most damaging noise type for neural seq2seq. Even 1–5% of it causes large drops, and it makes the model over-copy at test time. Other noise types (misalignment, wrong-language source, short segments) cost ≤2 BLEU even at 100% added noise. The winning WMT recipe was: cheap hard rules (language/script ID, length ratio, copy detection) → a model-based pair score (dual conditional cross-entropy, or cross-lingual embedding similarity) → threshold or rank. The hard language-ID rule alone removed about 70% of Paracrawl, and was essential.

### Cited Findings
**Khayrallah & Koehn 2018 (noise types)**
- Adding an equally sized raw web-crawled (Paracrawl) corpus to WMT17 De–En gave SMT +1.2 BLEU (24.0→25.2) but dropped NMT by −9.9 BLEU (27.2→17.3) — [Khayrallah & Koehn 2018](https://arxiv.org/abs/1805.12282)
- Manual analysis of raw Paracrawl found these noise types — [Khayrallah & Koehn 2018](https://arxiv.org/abs/1805.12282):
  - Okay: 23%.
  - Misaligned: 41%.
  - Third language: 3%.
  - Both sides English: 10%.
  - Both sides German: 10%.
  - Untranslated: 4%.
  - Short segments: ≤2 tokens 1%, 3–5 tokens 5%.
  - Non-linguistic characters: 2%.
- Five synthetic noise types were added at 5, 10, 20, 50 and 100% of the clean corpus size. The effect on NMT was — [Khayrallah & Koehn 2018](https://arxiv.org/abs/1805.12282):
  - Misaligned sentences: up to −1.9 BLEU (SMT −0.6).
  - Misordered source words: −1.7 (SMT −0.3).
  - Wrong-language target: −2.2 (SMT −0.6).
  - Short segments, untranslated source, and wrong-language source: at most −0.7.
- UNTRANSLATED TARGET noise (target = copy of source) is catastrophic. At 5% of the data it drops NMT by −9.6 BLEU (27.2→17.6), and at 100% by −24.0 BLEU (to 3.2). SMT drops only 2.9 BLEU (24.0→21.1) — [Khayrallah & Koehn 2018](https://arxiv.org/abs/1805.12282)
- "With just 20% of the UNTRANSLATED TARGET SENTENCE noise, 60% of the NMT output sentences are identical to the source." SMT outputs 0–1 exact copies — [Khayrallah & Koehn 2018](https://arxiv.org/abs/1805.12282)

**Ott et al. 2018 (copy noise and beam search)**
- In WMT'14 En–De and En–Fr, 1.1–2.0% of training pairs are "copies", defined as source/target token overlap ≥50% — [Ott et al. 2018](https://arxiv.org/abs/1803.00047)
- Copies are over-represented in beam output on WMT'14 En–Fr, and more so as the beam grows: 2.6% (beam 1), 2.9% (5), 3.2% (10), 3.5% (20) — [Ott et al. 2018](https://arxiv.org/abs/1803.00047)
- Synthetic copy noise was added to clean news-commentary data — [Ott et al. 2018](https://arxiv.org/abs/1803.00047):
  - "Even just 1% of copy noise can lead to a drop of 3.3 BLEU for a beam of k = 20."
  - At 10% noise, "all but greedy search have their accuracy more than halved."
- MBR decoding "increases robustness against copy noise in the training data" relative to beam search — [Müller & Sennrich 2021](https://arxiv.org/abs/2105.08504)

**Junczys-Dowmunt 2018 (dual conditional cross-entropy)**
- Method — [Junczys-Dowmunt 2018](https://aclanthology.org/W18-6478/):
  - Two inverse translation models, A (x→y) and B (y→x), are trained on clean data, here 1M sampled WMT sentences.
  - Each model computes a length-normalized conditional cross-entropy.
  - Score = |H_A(y|x) − H_B(x|y)| + ½(H_A(y|x) + H_B(x|y)). This penalizes disagreement between the two directions and weights the penalty by the average.
  - adq = exp(−score), which lies in (0, 1].
- Language-ID pre-filter with Python `langid`: "a very harsh but also very effective filter that removes nearly 70% of the parallel sentence candidates" — [Junczys-Dowmunt 2018](https://aclanthology.org/W18-6478/)
- Ablations — [Junczys-Dowmunt 2018](https://aclanthology.org/W18-6478/):
  - Omitting the LangID filter gave "a system worse than randomly selected", because identical strings get selected as highly adequate.
  - Dropping the |difference| term cost about 1 BLEU.
  - Dropping the averaged cross-entropy weighting cost about 3 BLEU.
- A filtered-Paracrawl-only NMT (de-en·adq) beat the pure-WMT clean baseline. Adding a domain filter with cut-off 0.25 gave 36.0 / 31.0 BLEU on test16 / test17, versus 35.1 / 30.2 without it — [Junczys-Dowmunt 2018](https://aclanthology.org/W18-6478/)
- In the WMT18 shared task (48 submissions per subtask), this system ranked first overall and top in 3 of 4 subtasks. Scores: NMT 10M 28.62, NMT 100M 32.05, sum of all subtasks 111.63 vs 110.09 for the runner-up — [Junczys-Dowmunt 2018](https://aclanthology.org/W18-6478/)

**WMT shared-task findings**
- WMT18: "most participants used a system using three components: (1) pre-filtering rules, (2) scoring functions for sentence pairs, and (3) a classifier that learned weights for feature functions" — [Koehn et al. 2018 WMT18 filtering findings](https://aclanthology.org/W18-6453/)
- WMT18 pre-filtering rules — [Koehn et al. 2018](https://aclanthology.org/W18-6453/):
  - Names, numbers, emails and URLs mismatch between sides.
  - "Sentence pairs that are too similar, indicating simple copying instead of translating."
  - Language ID fails on either side.
- WMT18 scoring functions: LMs on clean data; LMs on the raw data as a contrast; neural translation models; bag-of-words lexical translation probabilities. Some participants trained classifiers on good pairs vs. synthetically scrambled pairs — [Koehn et al. 2018](https://aclanthology.org/W18-6453/)
- WMT19, low-resource Ne–En and Si–En, selecting 1M or 5M words from 50–60M noisy words — [Koehn et al. 2019 WMT19 findings](https://aclanthology.org/W19-5404/):
  - The best submission's central method was cross-lingual sentence embeddings trained on parallel data (LASER, Chaudhary et al. 2019), which was "their best feature", combined with dual cross-entropy, Zipporah and Bicleaner.
  - Another team (IITP) used LangID and length rules that "filter out more than 70% of the data".
  - Key features "are length ratio and using character set-based language identification".
- WMT20 (Ps–En, Km–En) added sentence alignment from document pairs. The findings restate that the WMT19 winner "also considered dual cross-entropy but found that matching multilingual sentence embeddings (Schwenk, 2018) gave better results" in low-resource conditions — [Koehn et al. 2020 WMT20 findings](https://aclanthology.org/2020.wmt-1.78/)

**Other filters**
- Zipporah: logistic regression on bag-of-words translation and LM features, trained against synthetic noise. "Achieves a 2.1 BLEU score improvement with using 1/5 of the data over using the entire corpus" — [Xu & Koehn 2017](https://aclanthology.org/D17-1319/)
- Bicleaner (Prompsit, WMT18) — [Sánchez-Cartagena et al. 2018](https://aclanthology.org/W18-6488/):
  - Hard rules first, for wrong language, encoding errors and "very different lengths".
  - Then a misalignment classifier, with a Poisson length-ratio probability among its features.
  - Hard rules + classifier gave "an important increase in BLEU" over random subsamples, after which NMT outperformed SMT.
- Teacher-based filtering: translate the training sources with a teacher ensemble, compute TER against the reference, and drop pairs with TER ≥ 0.8. This removed about 12% of data at similar or better quality. In the ensemble-teacher setup, the TER<0.8 subset gave +2 BLEU / −2.2 TER over the single baseline — [Freitag et al. 2017](https://arxiv.org/abs/1702.01802)

### Inferences
- **Target-side Latin letters (≈33% of rows) are partial copy noise.** This is the noise class the literature finds most harmful (1% → −3.3 BLEU at beam 20; 5% → −9.6 BLEU). It is also directly penalized by CER, because the output must be Arabic-only. Handle it first, with one of three options:
  - (a) drop rows whose target contains Latin;
  - (b) repair them, replacing the Latin spans in the target with teacher-model transliterations (see §3);
  - (c) keep them only in the "train-on-everything" stage and exclude them from the final clean fine-tuning stage.

  Masking the loss on Latin target tokens is a plausible alternative, but I found no paper testing it.
- **Arabic-script sources (≈17%) are source-side noise**, which the literature finds mild (≤ −0.7 BLEU for untranslated or wrong-language source). They are also a train/test mismatch, since the test is Latin-only. Low priority: strip or tag them, or exclude them from the final fine-tune set.
- **Rewritten/translated targets (≈24%) resemble "semantically non-equivalent" or misaligned pairs.** For a transliteration model they also teach translation behavior, which is closer to systematic label noise. The cheapest strong detectors are task-specific:
  - Line-count mismatch.
  - Char-length ratio (Arabic vs. Franco) outside a band estimated on known-clean rows.
  - Dual conditional cross-entropy, using a Franco→Arabic model and an Arabic→Franco model trained on a clean seed subset. Any model trained only on the provided data is allowed.
  - A simple rule-based romanization of the Arabic target, compared with the Franco source by character edit distance. This is a Zipporah/Bicleaner-style cheap adequacy feature.
- LASER/LaBSE-style embedding similarity won WMT19/20. Under the "no pretrained models" rule it is likely disallowed, and it is semantic rather than orthographic, so it would not distinguish translation from transliteration well. Dual cross-entropy or forced-decoding loss from in-house models is the better fit.
- Ott et al. show copy behavior grows with beam size. If some copy noise remains, check whether smaller beams or MBR lower CER on dev.

### Gaps
- I found no study that quantifies *partial* (token-level) copy noise, as opposed to whole-sentence copies. The magnitude for "some Latin words left in the target" is extrapolated.
- Herold et al. 2022 ("Detecting Various Types of Noise for NMT", Findings of ACL) compares filters per noise type, but the PDF could not be retrieved. Its numbers are not included.
- The WMT20 per-system scores and its winning method were not extracted.
- No filtering study evaluated with CER on transliteration was found.

---

## 2. Train on everything then fine-tune on clean data (curriculum / continued training) vs. training only on filtered data

### Takeaway
When background data is very noisy, fine-tuning a noisy-trained model on a small trusted set gives large gains: +2.4 to +7.5 BLEU in Wang et al. 2018. A gradual "noise-annealing" curriculum adds another +0.4 to +2.2 BLEU, and gradual fine-tuning beats static selection by up to +2.6 BLEU. When the data is already fairly clean, fine-tuning on trusted data gives no gain. Hard filtering is strictly necessary for catastrophic noise such as copies and wrong language. The best evidence supports filter catastrophic noise → train on the large remainder → anneal or fine-tune toward the cleanest test-like subset.

### Cited Findings
- Setup in Wang et al. 2018 — [Wang et al. 2018](https://arxiv.org/abs/1809.00068):
  - Noisy Paracrawl and cleaner WMT data.
  - Small trusted set of "several thousand sentence pairs or even less".
  - Noise level of a pair = log-prob difference between the noisy model and the model fine-tuned on trusted data.
  - Online selection keeps a shrinking top fraction of each batch by that score, so "the entire training thus becomes a continuous fine-tuning".
- "Just fine-tuning a noisy baseline on a small trusted dataset yields a big impact": P2 vs P1 = +2.4 BLEU (newstest2014), +3.0 (2015), +7.5 (patent) — [Wang et al. 2018](https://arxiv.org/abs/1809.00068)
- Online denoising curriculum on top of that (P3 vs P2) gave +1.2 / +1.9 / +2.2 BLEU. On the cleaner WMT data, fine-tuning on trusted data did not help (W1 vs W2), but the online curriculum still gave +0.7 / +0.6 / +0.4 — [Wang et al. 2018](https://arxiv.org/abs/1809.00068)
- Wang et al. note that because fine-tuning helped on Paracrawl but not WMT, the gain "is less likely a domain adaptation effect" and is a denoising effect — [Wang et al. 2018](https://arxiv.org/abs/1809.00068)
- Dynamic data selection with "gradual fine-tuning" (shrinking the selected subset across epochs toward the most relevant data) — [van der Wees et al. 2017](https://aclanthology.org/D17-1147/):
  - Gains of up to +2.6 BLEU over static data selection and +3.1 BLEU over a general baseline.
  - "Approximates in-domain fine-tuning in ∼20% of the training time".
  - Static Moore-Lewis selection gains "are substantially lower for NMT" than for PBMT.
- Filtered-only training can beat clean-only: an NMT trained only on dual-cross-entropy-filtered Paracrawl beat the pure-WMT baseline — [Junczys-Dowmunt 2018](https://aclanthology.org/W18-6478/)
- Filtering to 1/5 of the data beat using all of it by +2.1 BLEU — [Xu & Koehn 2017](https://aclanthology.org/D17-1319/)
- Alternative to dropping data: label the quality instead of filtering it — [Ramnath et al. 2021 (HintedBT)](https://arxiv.org/abs/2109.04443):
  - Back-translated pairs are binned by quality score, using LaBSE cosine similarity.
  - A bin tag is prepended to the source; "We don't filter out low quality data but instead show that these hints enable the model to learn effectively from noisy data."
  - Equal-volume binning is preferred over equal-width binning, because equal-width "can cause severely size-unbalanced bins".
- Tagging synthetic data with a single token matches or beats noised back-translation (En–Ro, En–De) — [Caswell et al. 2019](https://arxiv.org/abs/1906.06442)

### Inferences
- Recommended schedule for this dataset:
  1. Remove or repair catastrophic noise (Latin-in-target copies).
  2. Train on everything else, including rewritten/MSA rows, optionally with a quality tag such as `<clean>`, `<rewritten>`, `<latin_tgt>`, `<arabic_src>`, then decode with `<clean>`.
  3. Fine-tune (or gradually anneal) on the strict test-like subset: Latin-only source, Arabic-only target, equal line counts, and a high dual-CE / romanization-similarity score.
- Tagging (HintedBT / TaggedBT style) is attractive here because the noise classes are detectable by deterministic rules, and the tag is free at inference.
- Wang et al. show that fine-tuning helps most when the background data is very noisy. With about 24–33% noisy rows, this dataset is in the "very noisy" regime, so a clean fine-tune stage is likely to matter.

### Gaps
- No head-to-head result was found, on a transliteration task, comparing train-all + clean fine-tune with train-on-filtered-only.
- No guidance was found on the optimal size of the clean fine-tuning set beyond "several thousand pairs or even less" (Wang et al.).

---

## 3. Sequence-level knowledge distillation and self-training to clean targets (ensemble → single model)

### Takeaway
Sequence-level KD (training a student on teacher beam outputs) reliably helps, even for a same-size student. Distilling a 6-model ensemble into one model gave +1.4 to +2 BLEU. Scoring the teacher output against the reference and dropping high-TER pairs is an effective noise filter. KD appears to work by reducing output "modes" and by acting as augmentation/regularization. Self-training helps mainly when noise (dropout, input perturbation) is applied.

### Cited Findings
- Sequence-level KD (Seq-KD) on WMT'14 En→De — [Kim & Rush 2016](https://arxiv.org/abs/1606.07947):
  - Student 2×500: greedy 14.7 → 18.9 (+4.2), beam-5 17.6 → 19.0 (+1.4).
  - Best combination (Seq-KD + Seq-Inter): beam 19.3 (+1.7), versus the 4×1000 teacher at 19.5.
- Seq-Inter (fine-tuning on the teacher beam candidate closest to the reference) improves even the teacher itself: 17.7 → 19.6 greedy, 19.5 → 19.8 beam — [Kim & Rush 2016](https://arxiv.org/abs/1606.07947)
- Thai→En (small data): 2×100 student, beam 12.7 → 14.4 with all three KD types — [Kim & Rush 2016](https://arxiv.org/abs/1606.07947)
- Seq-KD students have much higher perplexity on the reference but put far more mass on their own beam output (p(t=ŷ) 0.9% → 16.9%). KD "seem[s] to eliminate the need for beam search" — [Kim & Rush 2016](https://arxiv.org/abs/1606.07947)
- Ensemble → single model, De–En, 4M pairs, 6-model ensemble teacher — [Freitag et al. 2017](https://arxiv.org/abs/1702.01802):
  - Forward translation only: +1.4 BLEU / −1.9 TER over the single model.
  - Adding the original references as well: a further +0.3 BLEU.
  - Keeping only pairs with TER < 0.8 against the reference: +2 BLEU / −2.2 TER.
  - An oracle-BLEU teacher (best candidate by sentence BLEU vs. the reference) was slightly worse than the ensemble teacher: +1.1 alone, +1.5 combined with the originals.
- The KD-as-simplification hypothesis was found "unlikely": training on the concatenation of original and KD data generalizes as well as KD alone. KD is better seen as augmentation/regularization, giving +0.7 to 1.2 BLEU on TED, and dropout can become unnecessary — [Gordon & Duh 2019](https://arxiv.org/abs/1912.03334)
- KD "can reduce the complexity of data sets and help NAT to model the variations in the output data". The best distilled-data complexity correlates with student capacity — [Zhou et al. 2020](https://arxiv.org/abs/1911.02727)
- Self-training on WMT100K — [He et al. 2020](https://arxiv.org/abs/1909.13788):
  - Pseudo-training on its own predictions, then fine-tuning on real data, "outperform[s] the initial baseline by 3 BLEU points" after 3 iterations.
  - Dropout during pseudo-training is "crucial" and "responsible for most of the gains".
  - Adding input noise ("noisy self-training") helps further.

### Inferences
- **Target repair:** decode all training sources with the ensemble, then compute CER between the teacher output and the reference. Possible actions:
  - (a) Freitag-style: drop pairs whose CER is above a threshold. These are likely rewritten/translated targets or targets with untransliterated Latin.
  - (b) Replace those targets with the teacher output, i.e. Seq-KD restricted to noisy rows.
  - (c) Train on original + distilled targets concatenated (Gordon & Duh).

  For the Latin-in-target rows, a teacher trained or fine-tuned on Arabic-only targets will transliterate the English words, so its output is the desired label.
- **Distillation risk:** a CER-ranked competition scores against the original annotators' spelling conventions. Pure Seq-KD pushes the student toward the teacher's majority convention. This is probably good, since it removes inconsistent variants, but references with minority spellings will still be scored as-is. Interpolated or concatenated data (Seq-Inter, or original + KD) hedges this risk.
- Because the 24% of rewritten rows are probably also present in the hidden test, a distilled student cannot "learn" to rewrite. That CER floor is irreducible either way.

### Gaps
- No paper was found that tests Seq-KD specifically as a *label-noise* remedy on a transliteration task with CER.
- Freitag's TER<0.8 threshold is from MT. The CER threshold for this task needs tuning on dev.

---

## 4. Data augmentation for transliteration/Arabizi without external data

### Takeaway
Arabizi spelling variation is extreme: one Arabic word appears with 24 different Arabizi spellings in the BOLT/ARZ corpus. Cheap normalization (lowercasing, collapsing elongations) is standard and effective. Synthetic character noise (60% clean, 10% each of deletion, insertion, substitution and swap) makes models robust to typos without hurting clean input. Variant-dictionary augmentation gave only a marginal CER gain over normalization in the closest comparable task (romanized Nepali → Devanagari). Back-transliteration (target → source) is the standard way to create new pairs; tag the synthetic sources.

### Cited Findings
**Arabizi-specific**
- Shazal et al. 2020, Egyptian Arabizi → CODA Arabic — [Shazal et al. 2020](https://aclanthology.org/2020.wanlp-1.15/):
  - The Arabic word "Hbyby" (my beloved) pairs with 24 Arabizi spellings, e.g. habibii, hbebe, habibi, 7abiby, 7abibi.
  - The Arabizi word "arfo" maps to 3 different Arabic words.
  - Preprocessing: global lowercasing and "repetition elision to two characters" (Habiiiiiibiiiiii → habiibii).
  - English words are mapped to a placeholder (#) and copied back in post-processing. Word merges and splits are marked with [+] / [−] tokens.
  - Best character-level seq2seq: 80.6% word accuracy, 58.7 BLEU on a blind test, +9.9 and +15.9 points absolute over a baseline.
  - The corpus has over 287K manually validated Egyptian Arabizi words.
- FST character mapping + morphological filtering + 5-gram LM — [Al-Badrashiny et al. 2014](https://aclanthology.org/W14-1604/):
  - 69.4% accuracy on blind test vs. 63.1% for the previous approach.
  - Dev: 77.5%, or 79.1% with normalization.
- Arabizi detection 98.5% accuracy; conversion via transliteration mining + LM 88.7% accuracy, with "roughly a third of errors being spelling and morphological variants" — [Darwish 2013](https://arxiv.org/abs/1306.6755)
- A rule set mapping Algerian Arabizi → Arabic generates candidates, which are then ranked; precision 75.11% — [Guellil et al. 2018](https://arxiv.org/abs/1808.03437)
- The BOLT Arabizi corpus guidelines document informal features: "repeated letters for emphasis", typos, and nonstandard abbreviations — [Bies et al. 2014](https://aclanthology.org/W14-3612/)

**Noise injection**
- A "balanced diet" of synthetic character noise — [Karpukhin et al. 2019](https://arxiv.org/abs/1902.01509):
  - Per token: 60% clean, 10% each of deletion, insertion, substitution and swap. Applied dynamically per epoch; single-character tokens are not noised.
  - "Substantially" improves robustness to natural Wikipedia-edit typos, "with minimal impact" on clean text.
  - Deletions are most useful, then insertions.
  - It did *not* improve on social-media MTNT data.
- Synthetic and natural noise both break character-based NMT. Training on noise gives robustness mainly to the noise types seen in training — [Belinkov & Bisk 2018](https://arxiv.org/abs/1711.02173)

**Variant dictionary and hallucination**
- LipiMix (code-mixed romanized Nepali → Devanagari; the closest analogue found) — [Sapkota et al. 2026, LipiMix](https://arxiv.org/abs/2611.41692):
  - A Phonetic Variant Dictionary maps 92,762 variants to 15,651 canonical forms and expands 19.5k training pairs to 85,870.
  - The best model, ByT5 Augmented with rule-based + PVD normalization, reached CER 5.96% / WER 21.85%.
  - ByT5 trained on original data, with the same normalization, reached CER 6.03% / WER 23.23%, so the augmentation gain is about 0.07 CER points.
  - Normalization mattered more: ByT5-Original went from 8.64% CER raw to 6.03% normalized.
- Data hallucination for character-level morphology — [Anastasopoulos & Neubig 2019](https://arxiv.org/abs/1908.05838):
  - Align source and target. In aligned "stem" regions of at least 3 identical characters, randomly substitute the inner characters with alphabet characters.
  - 10,000 hallucinated examples per language. Part of a package that beat the SOTA by 15 points macro-accuracy (not an isolated ablation).

**Back-translation / back-transliteration**
- Back-translation sampling or noised-beam outputs beat beam BT "in all but resource poor settings" — [Edunov et al. 2018](https://arxiv.org/abs/1808.09381)
- Tagging BT sources with one token matches or beats noising — [Caswell et al. 2019](https://arxiv.org/abs/1906.06442)
- HintedBT for cross-script MT — [Ramnath et al. 2021](https://arxiv.org/abs/2109.04443):
  - Quality-bin tags on BT data.
  - Decoder-side "Translit" tags indicating whether a pair needs translation only or translation + transliteration.
  - Both improve Hi/Gu/Ta→En.

### Inferences
- **Normalize first** (lowercasing; collapsing runs of 3+ identical characters to 2, as Shazal did; unifying digit-letters and common variants). LipiMix suggests normalization yields more CER gain than variant augmentation. Apply the same normalization to train and test sources.
- **Back-transliteration from in-dataset Arabic:**
  1. Train an Arabic→Franco model on clean pairs.
  2. Sample (not beam, per Edunov) several Franco variants per clean Arabic target, to cover the 24-spelling ambiguity.
  3. Add them with a `<bt>` tag (Caswell).

  This uses only provided data, so it should be allowed.
- **Salvaging the ≈24% rewritten/MSA rows:** their Arabic side is real Arabic text even though the Franco side doesn't match it. Discard the original Franco, back-transliterate the Arabic target, and add the result as a tagged synthetic pair. This turns noise into clean (if MSA-flavored) pairs. This is my inference; it is untested.
- **Rule-based Franco synthesis:** a hand-written Arabic-letter → Franco-options table, e.g. ح→{7,h}, ع→{3,a,''}, ق→{2,q,k,'}, خ→{5,kh,7'}. Sampling from it is a cheap, controllable variant of back-transliteration, comparable to Guellil's rule candidates and Badrashiny's FST.
- **Source noise injection** (Karpukhin recipe, a 60/40 clean/noise split) adds robustness to typos. The Karpukhin MTNT null result is a warning that social-media variation is not just random typos, so do not expect large gains.
- **English words:** the target must be Arabic-only. Arabic-script renderings of English words in the clean subset are the only in-data supervision for this. Up-weighting rows with English words in the source and correctly Arabized targets is a targeted augmentation idea; I found no paper on it.

### Gaps
- I found no published Arabizi→Arabic study that reports an ablation of synthetic Franco generation (rule-based or back-transliteration) with CER or accuracy deltas.
- No quantitative result was found for elongation-noise or casing-noise augmentation specifically. Only the normalization practice is documented.
- LipiMix's augmented-vs-original comparison is for one language with a pretrained ByT5, which this competition disallows. Transfer to a from-scratch model is uncertain.

---

## 5. Aligning/segmenting multi-line rows into line pairs; detecting misaligned pairs

### Takeaway
Classical sentence alignment uses dynamic programming over length (Gale & Church 1993), lexical cues (Moore 2002, Hunalign), or embeddings (Vecalign, linear-time, +1.6–1.7 BLEU over Hunalign pipelines). DP with 1–1, 1–2, 2–1 and skip moves handles merges and splits. Misalignment is the most common noise in crawled data (41%), but it is far less harmful than copy noise (≤ −1.9 BLEU).

### Cited Findings
- Vecalign is linear in time and space and needs only bilingual sentence embeddings. It beats the previous SOTA by 5 F1 on De–Fr and improves downstream MT by 1.7 (Si→En) and 1.6 (Ne→En) BLEU over the Hunalign-based Paracrawl pipeline — [Thompson & Koehn 2019](https://aclanthology.org/D19-1136/)
- Vecalign models insertions and deletions in its DP using a skip cost, and refines a coarse alignment path recursively — [Thompson & Koehn 2019](https://aclanthology.org/D19-1136/)
- WMT20 recalls the lineage: length-based alignment (Gale & Church 1993), lexical information (Chen 1993; Moore 2002), dictionaries (Hunalign), and sentence embeddings (Vecalign). Its shared task included extracting sentence pairs from document pairs — [Koehn et al. 2020](https://aclanthology.org/2020.wmt-1.78/)
- Misaligned pairs are 41% of raw Paracrawl. Shuffled-alignment noise costs NMT at most −1.9 BLEU at 100% noise — [Khayrallah & Koehn 2018](https://arxiv.org/abs/1805.12282)
- Arabizi↔CODA does not align word-to-word, because of splits (ageblk → Ajyb lk) and merges (el swr → AlSwr). These are handled with explicit [+] / [−] tokens — [Shazal et al. 2020](https://aclanthology.org/2020.wanlp-1.15/)

### Inferences
- **Equal line counts:** split into line pairs and check each line with the same filters as §1 (length ratio, romanization-edit-similarity, dual-CE).
  - If one or a few lines fail, drop only those lines rather than the whole row.
  - Line-level training also shortens sequences, which reduces attention errors on long paragraphs.
  - Keep some full multi-line rows so the model learns to preserve newlines, since the test rows are multi-line.
- **Unequal line counts:** run a Gale-Church-style DP with 1–1, 1–2, 2–1 and 1–0 moves. The cost should be a transliteration-specific similarity rather than embeddings: character-length ratio plus the edit distance between a rule-romanized Arabic line and the Franco line. A cheap in-house Arabic→Franco model's forced-decoding score is an alternative. Rows that align poorly overall are the "rewritten/translated" class.
- Line-count mismatch alone is a high-precision flag for rewritten targets, but not a complete one. Rewritten rows with equal line counts still need the similarity filter.

### Gaps
- No published work was found on line alignment for Arabizi↔Arabic paragraphs specifically.
- Gale & Church's original parameters were not extracted from the primary source. They are cited here via WMT20.

---

## 6. Designing a dev split that mirrors an unknown hidden test; leakage via near-duplicates; deduplication (MinHash etc.)

### Takeaway
Random splits overestimate performance, and near-duplicates leak across splits: more than 4% of validation sets in standard LM datasets overlapped with training data. Deduplicate with MinHash over n-grams plus an edit-similarity check, split by duplicate cluster, and evaluate on several dev sets (multiple biased or independent splits) rather than one random split.

### Cited Findings
- All four NLP datasets studied contained duplicates, and all four validation sets contained text duplicated in training. Train-test overlap "affects over 4% of the validation set of standard datasets". Models trained on undeduplicated data emit verbatim training text in more than 1% of unprompted output — [Lee et al. 2022](https://arxiv.org/abs/2107.06499)
- NearDup recipe — [Lee et al. 2022](https://arxiv.org/abs/2107.06499):
  - MinHash (Broder 1997) over 5-grams, signature size 9,000.
  - Banding with b = 20, r = 450, so P(match) = 1 − (1 − s^b)^r.
  - Candidate pairs are confirmed as duplicates if edit similarity > 0.8.
  - ExactSubstr (suffix array) uses a 50-token minimum repeated span.
  - Dedup gives 10× less memorized output and the same or better accuracy with fewer steps.
- Rankings of 9 POS taggers on a "standard split" could not be reliably reproduced with random splits. Gorman & Bedrick advocate multiple random splits plus significance testing (e.g. McNemar) — [Gorman & Bedrick 2019](https://aclanthology.org/P19-1267/)
- Random splits, like standard splits, "lead to overly optimistic performance estimates". Even worst-case (adversarial) splits often under-estimate the error on new in-domain samples. Søgaard et al. recommend multiple independent test sets or, failing that, "multiple biased splits" — [Søgaard et al. 2021](https://arxiv.org/abs/2005.00636)
- Large-beam and copy effects are data-dependent (Ott et al.). This argues for measuring on test-like dev slices rather than whole-corpus averages — [Ott et al. 2018](https://arxiv.org/abs/1803.00047)

### Inferences
- **Dedup and leakage:** normalize the Franco source (lowercase, collapse elongation, strip punctuation and whitespace). Then cluster near-duplicates with MinHash over character 5-grams, using Jaccard ≥ 0.8 plus edit similarity ≥ 0.8. Assign whole clusters to train or dev, i.e. a group split. Also check line-level overlap, since paragraphs may share lines.
- **Multiple dev sets** (Søgaard), since the hidden test construction is unknown:
  - (A) Strict test-like: Latin-only source, Arabic-only target, equal line counts, high similarity score.
  - (B) Natural test-like distribution: Latin-only source, *including* rewritten/MSA targets at their natural ≈24% rate.
  - (C) Optionally a length-stratified or long-paragraph slice.

  Pick models and checkpoints that are good on both A and B. Report the CER decomposition, i.e. how much of B's CER comes from rewritten rows, to estimate the irreducible floor.
- Use the TA's stated test properties as hard filters on all dev sets: Latin-only input, and Arabic-only output, with English words Arabized. Treat targets containing Latin in dev as noisy references. Either exclude them, or score them both ways to see sensitivity.
- Use paired bootstrap or McNemar-style tests on dev differences (Gorman & Bedrick), because small CER differences between pipeline variants may not be significant.

### Gaps
- No paper was found on dev-set design specifically for unknown-construction hidden test sets in shared tasks, beyond the general Søgaard / Gorman arguments.
- Lee et al.'s thresholds were tuned for English web text at the token level. Character-level thresholds for short Franco paragraphs need empirical tuning.
