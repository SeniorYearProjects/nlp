# Prior Work on Arabizi (Franco-Arabic) → Arabic-Script Transliteration, with Emphasis on Egyptian

Research method note: web search was unavailable, so sources were found via the arXiv API, OpenAlex, HuggingFace/GitHub APIs, and full-text PDFs downloaded from the ACL Anthology / arXiv. Every number below was read from the primary paper text unless marked "(abstract only)". Results across papers are **not directly comparable**: datasets, dialects, word-vs-sentence granularity and metrics all differ.

---

## Q1. Egyptian Arabizi → Arabic script: which systems exist, what methods, what numbers?

### Takeaway
Egyptian work runs from 2014 pipelines that generate candidates and pick one with a language model (word accuracy of 69–89% on small, non-comparable test sets) to the 2020 CAMeL Lab character-level GRU seq2seq on the LDC BOLT corpus. That seq2seq model, which works word by word with ±1 word of context, reached **80.6% word accuracy and 58.7 BLEU** on a blind test set, +9.9 points over a strong most-frequent-mapping (MLE) dictionary baseline. The main lesson: dictionary lookup is nearly as good as the neural model on words seen in training, and the neural model wins on unseen words.

### Cited Findings

**Darwish 2014, "Arabizi Detection and Conversion to Arabic" (WANLP @ EMNLP 2014; arXiv 2013)**
- Two steps. First, a CRF (CRF++) does word-level language ID (Arabizi / English / other) using word-level and sequence-level features, including word and character n-gram language-model probabilities. Second, conversion. Identification accuracy was **98.5%** — [ACL W14-3629](https://aclanthology.org/W14-3629.pdf)
- Conversion: word pairs were aligned at the character level with GIZA++ and the Moses phrase extractor. This yields Latin-sequence → Arabic-sequence mappings with probabilities (e.g., "2r → ق, p=0.459"). The top 10 candidates per word are generated and **restricted to words that exist in a 5.1M-type word list mined from 112M Arabic tweets**, which treats the task as candidate mining rather than free generation. A trigram word LM (IRSTLM) picks the best candidate in context — [ACL W14-3629](https://aclanthology.org/W14-3629.pdf)
- Training data was tiny: **3,452 training pairs**. Test: 127 tweets, 1,385 words — [ACL W14-3629](https://aclanthology.org/W14-3629.pdf)
- Results:
  - Out of context, MRR was **0.84**. The correct candidate was ranked 1st **77.1%** of the time and absent from the list 4.9% of the time, giving an oracle ceiling of 95.1%.
  - In context, accuracy went from **77.1% (top-1 baseline) to 88.7% with the trigram LM** (157 wrong out of 1,385). Of those errors, 91 were unrelated words and 46 were spelling or morphological variants.
  - [ACL W14-3629](https://aclanthology.org/W14-3629.pdf)
- Words with no correct candidate (68) broke down as: 23 no correct candidate, 17 spelling variants (e.g., ط vs ت in "betshoot"), 17 morphological variants (wrong affix), 4 English words (cute, TV…), 4 no candidate generated, and 3 mixed Arabic+English (e.g., "ellive" → ال+live) — [ACL W14-3629](https://aclanthology.org/W14-3629.pdf)
- Preprocessing: letter repetitions longer than 2 were collapsed to 2 ("salaaaam" → "salaam"). Arabic-side letter normalization included ى → ي. Fixed expressions were mapped directly ("isA" → إن شاء الله, "jAk" → جزاك الله) — [ACL W14-3629](https://aclanthology.org/W14-3629.pdf)

**Al-Badrashiny, Eskander, Habash & Rambow 2014, "Automatic Transliteration of Romanized Dialectal Arabic" (CoNLL 2014; the system is called 3ARRIB)**
- Pipeline:
  1. Preprocessing: split off emoticons and punctuation, keep apostrophes, lowercase, collapse runs of more than 2 identical letters to exactly 2.
  2. A character FST built from a Moses character phrase table (GIZA++). Its Arabizi letters are tagged with word position (begin/middle/end), because e.g. "o" maps to أ only word-initially.
  3. A 32-entry lookup table for fixed expressions.
  4. The CALIMA Egyptian morphological analyzer filters candidates.
  5. A 5-gram Kneser-Ney LM (SRILM) on 392M Egyptian words, made CODA-compliant with CODAFY/MADAMIRA, with clitic-tokenized ("D3") and untokenized variants.
  6. A* search over the candidate lattice.
  - [ACL W14-1604](https://aclanthology.org/W14-1604.pdf)
- Training: 2,200 Arabizi–Arabic pairs from Darwish, revised to CODA, plus ~6,300 Arabic–English proper-name pairs. Dev set 502 words, blind test 1,004 words of Egyptian SMS — [ACL W14-1604](https://aclanthology.org/W14-1604.pdf)
- Dev accuracy, exact / with Alif-Ya normalization:

  | Setup | Exact | A/Y-normalized |
  |---|---|---|
  | Lookup of words seen in training | 37.1 | 40.6 |
  | FST top-1 | 63.1 | 65.1 |
  | FST + CALIMA | 66.1 | 68.9 |
  | **FST + CALIMA + tokenized 5-gram LM** | **77.5** | **79.1** |
  | FST + LM, no CALIMA (≈ Darwish baseline) | 74.1 | 74.9 |
  | Forcing the most frequent training mapping for seen words (MLE) | 68.7 | 73.5 |

  The 3-gram and 5-gram LMs performed the same; the 7-gram was worst — [ACL W14-1604](https://aclanthology.org/W14-1604.pdf)
- **Blind test: 69.4% (73.9% normalized) vs 63.1% (65.4%) for the Darwish-style baseline**, a 17% error reduction — [ACL W14-1604](https://aclanthology.org/W14-1604.pdf)
- Error analysis:
  - By component: 29% of errors were the FST not generating the right answer, 15% CALIMA not covering it, 8% the LM not containing it, and 48% the right answer was available but not selected.
  - On Egyptian-only words (accuracy 84.6%, vs **46.2% on English words, names, laughs and other EN-SET tokens**): ~25% were plausible but non-CODA spellings, 27% genuine ambiguity (e.g., "matar" → مطار airport vs مطر rain), 2% input typos, ~46% outright wrong.
  - [ACL W14-1604](https://aclanthology.org/W14-1604.pdf)

**Eskander, Al-Badrashiny, Habash & Rambow 2014, "Foreign Words and the Automatic Processing of Arabic Social Media Text Written in Roman Script" (CodeSwitch workshop @ EMNLP 2014)**
- Adds token-type taggers in front of 3ARRIB: Arabic, Foreign, Name, Sound, Punct, plus emoticon detection. These use regexes plus SVM and decision-tree classifiers, with features that include English LM scores. Only Arabic words and names get transliterated — [ACL W14-3901](https://aclanthology.org/W14-3901.pdf)
- Data from the LDC BOLT corpus. Train-L is 113,490 words (82.3% Arabic, 9.8% Foreign, 2.4% Name, 1.8% Sound, 1.1% Punct, 2.6% Emoticon). Test is 31,717 words — [ACL W14-3901](https://aclanthology.org/W14-3901.pdf)
- Transliteration accuracy of Arabic words and names on Dev was 68.6% for the original 3ARRIB, 76.9% after retraining on Train-S (21,950 words) and 79.5% on Train-L. **On Test with Train-L it was 83.6%** — [ACL W14-3901](https://aclanthology.org/W14-3901.pdf)
- Test tagging F-scores: Arabic 97.4, Foreign 75.8, Name 67.3 (the hardest), Sound 80.3, Punct 88.3 — [ACL W14-3901](https://aclanthology.org/W14-3901.pdf)
- **Overall system accuracy (correct tag, plus correct transliteration for Arabic and names): 83.8% on Test**, vs a 76.8% baseline that tags everything Arabic and transliterates it (Dev: 82.5% vs 65.7%) — [ACL W14-3901](https://aclanthology.org/W14-3901.pdf)

**Bies et al. 2014, "Transliteration of Arabizi into Arabic Orthography: Developing a Parallel Annotated Arabizi-Arabic Script SMS/Chat Corpus" (WANLP 2014). This is the LDC BOLT Egyptian corpus, released as LDC2017T07.**
- In the collection, 66% of conversations are fully Arabizi, 15% fully Arabic script and 19% mixed. Annotators reviewed 1,270 conversations; more than 42.6K sentence units (300K+ words) contained Arabizi and were transliterated. About **23K tokens were flagged Foreign** and 6,610 Sound — [ACL W14-3612](https://aclanthology.org/W14-3612.pdf)
- Workflow: 3ARRIB pre-transliterated everything (69.4% accuracy, which cut typing time by about two-thirds), then annotators corrected the output to **CODA** spelling and fixed tokenization. Sound and Foreign tokens were auto-transliterated but **not corrected**. Emoticons and emoji were replaced by "#" — [ACL W14-3612](https://aclanthology.org/W14-3612.pdf)
- CODA rules relevant to the target side:
  - Use the MSA spelling for MSA cognates despite Egyptian sound changes: مقفول not مأفول for "ma2fool"; ضابط not ظابط.
  - Restore long vowels that Arabizi writes as short (ساعة not سعة).
  - Disambiguate س/ص, ض/ظ and ي/ى.
  - Use ة for nominal -a.
  - Always attach the conjunction و and proclitics (وكان not و كان; فالبيت).
  - Split particles such as يا عمري and لا تروح.
  - Expand only the abbreviations msa, isa and 7ma; write OK as اوكيه.
  - [ACL W14-3612](https://aclanthology.org/W14-3612.pdf)
- **Inter-annotator agreement on transliteration was only 86.4%** (26 conversations, ~3,400 words). Of the disagreements, 60% were CODA decisions (two-fifths of those were Alif/Ya and hamza), 23% task-guideline issues (punctuation, foreign words), **12% genuine ambiguity (different lemma or inflection)** and under 5% typos. Agreement on flags was above 98% — [ACL W14-3612](https://aclanthology.org/W14-3612.pdf)

**Shazal, Usman & Habash 2020, "A Unified Model for Arabizi Detection and Transliteration using Sequence-to-Sequence Models" (WANLP 2020). This is the strongest published Egyptian result.**
- Task: one model handles both detection and transliteration. Foreign words are **copied through**: on the output side they are trained as a "#" symbol and reinserted from the source in postprocessing. Emoji and punctuation are handled the same way. Word **splits and merges are modeled with explicit [-] and [+] tokens**, e.g., "ageblk" → اجيب[-]لك and "el swr" → ال[+]صور — [ACL 2020.wanlp-1.15](https://aclanthology.org/2020.wanlp-1.15.pdf)
- Data: LDC2017T07, with a file-level split of 54,859 lines / 230,354 words for train, 5,408 lines / 28,861 words for dev, and 6,653 lines / 27,800 words for test (chat plus SMS) — [ACL 2020.wanlp-1.15](https://aclanthology.org/2020.wanlp-1.15.pdf)
- Architecture: character-level seq2seq following Watson et al. 2018.
  - Encoder: 2 GRU layers, the first bidirectional. Decoder: 2 GRU layers with Luong attention.
  - Every character embedding is concatenated with a **FastText embedding of the word it belongs to** (300-dim, trained on ~1M words of the corpus's own unannotated Arabizi, window and min n-gram size both 2).
  - Training: scheduled sampling p=0.35, dropout 0.1, hidden/embedding size 256, Adam, 40 epochs, beam 5.
  - A post-decode filter cuts any sequence repeated 6 or more times down to 5, to stop runaway decoding.
  - ~80 hyperparameter runs were used to tune.
  - [ACL 2020.wanlp-1.15](https://aclanthology.org/2020.wanlp-1.15.pdf)
- Preprocessing: lowercase, collapse runs of more than 2 repeated characters to 2 (Habiiiiiibiiiiii → habiibii), strip accents to ASCII, and map emoji/emoticons/punctuation to #. **They did not apply Alif/Ya normalization because it lowered normalized accuracy by 0.1%** — [ACL 2020.wanlp-1.15](https://aclanthology.org/2020.wanlp-1.15.pdf)
- Dev results (word accuracy exact/normalized; BLEU exact/normalized):

  | System | Word acc. exact / norm | BLEU exact / norm |
  |---|---|---|
  | MLE dictionary, no preprocessing | 74.7 / 76.4 | 46.5 / 49.6 |
  | MLE dictionary + preprocessing | 76.7 / 78.5 | 50.0 / 53.0 |
  | Line2Line seq2seq | 70.5 / 72.4 | 47.0 / 50.8 |
  | Line2Line seq2seq + preprocessing | 74.8 / 76.9 | 55.4 / 59.5 |
  | Word2Word seq2seq ±1 context | 83.5 / 85.8 | 63.5 / 68.0 |
  | **Word2Word seq2seq ±1 context + preprocessing** | **84.2 / 86.5** | **64.5 / 69.3** |

  [ACL 2020.wanlp-1.15](https://aclanthology.org/2020.wanlp-1.15.pdf)
- **Blind test: 80.6% word accuracy (82.5% normalized), 58.7 BLEU (62.6), vs MLE 70.7% / 42.8 BLEU** — [ACL 2020.wanlp-1.15](https://aclanthology.org/2020.wanlp-1.15.pdf)
- Context window: in Word2Word, each word is decoded separately with tags `<bos> prev <bow> WORD <eow> next <eos>`. ±1 word of context beat ±2 and ±3. Full-utterance decoding (Line2Line) was "forgetful". Chunking into N-word pieces was best at N=1 — [ACL 2020.wanlp-1.15](https://aclanthology.org/2020.wanlp-1.15.pdf)
- Hybrid: using MLE for the 85% of words seen in training and seq2seq for the 15% unseen scored 82.9% on dev. That is below seq2seq alone (84.2%) but 7× faster at prediction (270 s vs 1,884 s). MLE did "almost as well on words seen in training" — [ACL 2020.wanlp-1.15](https://aclanthology.org/2020.wanlp-1.15.pdf)
- Manual error analysis (205 words): seq2seq output was acceptable for 95% of words (85% correct, 5% CODA errors, 4% valid variants) vs 81% for MLE. MLE's main error was **passing Arabizi through untouched** (18%) — [ACL 2020.wanlp-1.15](https://aclanthology.org/2020.wanlp-1.15.pdf)
- Spelling variability example: حبيبي appears with **24 different Arabizi spellings** in the corpus (habibii, hbebe, 7abiby, 7biby, 3abibi…). The Arabizi word "arfo" maps to 3 different Arabic words — [ACL 2020.wanlp-1.15](https://aclanthology.org/2020.wanlp-1.15.pdf)
- Negative results:
  1. Self-training on ~242K unannotated Arabizi utterances (~1M words) transliterated by their own model **hurt** all metrics.
  2. English FastText embeddings gave no gain.
  3. Inserting 21K random English words labeled # caused a slight drop.
  - [ACL 2020.wanlp-1.15](https://aclanthology.org/2020.wanlp-1.15.pdf)
- Code: [CAMeL-Lab/seq2seq-transliteration-tool](https://github.com/CAMeL-Lab/seq2seq-transliteration-tool) (TF 1.4; the data must be obtained from the LDC) — [GitHub](https://github.com/CAMeL-Lab/seq2seq-transliteration-tool)

**Other Egyptian items**
- Chalabi & Gerges 2012 ("Romanized Arabic Transliteration", COLING workshop on text input methods): manual plus learned character mapping rules, with an LM to rank hypotheses. It does not handle English, emoticons and similar tokens — described in [Shazal et al. 2020](https://aclanthology.org/2020.wanlp-1.15.pdf). Primary not fetched.
- Darwish 2014 notes that commercial input methods (Yamli, Microsoft Maren, Google t3reeb) "seem to only use unigram language modeling" — [ACL W14-3629](https://aclanthology.org/W14-3629.pdf)
- Nile-Chat (ArabicNLP 2025) is an Egyptian LLM family trained on both Arabic and Latin scripts. On its Arabic-script benchmark table, the **Transliteration** task scores 51.5–57.8 BLEU / 80.4–84.0 chrF for Nile-Chat-4B through 3x4B-A6B, vs ≤4.8 BLEU / ≤26.2 chrF for general LLMs (Qwen2.5-14B: 4.07 BLEU / 25.83 chrF). Its transliteration training data was made by converting Egyptian Forums Corpus sentences (50–70 words) from Arabic to Latin script, partly with Claude — [ACL 2025.arabicnlp-main.25](https://aclanthology.org/2025.arabicnlp-main.25.pdf)
- Ahmed et al. 2023 ("From Latin to Arabic…", IJCSE) retrieves Arabic from Egyptian Franco-Arabic using pretrained transformers (abstract only; no numbers in the abstract) — [IJCSE 2023](https://doi.org/10.21817/indjcse/2023/v14i2/231402091)

### Inferences
- The trend in Egyptian results is that **a character-level neural model with a little word context beats an FST + morphological analyzer + n-gram LM pipeline, which beats a pure lookup dictionary**. Even so, a dictionary of seen words is a strong baseline: 76.7% word accuracy on BOLT dev vs 84.2% for seq2seq.
- The 2020 model trained on only ~230K words. The competition has 542,947 *documents*, orders of magnitude more parallel text, so the "forgetful on long input" finding for 2020 GRUs probably doesn't carry over to a Transformer trained on that much data. The ±1-word context result shows that local context resolves most ambiguity.
- The 86.4% human agreement on BOLT, with 12% of disagreements due to genuine ambiguity, implies a noticeable irreducible error floor in any Egyptian Arabizi gold standard.

### Gaps
- No Egyptian paper found reports **CER**. All report word accuracy, BLEU or MRR, so there is no published Egyptian CER target to beat.
- Version mismatch: the 2014 papers used early, non-public BOLT versions, so they can't be compared with Shazal 2020, as stated in [Shazal et al. 2020](https://aclanthology.org/2020.wanlp-1.15.pdf).
- Full text of the 2023 IJCSE Franco-Arabic paper could not be retrieved.

---

## Q2. Other dialects and recent (2018–2026) neural work: which approach performed best, and by how much?

### Takeaway
In every dialect where two approaches were compared head to head, the neural character-level model (seq2seq, BiLSTM-CRF or Transformer) beats rule-based, CRF-only and SMT approaches. The margins range from ~2 points (NMT vs SMT, Algerian) to roughly halving CER (Transformer vs rules, Moroccan). The best reported word-level numbers are 93–97% word accuracy and CER 2.7–4.7%, but they come from easier **isolated-word, single-dialect** setups, not code-mixed sentences.

### Cited Findings

**Tunisian**
- Younes et al. 2018 (Procedia CS, ACLing): word-level character seq2seq for Tunisian, in both directions (Latin → Arabic and Arabic → Latin). Abstract only; numbers not retrieved — [doi 10.1016/j.procs.2018.10.481](https://doi.org/10.1016/j.procs.2018.10.481)
- Younes et al. 2020 (J. King Saud Univ. CIS): treats transliteration as **sequence labeling** and compares CRF, BiLSTM and **BiLSTM-CRF; the last was best with 96.78% correctly transliterated words**. In context on random Tunisian social-media messages, the total error rate was **2.7%, 25% of which were context errors** (abstract only) — [doi 10.1016/j.jksuci.2020.03.008](https://doi.org/10.1016/j.jksuci.2020.03.008)
- Masmoudi et al. 2019 (ACM TALLIP): targets CODA. A rule-based model plus a **CRF discriminative model working at both word and character level; "our models got a character error rate of 10.47%"** (abstract only) — [doi 10.1145/3364319](https://doi.org/10.1145/3364319)
- TArC / Gugliotta et al. (arXiv 2011.05152): a multi-task LSTM seq2seq (character decoding) for Tunisian "Arabish". Arabic-script **conversion accuracy went from below 70% to ~76% (75.30–77.83%)** while training on 22–27K tokens over semi-automatic annotation iterations. Token-type classification (arabizi / foreign / emotag) reached ~97% — [arXiv 2011.05152](https://arxiv.org/pdf/2011.05152)

**Algerian**
- Guellil et al. 2017 (Social MT workshop): character-level neural transliteration vs statistical (SMT) transliteration. **Best precision 73.66% internal / 45.35% external; NMT beat SMT by up to 2.18%** (abstract only) — [HAL hal-01570289](https://hal.science/hal-01570289)
- Guellil et al. 2018 (TALN, arXiv 1808.03437): hybrid method. Rules generate candidates (e.g., "kraht" yields 32 candidates); the best is chosen by lookup in a large social-media Arabic corpus plus an LM. **Best precision 75.11%** — [arXiv 1808.03437](https://arxiv.org/pdf/1808.03437)
- Seddah et al. 2020 (ACL; NArabizi treebank, Algerian, code-mixed with French) built pseudo-Arabizi by randomly diacritizing and then probabilistically romanizing Arabic UD text. Romanization BLEU was 0.60 with proper diacritization — [ACL 2020.acl-main.107](https://aclanthology.org/2020.acl-main.107.pdf)

**Moroccan**
- 2024 (Scientific African): **rule-based transliteration plus weighted Levenshtein** matching against a large Darija lexicon, with edit costs tuned to Darija. **MRR 92.14%, accuracy 88.44%** (abstract only) — [doi 10.1016/j.sciaf.2024.e02073](https://doi.org/10.1016/j.sciaf.2024.e02073)
- 2025 (Int. J. Information Management Data Insights): the "first transformer-based" Moroccan Arabizi → Arabic model. Character-level, trained on a semi-automatically built set of **33K word pairs**. **Word transliteration accuracy 93%, CER 4.73%** on unseen data (abstract only) — [doi 10.1016/j.jjimei.2025.100351](https://doi.org/10.1016/j.jjimei.2025.100351)
- 2026 (ACM; "Benchmarking Moroccan Darija Arabizi Transliteration"): **Transformer CER 11.71% / character-level accuracy 88.41%, vs rule-based baseline CER 21.37% / 77.9%**. The paper highlights OOV words and confusion patterns. The abstract says "Darija-to-Arabizi", so the direction is ambiguous (abstract only) — [doi 10.1145/3810280.3810281](https://doi.org/10.1145/3810280.3810281)
- 2023 (ICOA): LSTM seq2seq trained on a Moroccan biscript (Arabizi/Arabic) lexicon (abstract only; no numbers) — [doi 10.1109/icoa58279.2023.10308821](https://doi.org/10.1109/icoa58279.2023.10308821)
- atlasia/ATAM dataset and a Transformer trained from scratch with a task-specific BPE tokenizer (lr 3e-5, batch 256, 120 epochs). The README says limitations are "mainly due to the Tokenizer" — [GitHub BounharAbdelaziz/Transliteration-Moroccan-Darija](https://github.com/BounharAbdelaziz/Transliteration-Moroccan-Darija)

**Jordanian / Levantine**
- Talafha, Abu Ammar & Al-Ayyoub 2021, "Atar" (IJECE): **25K+ Jordanian Arabizi–Arabic pairs**, released publicly. Attention-based LSTM encoder-decoder: **79% accuracy, 88.49 BLEU** — [doi 10.11591/ijece.v11i3.pp2327-2334](https://doi.org/10.11591/ijece.v11i3.pp2327-2334); code at [GitHub bashartalafha/Arabizi-Transliteration](https://github.com/bashartalafha/Arabizi-Transliteration)
- Lebanese: work found is identification (Tobaili 2016), sociolinguistics, and LLM fine-tuning for conversation. A 2026 MENACOMM paper compares PEFT LLMs, an Arabizi → Arabic → Arabizi pipeline and agentic RAG for Lebanese Arabizi, but reports no transliteration CER (abstract only) — [doi 10.1109/menacomm69507.2026.11532871](https://doi.org/10.1109/menacomm69507.2026.11532871)

**LLMs (2024–2026)**
- "Arabizi vs LLMs" (arXiv 2502.20973): prompts GPT-4o, Claude 3.5 Sonnet, Gemini 1.5 Pro, Llama 3, Gemma, Mistral Large and Jais to **translate** Lebanese, Egyptian and Algerian Arabizi into Arabic and English. These are translation scores, not transliteration: BLEU is low, e.g., Egyptian averaged 9.65 BLEU, and the paper concludes "Models struggle significantly with Arabizi". One example error: "Almatar da" (this airport) translated as المطر (the rain) — [arXiv 2502.20973](https://arxiv.org/pdf/2502.20973)
- Nile-Chat transliteration (see Q1): a dialect-specific LLM gets ~58 BLEU / 84 chrF vs ≤5 BLEU for general LLMs — [ACL 2025.arabicnlp-main.25](https://aclanthology.org/2025.arabicnlp-main.25.pdf)
- Related non-Arabizi work with a similar technique: Judeo-Arabic (Hebrew-script → Arabic) seq2seq with tricks for length mismatch and forgetfulness (Dershowitz & Terner 2020), cited in [Shazal et al. 2020](https://aclanthology.org/2020.wanlp-1.15.pdf). An EACL 2026 paper does "Transliteration and Post-Correction for Judeo-Arabic" — [doi 10.18653/v1/2026.eacl-long.93](https://doi.org/10.18653/v1/2026.eacl-long.93) (not read)

### Inferences
- Head-to-head margins in favour of neural:
  - Seq2seq vs MLE dictionary (Egyptian, sentence context): +9.9 word-accuracy points.
  - BiLSTM-CRF vs CRF (Tunisian): best of three; the exact gap wasn't in the abstract.
  - Transformer vs rules (Moroccan): CER 11.71 vs 21.37.
  - NMT vs SMT (Algerian): +2.18.
- BiLSTM-CRF sequence labeling (Younes 2020) only works when the output is roughly aligned 1:1 with input characters. Egyptian CODA targets need insertions (long vowels, ة), deletions and word merges/splits, which suits encoder-decoder or CTC-style models better.
- The 4.7% CER (Moroccan) and 2.7% error rate (Tunisian) are for isolated words or clean messages. Document-level, code-mixed Egyptian data with diacritics and Latin names in the target will have a higher floor.

### Gaps
- Full texts of Younes 2018/2020, Masmoudi 2019, the Moroccan 2025/2026 papers and Atar could not be downloaded (publisher PDFs blocked curl), so architecture details beyond the abstracts are missing.
- No 2021–2026 paper was found that re-benchmarks **Egyptian** Arabizi → Arabic with a Transformer and reports CER on LDC2017T07.
- No published comparison of CTC vs attention seq2seq vs Transformer on the same Arabizi data was found.

---

## Q3. How do systems handle code-switched words, vowel ambiguity, digit letters, elongation and spelling variants?

### Takeaway
The literature converges on: (1) **detect foreign words and copy them through** rather than transliterate them; (2) **collapse letter elongation to at most 2** repeats; (3) let a character model learn digit and vowel mappings, constrained by a lexicon, morphological analyzer or LM; and (4) map fixed abbreviations (isa, msa, 7ma) by lookup. Digit meanings vary by dialect. In Egyptian, 2 = ء/ق, 3 = ع, 5 = خ, 7 = ح, 3' = غ; 8 and 9 mean غ and ق elsewhere.

### Cited Findings
- **Code-switching, copy vs transliterate:**
  - Shazal 2020 copies foreign words unchanged, via a "#" output symbol plus source reinsertion. Example target: "w aletli Tuesday" → وقالت لي Tuesday — [ACL 2020.wanlp-1.15](https://aclanthology.org/2020.wanlp-1.15.pdf)
  - In BOLT, Foreign and Sound tokens were auto-transliterated but **never corrected**. That is why Eskander 2014 scored only their tags, not their transliteration — [ACL W14-3612](https://aclanthology.org/W14-3612.pdf); [ACL W14-3901](https://aclanthology.org/W14-3901.pdf)
  - Ambiguous words: "men" can be English or من / مين — [ACL 2020.wanlp-1.15](https://aclanthology.org/2020.wanlp-1.15.pdf). "from" and "tab" are both English words and Arabizi — [ACL W14-3629](https://aclanthology.org/W14-3629.pdf)
  - English words inflected with Arabic morphology (el anniversary) are **not** tagged foreign. Some English is spelled phonetically by Egyptians ("lozar" for loser, "beace" for peace) — [ACL W14-3612](https://aclanthology.org/W14-3612.pdf)
  - Darwish's errors include "ellive" → ال+live and "felguc" → فال+GUC, i.e., Arabic clitics attached to a Latin word — [ACL W14-3629](https://aclanthology.org/W14-3629.pdf)
  - 3ARRIB scored 46.2% on English, name and sound tokens vs 84.6% on Egyptian words, because it didn't target them — [ACL W14-1604](https://aclanthology.org/W14-1604.pdf)
- **Vowels / long vowels:** CODA reinstates long vowels that Arabizi writes as short (ساعة vs سعة; قالت vs قلت) — [ACL W14-3612](https://aclanthology.org/W14-3612.pdf). 3ARRIB tags Arabizi letters with their word position because vowel mappings depend on position ("o" → أ word-initially) — [ACL W14-1604](https://aclanthology.org/W14-1604.pdf)
- **Digits and other consonants:**
  - The 2026 cross-dialect study (EMNLP Findings 2026, VARabiziLex):
    - **5 = خ** in Egyptian, Lebanese and Tunisian, but appeared only once in Algerian data and never in Moroccan.
    - **3' is used only in Egyptian, for غ.**
    - **8 = غ in Egypt, Lebanon and Tunisia, but ه in Algeria and Morocco.**
    - ق is written **2 in Egyptian/Lebanese** (bet2ol, 2adim) but **9 or g in Morocco/Tunisia** (9al, 9dim). The Egyptian قانون was mostly "qanoon".
    - Egyptian participants averaged many distinct spellings per word, but the most frequent spelling usually showed regularity.
    - [arXiv 2608.02555](https://arxiv.org/pdf/2608.02555)
  - "2r → ق (p=0.459)" was a learned Egyptian mapping — [ACL W14-3629](https://aclanthology.org/W14-3629.pdf)
  - Consonant ambiguities annotators had to fix: س/ص, ض/ظ, ي/ى, ة vs ه/ت — [ACL W14-3612](https://aclanthology.org/W14-3612.pdf)
- **Elongation:** collapse runs of more than 2 to 2 — Darwish ("salaaaam" → "salaam") [ACL W14-3629](https://aclanthology.org/W14-3629.pdf); 3ARRIB ("iiiii" → "ii") [ACL W14-1604](https://aclanthology.org/W14-1604.pdf); Shazal (habiibii) [ACL 2020.wanlp-1.15](https://aclanthology.org/2020.wanlp-1.15.pdf). Shazal also caps output loops (6+ repeats cut to 5) — [ACL 2020.wanlp-1.15](https://aclanthology.org/2020.wanlp-1.15.pdf)
- **Spelling variants:**
  - Handled through candidate generation constrained to a large word list (Darwish), a morphological analyzer (3ARRIB/CALIMA), weighted Levenshtein to a lexicon (Moroccan 2024), or character-level neural models plus FastText subword word embeddings (Shazal) — [ACL W14-3629](https://aclanthology.org/W14-3629.pdf); [ACL W14-1604](https://aclanthology.org/W14-1604.pdf); [doi 10.1016/j.sciaf.2024.e02073](https://doi.org/10.1016/j.sciaf.2024.e02073); [ACL 2020.wanlp-1.15](https://aclanthology.org/2020.wanlp-1.15.pdf)
  - Gugliotta's dissertation notes that Tunisian Arabizi, influenced by French, doubles consonants (rr, ss) in Algeria and Morocco — [arXiv 2608.02555](https://arxiv.org/pdf/2608.02555)
- **Word-boundary mismatch:** handled with [+]/[-] merge and split tokens in Shazal ([ACL 2020.wanlp-1.15](https://aclanthology.org/2020.wanlp-1.15.pdf)) and with clitic tokenization of the LM in 3ARRIB ([ACL W14-1604](https://aclanthology.org/W14-1604.pdf)).

### Inferences (transfer to the competition: 542,947 Egyptian Franco → Arabic pairs, no external data or pretrained models, CER ranking)
- **Code-switching:** the target keeps Latin names and terms (a peer team reports this in 33% of rows; see Q5). A copy-friendly design therefore matters: a shared Latin vocabulary on both sides, a pointer/copy mechanism, or Shazal's "#" placeholder trick. A small token-type tagger (Eskander) trained on aligned data can flag copy spans.
- **Elongation:** the published default is collapsing to 2, but the reference may keep laugh runs (ههههه). The peer team chose *not* to squash for this reason. Treat it as an ablation scored by dev CER rather than copying the literature.
- **Alif/Ya:** don't normalize targets when CER is scored on exact characters. Shazal found Alif/Ya normalization slightly hurt, and the peer team estimates a ≥2.47% CER penalty.
- **Lexicon and LM ideas that transfer without external data:** build the lexicon (Darwish-style candidate filtering) and a word n-gram LM *from the Arabic side of the provided training set*. Use them for n-best reranking or shallow fusion with the neural model. Darwish got +11.6 points from LM reranking (77.1 → 88.7), and 3ARRIB's morphological filter plus LM added 3.4 over LM alone.
- **Fixed expressions (isa, msa, 7ma, ok):** these can be learned from the training data rather than hand-coded, since the data is large.
- **Not transferable:** CALIMA/MADAMIRA (external analyzers), the 392M-word external LM, Twitter word lists, and English corpora.

### Gaps
- No paper measured how much of the CER is attributable to each phenomenon (digits vs vowels vs foreign words) at the character level.
- No study was found on whether to keep or remove target diacritics in Egyptian Arabizi transliteration. BOLT CODA targets are undiacritized.

---

## Q4. Evaluation metrics and dominant error types

### Takeaway
Most Arabizi papers report **word accuracy** (exact and Alif/Ya-normalized), sometimes **BLEU** (needed when word boundaries change), **MRR** for candidate generators, and only recently **CER** (Tunisian 10.47%, Moroccan 4.73% and 11.71%). The dominant errors across papers are: (a) plausible but non-standard (non-CODA) spellings and valid variants; (b) genuinely ambiguous words needing context (matar: مطار vs مطر); (c) wrong morphology or affixes; (d) foreign/Arabizi confusion and pass-through; (e) out-of-vocabulary words.

### Cited Findings
- Metrics by paper:
  - Darwish: MRR 0.84 and in-context accuracy 88.7% — [ACL W14-3629](https://aclanthology.org/W14-3629.pdf)
  - 3ARRIB: exact and A/Y-normalized word accuracy — [ACL W14-1604](https://aclanthology.org/W14-1604.pdf)
  - Eskander: a combined tag-plus-transliteration accuracy — [ACL W14-3901](https://aclanthology.org/W14-3901.pdf)
  - Shazal: word accuracy on source-aligned output (with [+]/[-] tokens) plus BLEU on the final output, both exact and A/Y-normalized — [ACL 2020.wanlp-1.15](https://aclanthology.org/2020.wanlp-1.15.pdf)
  - Masmoudi: CER — [doi 10.1145/3364319](https://doi.org/10.1145/3364319)
  - Moroccan 2025: word transliteration accuracy plus CER — [doi 10.1016/j.jjimei.2025.100351](https://doi.org/10.1016/j.jjimei.2025.100351)
  - Moroccan 2026: CER and character-level accuracy — [doi 10.1145/3810280.3810281](https://doi.org/10.1145/3810280.3810281)
  - Atar: accuracy and BLEU — [doi 10.11591/ijece.v11i3.pp2327-2334](https://doi.org/10.11591/ijece.v11i3.pp2327-2334)
  - Nile-Chat: BLEU, chrF and BERTScore — [ACL 2025.arabicnlp-main.25](https://aclanthology.org/2025.arabicnlp-main.25.pdf)
- Error distributions:
  - 3ARRIB, Egyptian words: 25% non-CODA but plausible; 27% ambiguous in context; 2% input typos; 46% wrong or impossible word — [ACL W14-1604](https://aclanthology.org/W14-1604.pdf)
  - 3ARRIB, by component: 48% of errors had the right answer available but not chosen, i.e., a ranking failure — [ACL W14-1604](https://aclanthology.org/W14-1604.pdf)
  - Darwish: of 157 in-context errors, 91 were unrelated words and 46 spelling or morphological variants — [ACL W14-3629](https://aclanthology.org/W14-3629.pdf)
  - Shazal seq2seq (205 words): 85% correct, 5% CODA errors, 4% valid variants, 5% wrong, 0% Arabizi passed through. MLE passed Arabizi through in 18% of words. **82% of seq2seq utterances were fully acceptable, vs 46% for MLE.** Some gold errors exist, e.g., English "invite" transliterated as nonsense Arabic — [ACL 2020.wanlp-1.15](https://aclanthology.org/2020.wanlp-1.15.pdf)
  - Younes 2020: 25% of the remaining in-context errors are context errors (abstract) — [doi 10.1016/j.jksuci.2020.03.008](https://doi.org/10.1016/j.jksuci.2020.03.008)
  - Eskander tagging: Name was the hardest tag (recall 53.7% on Test). Gold-standard errors accounted for 40–100% of tag errors depending on the tag — [ACL W14-3901](https://aclanthology.org/W14-3901.pdf)
- Human ceiling: 86.4% word agreement on BOLT. 60% of disagreements are spelling-convention issues (especially hamza/Alif/Ya) and 12% genuine ambiguity — [ACL W14-3612](https://aclanthology.org/W14-3612.pdf)

### Inferences
- With exact-character CER, the "valid variant" and "non-CODA plausible" categories (roughly 9% of seq2seq words in Shazal; 25% of 3ARRIB errors) still count as errors. The best lever is **matching the majority spelling convention of the training targets**: hamza forms, ى/ي, ة/ه, word joining. Large-data neural models, n-best reranking with an in-domain LM, and ensembling all push toward the majority form.
- Because 48% of pipeline errors were ranking failures, **n-best reranking and ensembling** (e.g., an n-gram LM trained on the targets, or agreement across checkpoints) is a well-supported idea.
- CER is far more forgiving than word accuracy for near-miss spellings, so published word accuracies of 80–85% are compatible with CERs in the single digits.

### Gaps
- No paper reports CER and word accuracy side by side on Egyptian data, so word accuracy can't be converted to an expected CER.

---

## Q5. GitHub, Kaggle and HuggingFace resources

### Takeaway
Public code exists for the Egyptian seq2seq (CAMeL Lab), Jordanian Atar, a rule-based Egyptian/Franco transliterator, and several Moroccan Transformers. Most datasets are Moroccan, Jordanian or LLM-generated, and **all are forbidden as training data in this competition**. Their value is architectural reference only. A peer team in the same Cairo University course has published its plan and its dataset statistics.

### Cited Findings
- **CAMeL-Lab/seq2seq-transliteration-tool**: Shazal et al. 2020 code (character seq2seq plus FastText word embeddings, MLE baseline, accuracy/BLEU scripts, exact LDC split file lists) — [GitHub](https://github.com/CAMeL-Lab/seq2seq-transliteration-tool)
- **bashartalafha/Arabizi-Transliteration**: Atar attention LSTM plus a 25K-pair Jordanian corpus; 79% accuracy, 88.49 BLEU — [GitHub](https://github.com/bashartalafha/Arabizi-Transliteration)
- **AMR-KELEG/Franco-Arabic-Transliterator** (26 stars): rule-based Franco → Arabic (pip `franco_arabic_transliterator`) with "lexicon" or "language-model" disambiguation, e.g., "2zayak ya 7abeby" → ازيك يا حبيبي. No accuracy reported — [GitHub](https://github.com/AMR-KELEG/Franco-Arabic-Transliterator)
- **BounharAbdelaziz/Transliteration-Moroccan-Darija** and the HF model atlasia/Transliteration-Moroccan-Darija (gated): Transformer trained from scratch with a custom BPE tokenizer on atlasia/ATAM. No metrics in the README — [GitHub](https://github.com/BounharAbdelaziz/Transliteration-Moroccan-Darija)
- HuggingFace datasets found by search (cards not inspected unless stated): `arbml/Arabizi_Transliteration`, `UBC-NLP/nilechat-arabizi-egy` (gated), `UBC-NLP/nilechat-arabizi-mor`, `elkababi2/Darija-Text-Ar-Arabizi`, `medievalo/arabizi-msa-transliteration`, `akhanafer/arabic-to-arabizi` — [HF API search "arabizi"](https://huggingface.co/api/datasets?search=arabizi)
- HuggingFace models: `ayoub-alla/byt5-small-darija-arabizi`, `djalil23/arabizi-darija-byt5`, `masterofaudio2077/byt5-small-arabizi-word`, `medievalo/Qwen2.5-1.5B-Arabizi-MSA-Transliterator`, `mohamedtolba/opus-mt-tc-big-en-ar-finetuned-franco-to-arabic-*` (Egyptian Franco, fine-tuned MarianMT), `SI2M-Lab/DarijaBERT-arabizi`. None publish comparable benchmark numbers in search metadata — [HF API search "arabizi"](https://huggingface.co/api/models?search=arabizi); [HF API search "franco"](https://huggingface.co/api/models?search=franco)
- **Peer project in the same course: mostafasamiir/arabizi-transliteration** ("NLP Fall 2026, Cairo University"). Its README states the competition rules: only `dataset.csv`, CER ranking, WER and exact match also reported, test released one day before delivery, ≥3 feature representations and ≥2 models. It also gives dataset statistics, which I could not verify independently:
  - 542,947 rows, each a **whole document** (median 1,993 Franco characters, 322 words, 13 lines; 1.25B Franco characters total).
  - Non-empty lines align between Franco and Arabic in 88% of rows; target/source length ratio is 0.72–1.04.
  - **Targets keep diacritics in 83% of rows and Latin names or terms in 33% of rows.**
  - Some targets are rewritten rather than transliterated ("NASA" → وكالة ناسا).
  - Alif/Ya-variant letters are 2.47% of target characters; the raw spelling is 98–99% consistent (في 99.2%, اللي 98.8%).
  - Their planned models: an n-gram/dictionary baseline, char BiLSTM+CTC, LSTM seq2seq with attention, and a character Transformer on ≤256-character aligned chunks.
  - Results section not yet filled in.
  - [GitHub mostafasamiir/arabizi-transliteration](https://github.com/mostafasamiir/arabizi-transliteration)
- LDC BOLT Egyptian Arabic SMS/Chat and Transliteration: LDC2017T07, license required — [LDC catalog](https://catalog.ldc.upenn.edu/LDC2017T07) (via [Shazal et al. 2020](https://aclanthology.org/2020.wanlp-1.15.pdf))

### Inferences
- Under the competition rules, none of these datasets or checkpoints can be used for training. Usable takeaways are design patterns:
  - character-level encoder-decoder or Transformer;
  - word-embedding features trained only on the provided data (Shazal trained FastText on in-domain Arabizi; pretrained embeddings are allowed per the rules);
  - a custom tokenizer (the Moroccan BPE model blamed its tokenizer for its limitations, which suggests character or byte-level units are safer);
  - an MLE dictionary for seen words;
  - repetition capping at decode time.
- The peer team's statistics (document-level rows, retained diacritics and Latin terms, rewritten targets) mean the competition task differs from BOLT/CODA word-level transliteration. Long-context chunking, alignment of lines/sentences, and copying Latin spans are first-order concerns absent from the literature.

### Gaps
- Dataset cards for the HF Arabizi datasets were not inspected (some are gated). No Kaggle Arabizi transliteration competition or leaderboard was found. Kaggle was not searchable with the tools available.
- The peer team's dataset statistics are self-reported in a README and were not verified against the data here.
