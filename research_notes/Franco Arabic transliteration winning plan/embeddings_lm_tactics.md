# Embeddings, in-domain LMs, rubric-compliant features and competition tactics for Egyptian Franco-Arabic (Arabizi → Arabic script) transliteration ranked by CER

Method note: WebFetch/WebSearch were unavailable to this researcher, so every source below was pulled directly with `curl` (GitHub raw READMEs/source, arXiv abstract pages, ACL Anthology PDFs converted with `pdftotext`, HTTP `HEAD` requests for exact file sizes, and streaming the first line of `.vec` files to get the vocabulary size). Numbers marked "bytes" are the exact `Content-Length` returned by the download server on 2026-12-13.

---

## 1. Which pretrained Arabic/Egyptian embeddings exist and can be downloaded (sizes, licences, URLs)?

### Takeaway
The usable allowed resources are fastText Common Crawl vectors for Arabic (`cc.ar.300`) and Egyptian Arabic (`cc.arz.300`), fastText Wikipedia vectors (`wiki.ar`, `wiki.arz`), AraVec 3.0 word2vec models (Twitter and Wikipedia, 100/300-d), and BPEmb Arabic subword embeddings. All of them are **Arabic-script only**, so they can represent the *target* side (and candidate outputs for reranking), not the Latin-script Arabizi input. A sample of the `cc.arz` vocabulary showed no Arabizi tokens. The smallest practical files are `cc.arz.300.vec.gz` (~208 MB, 356K words), `wiki.arz.vec` (~144 MB, 55K words) and BPEmb `ar` (~3.8 MB for vs=10k, d=100).

### Cited Findings
- **fastText Common Crawl + Wikipedia vectors ("157 languages")**: CBOW with position weights, dim 300, char n-grams of length 5, window 5, 10 negatives. Arabic and "Egyptian Arabic" are both listed with `bin` and `text` downloads. Licence: **Creative Commons Attribution-Share-Alike 3.0**. Cite Grave, Bojanowski, Gupta, Joulin & Mikolov, "Learning Word Vectors for 157 Languages" (LREC 2018). There is an official `reduce_model.py` / `fasttext.util.reduce_model(ft, 100)` to shrink to a lower dimension. — [fastText crawl-vectors page](https://fasttext.cc/docs/en/crawl-vectors.html)
- Exact file sizes and vocabularies (from `Content-Length` and the `.vec` header line) — [fastText crawl-vectors page](https://fasttext.cc/docs/en/crawl-vectors.html):
  - `https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.ar.300.bin.gz`: 4,500,982,519 bytes (~4.5 GB)
  - `https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.ar.300.vec.gz`: 1,272,365,870 bytes (~1.27 GB). Header: **2,000,000 words × 300**
  - `https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.arz.300.bin.gz` (Egyptian): 2,654,231,708 bytes (~2.65 GB)
  - `https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.arz.300.vec.gz` (Egyptian): 207,839,838 bytes (~208 MB). Header: **356,316 words × 300**
- **fastText Wikipedia vectors (older set)**: skip-gram, dim 300, default parameters (Bojanowski et al. 2016/2017, "Enriching Word Vectors with Subword Information"). "Egyptian Arabic" and "Arabic" are both listed. Licence: **CC BY-SA 3.0**. — [fastText wiki vectors page](https://fasttext.cc/docs/en/pretrained-vectors.html)
  - `https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.arz.zip` (bin+text): 2,421,157,495 bytes. `wiki.arz.vec`: 144,159,529 bytes. Header: **54,595 words × 300**
  - `https://dl.fbaipublicfiles.com/fasttext/vectors-wiki/wiki.ar.zip`: 4,243,104,161 bytes. `wiki.ar.vec`: 1,610,017,300 bytes. Header: **610,977 words × 300**
- **Empirical check of `cc.arz` for Arabizi tokens**: I streamed the first 60,000 rows of `cc.arz.300.vec.gz`. 13,236 entries were pure `[A-Za-z0-9]` tokens, but they were English/web boilerplate (`the of and to in … style template text link`, `2px 2nd 3rd 5th 7th 3d 2x`). None of the Arabizi probes I tried (`ana, enta, keda, ezay, mesh, msh, 7abibi, habibi, wallah…`) appeared, and no digit-letter Arabizi patterns showed up. — [cc.arz.300.vec.gz](https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.arz.300.vec.gz) (own measurement)
- **AraVec 3.0** (Soliman, Eisa & El-Beltagy, ACLing 2017): 16 word2vec (gensim) models trained on Twitter and Arabic Wikipedia, >1,169,075,128 tokens in total. There are unigram and n-gram (phrase) variants, CBOW and Skip-Gram, at dim 100 and 300. — [AraVec GitHub README](https://github.com/bakrianoo/aravec)
  - Twitter: 66,900,000 docs. Unigram vocabulary 1,259,756; n-gram vocabulary 1,476,715.
  - Wikipedia: 1,800,000 docs. Unigram vocabulary 320,636; n-gram vocabulary 662,109.
  - Download pattern: `https://bakrianoo.ewr1.vultrobjects.com/aravec/full_{uni|grams}_{cbow|sg}_{100|300}_{twitter|wiki}.zip`. Measured sizes: `full_uni_sg_100_twitter.zip` = 963,874,258 bytes (~0.96 GB); `full_uni_cbow_300_twitter.zip` = 2,833,686,412 bytes (~2.8 GB).
  - Loading requires gensim ≥ 3.4. The README's demo queries are Egyptian (football players such as ابو تريكه → حسام_غالي, وائل_جمعه), so the Twitter data clearly includes Egyptian content.
- **AraVec licence**: the GitHub API reports `"license": null` (no licence file); the last push was 2021-04-04. — [GitHub API: bakrianoo/aravec](https://api.github.com/repos/bakrianoo/aravec)
- **AraVec has no Egyptian-only model**: the current 3.0 README lists only "Twitter" and "Wikipedia" domains. I found no separate "Egyptian Twitter" model in it. — [AraVec GitHub README](https://github.com/bakrianoo/aravec)
- **BPEmb** (Heinzerling & Strube, LREC 2018): "pre-trained subword embeddings in 275 languages, based on Byte-Pair Encoding (BPE) and trained on Wikipedia". It is selectable by vocabulary size (default 10k) and dimension (e.g. 50/100/300). The repo licence is **MIT**. — [BPEmb README](https://github.com/bheinzerling/bpemb); [BPEmb LICENSE](https://raw.githubusercontent.com/bheinzerling/bpemb/master/LICENSE)
  - Arabic files: `https://bpemb.h-its.org/ar/ar.wiki.bpe.vs10000.d100.w2v.bin.tar.gz` = 3,789,765 bytes, and the SentencePiece model `ar.wiki.bpe.vs10000.model` = 428,120 bytes. The `https://bpemb.h-its.org/arz/` page also returns HTTP 200, so an Egyptian-Wikipedia BPEmb appears to exist. — [BPEmb Arabic page](https://bpemb.h-its.org/ar/)

### Inferences
- Because all pretrained resources are Arabic-script, the useful insertion points are: (a) initialising or regularising the **decoder's output-side word/subword representation**; (b) **scoring candidate Arabic outputs** (an OOV/plausibility feature or nearest-neighbour "snap" of a generated word to an in-vocabulary word); and (c) initialising **Arabic character embeddings**. For (c), the fastText `.bin` models can produce a vector for any string, including single letters, via their char n-gram buckets.
- For the Arabizi *input* side, the rule-compliant route is to train your own fastText/word2vec on the **provided training data's Arabizi side**. That is neither an external dataset nor a pretrained model. Shazal et al. (2020) did exactly this; see question 2.
- Practical size choice: `cc.arz.300.vec.gz` (208 MB, Egyptian, CC BY-SA) is the best fit. Load only words that occur in the training targets (or the top N) to keep the embedding matrix small. Use the `.bin` (2.65 GB) only if you need OOV vectors.
- For the Egyptian target, `cc.arz` (356K vocabulary, web-crawled) is very likely closer than `wiki.arz` (55K vocabulary). Note that Egyptian Arabic Wikipedia is known to contain many bot-generated stub articles; this is from my own knowledge, not a fetched source.

### Gaps
- I found no maintained, downloadable "Arabic character embeddings" resource. The fastText n-gram route above is my inference, not a published resource.
- I could not confirm which vocabulary sizes and dimensions BPEmb offers for `arz`; the page HTML did not parse.
- AraVec has no licence. Whether "free to use" (README wording) suffices for a course is a judgement call.
- I did not verify whether AraVec v1/v2 ever shipped an Egyptian-specific Twitter model. If the course brief mentions one, it is not in the current README.

---

## 2. How have pretrained word/subword/char embeddings been used in character-level seq2seq or transliteration, and with what gains?

### Takeaway
The best-documented recipe comes from NYU Abu Dhabi's CAMeL Lab. They use a character-level GRU encoder–decoder with attention and, at every character timestep, concatenate the character embedding with the **fastText embedding of the word that character belongs to**. On Arabic text normalization (QALB 2014 dev), fastText word features lifted F1 from **66.49 to 70.15** (+3.66). Word2vec word features *hurt* (63.33), because word2vec cannot handle OOV or noisy words. The same lab applied this recipe to Egyptian Arabizi, using fastText trained only on in-domain Arabizi text. Their best word-in-context system reached **80.6% word accuracy vs 70.7% for a dictionary (MLE) baseline** on a blind test set.

### Cited Findings
- **Watson, Zalmout & Habash (EMNLP 2018)**, "Utilizing Character and Word Embeddings for Text Normalization with Sequence-to-Sequence Models" — [ACL Anthology D18-1097](https://aclanthology.org/D18-1097.pdf):
  - Architecture: char-level seq2seq with character-based attention. Each char input is its own learned char embedding concatenated with a pretrained word embedding of the word containing it; a special whitespace embedding `w_` is used for spaces. Word features are fed to the encoder only.
  - Settings: char embedding 128, hidden 256, dropout 0.1, scheduled sampling probability 0.35, gradient clip 10, Adam with learning rate 0.0005, 30 epochs, beam 5. A post-processing step collapses runaway repetitions of ≥6 down to 5.
  - Word embeddings: fastText, dim 300, one epoch over Arabic Gigaword. The "narrow" model uses window 2, "wide" uses window 5, and the min n-gram size was reduced from 3 to 2 for Arabic single-character clitics.
  - QALB 2014 dev ablation (P/R/F1): **No word embeds 81.55/56.13/66.49; Word2Vec 82.16/51.53/63.33; FastText (narrow) 80.00/62.46/70.15**. Wide 68.73, Concat (narrow+wide) 69.56. Preprocessing with MADAMIRA→MLE consistently *hurt*: narrow + preprocessing scored 67.20.
  - Test F1: **70.39 (QALB 2014) and 73.19 (QALB 2015)**, vs CUFE 66.68/72.87 and CLMB 67.91. That was state of the art at the time.
  - Error-class breakdown of the gold edits: **Hamza 29.8% of gold errors (F1 92.8)**, Space 10.5% (F1 87.5), Ta Marbuta 4.8% (F1 95.4), Alif Maqsura 0.8% (F1 83.3), Repeated letter 0.7% (F1 81.8).
- **Shazal, Usman & Habash (WANLP 2020)**, "A Unified Model for Arabizi Detection and Transliteration using Sequence-to-Sequence Models" — [ACL Anthology 2020.wanlp-1.15](https://aclanthology.org/2020.wanlp-1.15.pdf):
  - Data: BOLT Egyptian Arabic SMS/Chat + Transliteration corpus (LDC2017T07): 287K Egyptian Arabizi words, manually validated, with train/dev/test of 54,859 / 5,408 / 6,653 lines (230,354 / 28,861 / 27,800 words). A further ~1M untagged Arabizi words were used only to train fastText.
  - Architecture: 2-layer GRU encoder (first layer bidirectional) and 2-layer GRU decoder with Luong attention. **Character embeddings are concatenated with embeddings of the word the character appears in, at every timestep**. Scheduled sampling 0.35, char embedding 256, hidden 256, dropout 0.1, grad clip 11.5, Adam with learning rate 0.0005, 40 epochs, beam 5. The settings came from about 80 dev experiments.
  - Word embeddings: fastText dim 300 trained on the **in-domain unannotated Arabizi** with defaults, except context window = 2 and min n-gram = 2. When preprocessing was used, the fastText corpus was preprocessed the same way.
  - Preprocessing: lowercase, and collapse runs of >2 repeated characters to 2 (e.g. `Habiiiiiibiiiiii`). Foreign words, emoji and emoticons are mapped to a `#` placeholder and copied back from the source after decoding. Word merges and splits are marked with `[+]` / `[-]` tokens.
  - **They did not apply Alef/Ya (AY) normalization** because it "lowered the normalized accuracy by 0.1% absolute on average".
  - Dev results (exact word accuracy / exact BLEU) — the **character-level vs word-level evidence**:
    - MLE word lookup: 74.7 / 46.5 without preprocessing, **76.7 / 50.0 with**.
    - Seq2seq LINE2LINE (whole utterance): 70.5 / 47.0 without preprocessing, 74.8 / 55.4 with.
    - Seq2seq WORD2WORD with ±1 word of context: 83.5 / 63.5 without preprocessing, **84.2 / 64.5 with**.
    - ±1 word of context beat ±2 and ±3. Context words are marked with `<bos> <bow> … <eow> <eos>` and are not themselves transliterated.
  - Test results: **MLE 70.7% accuracy / 42.8 BLEU vs Seq2seq WORD2WORD 80.6% / 58.7 BLEU** (+9.9 accuracy, +15.9 BLEU).
  - Hybrid system (MLE for words seen in training, which covers 85% of words; seq2seq for unseen words): 82.9% accuracy on dev vs 84.2% for seq2seq alone. Prediction time fell from 1,884 s to 270 s. "MLE did almost as well on words seen in training… Seq2Seq easily outperformed MLE on unseen words."
  - Manual error analysis of 205 words: acceptable outputs **95% (seq2seq) vs 81% (MLE)**. MLE's dominant error was passing Arabizi through untransliterated (18%). In 5% of words the gold reference itself was questionable.
  - The paper does **not** report an ablation isolating the fastText word-feature gain on Arabizi.
- **Merhav & Ash (COLING 2018)**, "Design Challenges in Named Entity Transliteration": on Wikidata EN→AR names, 1-best word error rate was **Transformer (T2T) 0.45, Phonetisaurus WFST 0.51, RNN Seq2Seq 0.53**. 3-best WER was 0.24 / 0.30 / 0.36. "The recent Tensor2Tensor Transformer architecture outperforms the WFST approach and the Seq2Seq approach on every language." — [ACL Anthology C18-1053](https://aclanthology.org/C18-1053.pdf)

### Inferences
- For this project (Latin input, Arabic output, provided parallel data only), the most directly evidenced booster is a **word-level feature on the encoder side**: concatenate each source character's embedding with a fastText vector of its *Arabizi* source word, trained on the provided training (and test-input) Arabizi text. This is the "char-to-word combination" the rubric encourages. It is supported on Arabic by Watson et al. 2018 (+3.66 F1) and used on Egyptian Arabizi by Shazal et al. 2020.
- Use **fastText (subword), not word2vec**, for the word feature. Watson's ablation shows word2vec *below* no word features at all (63.33 vs 66.49) on noisy input. Arabizi spelling is extremely noisy (`7abby / 3abiibii / 3abibi`, per Shazal), so OOV handling is essential. Use a narrow window (2) and min n-gram 2.
- The pretrained Arabic vectors (`cc.arz`) are best used on the output side:
  - as a **reranking feature**: in-vocabulary flag, frequency rank, or cosine similarity to a context centroid for each hypothesis word;
  - as a **word-level "snap" or tie-breaker** among n-best variants that differ only in hamza, taa marbuta or alef maqsura;
  - to **initialise decoder character embeddings**, by averaging the vectors of n-grams containing each letter from the `.bin`.

  I found no published gain for these specific uses in Arabizi, so they must be validated on dev.
- Two cheap, evidenced tricks to copy: **repetition elision** (character runs >2 → 2) on the input, and the **runaway-repetition guard** on output (≥6 repeats → 5). Both are in Shazal and Watson.
- A whole-line seq2seq can underperform word-in-context: Shazal's LINE2LINE was below the MLE baseline. If the course data has aligned words (same token count on both sides), word-in-context modelling plus a seen-word lookup is a strong, evidenced design. If it does not align 1:1, the merge/split token approach is the published workaround.

### Gaps
- No paper found quantifies pretrained *Arabic-script* embeddings (`cc.arz`, AraVec) improving an Arabizi→Arabic model. That gain is unmeasured.
- No source found for decoder-side pretrained word embeddings improving char-level transliteration CER.

---

## 2b. (Objective b) Satisfying the rubric's feature-representation and model-comparison requirements in a way that also helps the score

### Takeaway
Each rubric item can be an ablation that also feeds the final system. The two CAMeL Lab papers give a ready-made template for the experiment table: "no word features vs word2vec vs fastText" (Watson) and "word lookup vs line-level char seq2seq vs word-in-context char seq2seq" (Shazal).

### Cited Findings
- Character-level vs word-level template: MLE word lookup vs LINE2LINE char seq2seq vs WORD2WORD±1 char seq2seq, with and without preprocessing; numbers are in question 2. — [Shazal et al. 2020](https://aclanthology.org/2020.wanlp-1.15.pdf)
- Word-representation ablation template: no word embeddings vs word2vec vs fastText, and narrow vs wide vs concatenated embeddings; numbers are in question 2. — [Watson et al. 2018](https://aclanthology.org/D18-1097.pdf)
- fastText word vectors are built from character n-grams (subword information), which is why they cover OOV words. — [fastText wiki vectors page citing Bojanowski et al. 2017](https://fasttext.cc/docs/en/pretrained-vectors.html)
- Model-comparison precedent with CER: Dakshina reports single-word transliteration CER for three systems: pair 6-gram WFST, Transformer and LSTM. Example Hindi CER: 14.7 / 13.4 / 13.9. The Transformer had the best CER on 8 of 12 languages; the LSTM and pair 6g were best on 2 each. — [Roark et al., LREC 2020 (Dakshina)](https://aclanthology.org/2020.lrec-1.294.pdf)

### Inferences
- Suggested ≥3 feature representations, all trained on the provided data unless noted:
  1. **One-hot / trainable character embeddings** (baseline encoder input).
  2. **Character n-gram features** (hashed 2–4-gram bucket embeddings summed per character or per word, as in fastText).
  3. **Word-level features**: an in-domain fastText Arabizi word vector concatenated to each char (the char-to-word combination), plus optional hand features such as word length, contains-digit (2/3/5/7/8/9), and English-word flag.
  4. **Pretrained Arabic embeddings** (`cc.arz`) on the target side, used for reranking or decoder char-embedding initialisation.
  5. **Contextual representation**: ±1 neighbouring word context (Shazal) or BiLSTM states.
- **Character-level vs word-level investigation**: run (i) a word dictionary/MLE lookup, (ii) char seq2seq with no word features, and (iii) char seq2seq + word features / word-in-context, and report dev CER for seen vs unseen words separately. Shazal's finding (lookup ≈ seq2seq on seen words, seq2seq ≫ lookup on unseen) is the expected result and justifies a hybrid.
- **≥2 models**: a BiLSTM-attention seq2seq vs a GRU or Transformer seq2seq covers the requirement. Adding a non-neural baseline (rules + LM, or MLE + LM) makes the comparison richer and provides an ensemble or rerank component.

### Gaps
- No source ties these representations to Franco-Arabic CER specifically. Expected gains must be measured on the course dev split.

---

## 3. In-domain language models trained only on the target side of the provided data: shallow fusion, noisy-channel reranking, n-best reranking; typical gains

### Takeaway
External LM integration reliably helps seq2seq models:
- Shallow fusion: ~9% relative WER reduction in speech recognition (Kannan et al. 2018), and the best first-pass method in a systematic comparison (Toshniwal et al. 2018).
- Noisy-channel reranking: up to +3.2 BLEU in machine translation (Yee et al. 2019).
- In transliteration, Dakshina's noisy channel (pair-6gram transliterator × word trigram LM) roughly **halved sentence word error rate** vs single-word transliteration (Hindi 24.6 → 11.0) and beat full-sentence Transformers on 9 of 12 languages.

The caveat is that all of these used LMs trained on much more text than the parallel data. With target-side-only LMs (allowed here), expect smaller but still real gains, mainly in resolving orthographic ambiguity (hamza, ة/ه, ى/ي) from context.

### Cited Findings
- **Kannan et al. (ICASSP 2018)**, "An analysis of incorporating an external language model into a sequence-to-sequence model": shallow fusion is "log-linear interpolation with a separately trained language model at each step of the beam search". On Google Voice Search it gave a **9.1% relative WER reduction** with a wordpiece neural LM, "obviating the need for second-pass rescoring". — [arXiv:1712.01996](https://arxiv.org/abs/1712.01996)
- **Toshniwal et al. (SLT 2018)**, "A Comparison of Techniques for Language Model Integration in Encoder-Decoder Speech Recognition": "Surprisingly, for first-pass decoding, the rather simple approach of shallow fusion performs best across data sets". Cold fusion had a lower oracle error and won after second-pass rescoring on one Google set. — [arXiv:1807.10857](https://arxiv.org/abs/1807.10857)
- **Gulcehre et al. (2015)**, "On Using Monolingual Corpora in Neural Machine Translation" (shallow/deep fusion): up to **+1.96 BLEU** on low-resource Turkish-English and +1.59 on Chinese-English chat. — [arXiv:1503.03535](https://arxiv.org/abs/1503.03535)
- **Sriram et al. (2017)**, "Cold Fusion": training the seq2seq model together with a pretrained LM gives faster convergence and better generalization, and "almost complete transfer to a new domain while using less than 10% of the labeled training data". — [arXiv:1708.06426](https://arxiv.org/abs/1708.06426)
- **Yee, Ng & Auli (EMNLP 2019)**, "Simple and Effective Noisy Channel Modeling for Neural Machine Translation": a reverse (channel) seq2seq model p(x|y) plus LM p(y) reranks the direct model's n-best. It reached up to **+3.2 BLEU** over the direct model on WMT'17 De-En and "consistently outperform[s]… right-to-left reranking models and ensembles of direct models". Note the LMs were trained on billions of words. — [arXiv:1908.05731](https://arxiv.org/abs/1908.05731)
- **Dakshina dataset (Roark et al., LREC 2020)**: the noisy channel combined a pair-6gram WFST transliterator with an unpruned Katz-smoothed **word trigram LM** over native-script Wikipedia, decoding k-best per word then applying the LM. Whitespace-evaluation sentence WER, single-word pair6g vs noisy channel:
  - hi 24.6 → **11.0**
  - bn 35.0 → 18.6
  - gu 34.4 → 16.2
  - ur 33.8 → 12.5

  The noisy channel beat a full-sentence Transformer (trained on simulated data) on 9/12 languages. The Transformer won only on morphologically rich Malayalam and Tamil. — [ACL Anthology 2020.lrec-1.294](https://aclanthology.org/2020.lrec-1.294.pdf)
- **Al-Badrashiny et al. (CoNLL 2014)**, Egyptian Arabizi → CODA Arabic: a char-level FST generates candidates, CALIMA morphological filtering is applied, then **5-gram Kneser-Ney LM (SRILM) decoding via A\***. The best setup scored **69.4% on an unseen test set vs 63.1%** for the baseline system. On dev, FST-CALIMA-Tokenized-LM-5 reached 77.5% (79.1% normalized) vs 74.1% (74.9%) for FST-Untokenized-LM-5. — [ACL Anthology W14-1604](https://aclanthology.org/W14-1604.pdf)
- **Darwish (ANLP 2014)**, "Arabizi Detection and Conversion to Arabic": CRF word-level identification at **98.5% accuracy**; conversion via transliteration mining + a large Arabic LM at **88.7% conversion accuracy**. He trained character-level LMs with BerkeleyLM and normalized alef/hamza/alef-maqsura (ى→ي) forms. — [ACL Anthology W14-3629](https://aclanthology.org/W14-3629.pdf)
- **KenLM**: `lmplz` "estimates unpruned language models with modified Kneser-Ney smoothing", e.g. `bin/lmplz -o 5 <text >text.arpa`. Python module: `pip install https://github.com/kpu/kenlm/archive/master.zip`. Licence: "Most of the code here is licensed under the **LGPL**", with listed BSD/other exceptions in `util/`. — [KenLM README](https://github.com/kpu/kenlm); [KenLM LICENSE](https://raw.githubusercontent.com/kpu/kenlm/master/LICENSE)

### Inferences
- **Allowed in-domain LM recipe**: train a char n-gram LM with KenLM, writing characters space-separated with `_` for word boundaries, order about 6–10. Optionally add a word 3-gram, both on the **Arabic side of the training split only**. Integrate as:
  - (a) **shallow fusion** in beam search: score = log p_s2s + λ·log p_LM + β·length, with λ around 0.1–0.5 and β tuned on dev;
  - (b) **n-best reranking** with features [s2s log-prob, reverse-model log p(x|y) (noisy channel, Yee et al.), char-LM, word-LM, in-vocabulary rate vs training targets / `cc.arz` vocabulary, length ratio], with weights tuned on dev by grid or coordinate search.
- Because the LM is trained on the same targets as the seq2seq decoder, the gain comes from **longer context and rerank diversity**, not new data. Expect smaller deltas than Dakshina. The noisy-channel reverse model is the more independent signal.
- KenLM `lmplz` can fail on tiny corpora with "discount" estimation errors. The usual workaround is `--discount_fallback`; this is from my own knowledge, not a fetched source.
- The repo already has a Levenshtein-based minimum-Bayes-risk candidate selector (`franco/inference.py`, around line 60). MBR with edit distance directly targets expected CER, so LM/channel scores can be folded into the candidate weights it uses.

### Gaps
- No published CER gain was found specifically for **target-side-only** char LMs in Arabizi or any transliteration setting. Every cited gain used extra monolingual text (Wikipedia, Gigaword, billions of words).
- I could not fetch the Al-Badrashiny ablation isolating the LM's contribution beyond the tokenized vs untokenized comparison.

---

## 4. Classic non-neural baselines worth including in the model comparison, and how they compare with neural models

### Takeaway
Four classic baselines are documented on Egyptian Arabizi:
- **word-level MLE/dictionary lookup**: 70.7% test word accuracy (Shazal 2020);
- **char FST + morphological filter + 5-gram LM**: 69.4% test (Al-Badrashiny 2014);
- **CRF detection + transliteration mining + large LM**: 88.7% conversion (Darwish 2014), on a different dataset and metric so not comparable;
- **pair n-gram WFST**: within about 1 CER point of LSTM/Transformer on single-word transliteration (Dakshina).

Neural char seq2seq wins mainly on **unseen words**. Lookup matches it on seen words, so a hybrid is cheap and strong.

### Cited Findings
- MLE lookup vs char seq2seq on Egyptian Arabizi: 70.7 vs 80.6 test word accuracy. MLE ≈ seq2seq on seen words; seq2seq ≫ MLE on unseen words; MLE's main failure is copying Arabizi through. — [Shazal et al. 2020](https://aclanthology.org/2020.wanlp-1.15.pdf)
- FST + LM pipeline on Egyptian Arabizi: 69.4% vs 63.1% test. — [Al-Badrashiny et al. 2014](https://aclanthology.org/W14-1604.pdf)
- CRF (CRF++, default parameters) for Arabizi/English word identification at 98.5% accuracy, plus LM-based conversion at 88.7%. — [Darwish 2014](https://aclanthology.org/W14-3629.pdf)
- Pair 6-gram WFST vs Transformer vs LSTM, single-word CER (Dakshina, 12 languages): CERs are close, e.g. bn 14.2/13.2/13.9, ta 9.3/9.4/**8.4**, sd **20.5**/22.0/20.6. — [Roark et al. 2020](https://aclanthology.org/2020.lrec-1.294.pdf)
- Phonetisaurus (WFST) 1-best WER 0.51 vs RNN seq2seq 0.53 vs Transformer 0.45 on EN→AR names. — [Merhav & Ash 2018](https://aclanthology.org/C18-1053.pdf)
- Shazal et al. cite Younes et al. (2020), who "redefined the problem as a sequence labeling task using BiLSTM with CRF" for Tunisian Arabizi. — [Shazal et al. 2020](https://aclanthology.org/2020.wanlp-1.15.pdf)

### Inferences
- The cheapest high-value comparison set is **(1) rule-based char mapping + KenLM** (deterministic Franco digit/letter rules such as 2→ء/أ, 3→ع, 5→خ, 7→ح, 8→غ/ق, 9→ق, generating candidates that the LM picks among), **(2) MLE dictionary + seq2seq fallback**, and **(3) BiLSTM vs Transformer char seq2seq**. Systems (1) and (2) also produce n-best candidates for the reranker or ensemble.
- A character SMT system (Moses) is historically relevant but costly to set up. A pair n-gram WFST or a KenLM-scored rule lattice gives the same "classic" comparison point with less effort.
- When reporting the comparison, split dev CER into **seen vs unseen source words**. This is where the documented difference shows.

### Gaps
- I did not fetch May et al. (2014) or any other char-SMT/Moses Arabizi result, so no numbers are given for Moses.
- No source reports CER (only word accuracy/BLEU) for the Egyptian Arabizi systems. Those numbers cannot be compared directly with the course's CER.

---

## 5. How is CER defined exactly (pooled vs mean per sentence), what do common implementations do, and how can the choice change rankings?

### Takeaway
The standard implementations (**jiwer, torchmetrics, HuggingFace `evaluate`**) all compute **corpus-pooled CER**: Σ edits / Σ reference characters. Spaces count as characters, and only leading/trailing whitespace is stripped. A mean of per-sentence CER instead weights short lines heavily. The two can rank systems differently when errors concentrate in short or long lines. The repo's `franco/metrics.py` already reports both.

### Cited Findings
- **torchmetrics** `char_error_rate`: `errors += _edit_distance(list(pred_tokens), list(tgt_tokens))`, `total += len(tgt_tokens)`, returning `errors / total.clamp_min(1)`. The docstring says errors are "summed over all samples" and total is the "Number of characters over all references". — [torchmetrics cer.py](https://github.com/Lightning-AI/torchmetrics/blob/master/src/torchmetrics/functional/text/cer.py)
- **jiwer** `cer`: the default transform is `cer_default = Compose([Strip(), ReduceToListOfListOfChars()])`, so leading/trailing whitespace is stripped and internal spaces are characters. `process.py` accumulates substitutions, deletions, insertions and hits over all sentence pairs, then computes `(S + D + I) / (H + S + D)`, i.e. pooled edits over pooled reference length. — [jiwer transformations.py](https://github.com/jitsi/jiwer/blob/master/src/jiwer/transformations.py); [jiwer process.py](https://github.com/jitsi/jiwer/blob/master/src/jiwer/process.py)
- **HuggingFace `evaluate` CER**: wraps jiwer. With `concatenate_texts=False` (the default) it sums `incorrect = S+D+I` and `total = S+D+H` across pairs and returns `incorrect / total`, which is also pooled. The docs note "CER's output is not always a number between 0 and 1, in particular when there is a high number of insertions". — [HF evaluate cer.py](https://github.com/huggingface/evaluate/blob/main/metrics/cer/cer.py)
- Dakshina defines CER as edit operations divided by the number of reference characters, reported as a percentage. — [Roark et al. 2020](https://aclanthology.org/2020.lrec-1.294.pdf)
- The repo computes `cer_pooled = Σ Levenshtein(hyp, ref) / Σ len(ref)` and `cer_mean = mean(Levenshtein/len(ref))` with rapidfuzz. — `franco/metrics.py` (local file)

### Inferences
- Unless the course states otherwise, assume **pooled CER over raw strings with spaces counted**. Optimise and select checkpoints on pooled CER, but keep watching mean CER as a robustness check.
- Under pooled CER, long lines dominate; under mean CER, a hallucinated insertion on a 3-character line can cost more than 1.0 for that line. The runaway-repetition guard and length penalties matter more under mean CER.
- Whitespace matters in both: an extra or missing space is one edit, and token merge/split errors (Arabic clitic attachment such as و + word, ال + word) are directly penalised.
- Unicode normalisation is an unknown. If the scorer does not normalise NFC/NFKC or tatweel, emit plain NFC with no tatweel or diacritics unless the training targets contain them.

### Gaps
- I could not access the specific Kaggle/course scorer code. Whether it pools, averages, lowercases or normalises Unicode must be confirmed from the competition's metric description.

---

## 6. Kaggle-style tactics: leaderboard probes for orthographic conventions, avoiding public-LB overfitting, ensembling, reproducible inference, T4 inference time

### Takeaway
Use the few pre-deadline submissions as **controlled A/B probes**: change exactly one convention (hamza forms, ة/ه, ى/ي, digits) between two otherwise identical files. Pick conventions by **matching the training targets' frequency** first and treat leaderboard deltas as weak evidence. Repeated adaptive submissions overfit the public holdout (Blum & Hardt's "Ladder" paper), so final selection should rest on dev CER. Ensemble or rerank n-best outputs (MBR over edit distance) rather than picking by leaderboard.

### Cited Findings
- Adaptive re-submission overfits leaderboards: "As participants are allowed to repeatedly evaluate their submissions on the leaderboard, they may begin to overfit to the holdout data". Kaggle-style mitigations include "limiting the bit precision of answers and the rate of re-submission". — [Blum & Hardt 2015, "The Ladder", arXiv:1502.04585](https://arxiv.org/abs/1502.04585)
- Counterpoint: test-set reuse overfits less than worst-case bounds suggest when the submitted models are similar in their predictions. — [Mania et al. 2019, "Model Similarity Mitigates Test Set Overuse", arXiv:1905.12580](https://arxiv.org/abs/1905.12580)
- Orthographic conventions measurably matter in Arabic normalisation. Hamza is the single largest error class (29.8% of gold edits), ahead of Ta Marbuta (4.8%) and Alif Maqsura (0.8%). — [Watson et al. 2018](https://aclanthology.org/D18-1097.pdf)
- Normalising alef/ya in the output changed Egyptian Arabizi accuracy by only 0.1% absolute, and the authors chose *not* to normalise. — [Shazal et al. 2020](https://aclanthology.org/2020.wanlp-1.15.pdf)
- Ensembles of direct models are a strong baseline, but noisy-channel reranking beat them in Yee et al. 2019. — [arXiv:1908.05731](https://arxiv.org/abs/1908.05731)
- Hybrid lookup + seq2seq cut prediction time 7× (1,884 s → 270 s on dev) at a cost of 1.3 accuracy points. — [Shazal et al. 2020](https://aclanthology.org/2020.wanlp-1.15.pdf)

### Inferences
- **Convention probes**: the repo already has `ens_*_plain_alef.csv` and `ens_*_indic_digits.csv` variants, which matches this tactic. Probing works best when each variant toggles one convention and the affected character count is large enough to move the public score beyond noise. Estimate that count first: number of test lines containing أ/إ/آ, or digits.
- **Default convention**: follow the training targets' majority usage per context, for example word-final ة vs ه and ى vs ي. If the training data is mixed, let the model and LM decide rather than applying blanket post-rules.
- **Final pick**: choose the variant that wins on **both** dev and public LB. If they disagree, prefer dev (larger and non-adaptive) unless the public test is known to come from a different distribution.
- **Ensembling for CER**: MBR / consensus selection over a pooled n-best from several checkpoints or seeds, using Levenshtein expected risk, directly optimises edit distance and needs no shared vocabulary. Checkpoint averaging is a cheap complement.
- **Reproducibility under a 24h test window**: a single `predict.py` that loads frozen checkpoints and the KenLM binary, with fixed seeds, deterministic beam settings and pinned package versions. Do a dry run on dev end to end and diff the outputs before the test is released.

### Gaps
- I could not fetch Kaggle's current notebook GPU quota or session limits; the docs page is JavaScript-rendered. Commonly cited values (T4×2/P100, ~30 GPU hours per week, 12-hour sessions) are unverified here.
- I found no measured inference-time benchmark for char seq2seq on a T4.
- No public Kaggle writeup on Arabizi/transliteration CER competitions was found in this session.

---

## 7. Simple demo options (Gradio / Streamlit / HuggingFace Spaces) for a seq2seq model

### Takeaway
The lowest-risk demo is a **local Gradio app launched with `share=True`**, whose public link lasts 1 week. Hosting on HuggingFace Spaces has changed: Gradio and Docker Spaces now **require a paid plan to create**, except that free accounts can host up to 2 Gradio Spaces on ZeroGPU. CPU Basic (2 vCPU, 16 GB) is otherwise free of hourly cost, and a char seq2seq model easily fits on CPU.

### Cited Findings
- Gradio share links "usually look like `https://07ff8706ab.gradio.live`". The Gradio servers are only a proxy and do not store data. "**Share links expire after 1 week**." You can self-host the share server (`huggingface/frp`) to avoid the limit. — [Gradio key-features guide](https://github.com/gradio-app/gradio/blob/main/guides/01_getting-started/02_key-features.md)
- HuggingFace Spaces:
  - SDK options are Gradio, Docker and static HTML.
  - "Static Spaces are free for everyone. Gradio and Docker Spaces run on compute and require a paid plan to create… Free personal accounts in good standing can still host up to 2 Gradio Spaces running on ZeroGPU."
  - Default hardware: "16GB RAM, 2 CPU cores and 50GB of (not persistent) disk".
  - Hardware prices: CPU Basic 2 vCPU / 16 GB is FREE; T4-small is $0.40/h; T4-medium is $0.60/h.
  - Free-hardware Spaces are suspended after an extended idle period, e.g. two days.

  — [HF Spaces overview](https://huggingface.co/docs/hub/spaces-overview); [HF Spaces GPU docs](https://huggingface.co/docs/hub/spaces-gpus)

### Inferences
- Recommended demo: a `gr.Interface` taking a text input and returning the Arabic output, with checkboxes for beam size and LM fusion and an "n-best" table. Running on CPU in the same environment as `predict.py` guarantees the demo uses the graded pipeline. For the defence, either share the 1-week Gradio link or run it live locally.
- If a permanent URL is needed and no paid HF plan is available, the options are a ZeroGPU Gradio Space (one of the 2 free) or Streamlit Community Cloud. I did not verify the latter's current terms in this session.

### Gaps
- Streamlit Community Cloud's current free-tier limits were not fetched.
- Whether ZeroGPU Spaces work with a custom PyTorch char seq2seq (they are designed around `@spaces.GPU` decorated functions) was not verified.
