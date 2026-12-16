# Discussion cheat sheet

**In 30 seconds.** We turn Franco (`ana 3ayez a2ol`) into Egyptian Arabic script (`أنا عايز أقول`). Our model is a
character-level encoder-decoder: it reads the Franco text letter by letter and writes the Arabic letter by letter.
Everything is trained from scratch on the course's `dataset.csv`, with no pretrained models and no outside data. The
final system is three strong models that vote: at every step they average their guesses for the next Arabic letter.

## Key numbers

| What | Number |
|---|---|
| Final system: CER on our 1,394 held-out records (never trained on) | **2.1365%**, about 1 wrong character in 47 |
| Public Kaggle score (CER, lower is better) | **0.01689**, second on the public leaderboard (first: 0.01635) |
| Best single model (1,280-wide Conformer with QK-norm) | **2.2505%** |
| The three final models | Conformer 1,280 wide (about 363M parameters); E-Branchformers 1,024 and 1,280 wide (about 303M and 477M) |
| Earlier systems: six-model ensemble; two Conformers (stage 3) | 2.2172%, Kaggle 0.01728; 2.4185%, Kaggle 0.01817 |
| Baseline: rules + word dictionary | 14.31% CER on all dev records (our stage 1 character models: 8.66%) |
| Data | 542,947 records; 4.29M training segments after cleaning |

## The pipeline, step by step

1. **Characters, not words.** Franco has no fixed spelling (`3ayez`, `3ayz` and `3aiz` are all `عايز`), so many word
   forms are rare or never seen in training. A model that reads letters handles any spelling and uses the whole
   sentence as context. A word dictionary got 14.31% CER on dev; character models already got 8.66% in stage 1.
2. **Data cleaning.** Pair Franco and Arabic line by line, and leave out records whose lines do not match (their Arabic
   has text the Franco never had). Drop pairs with Arabic letters in the Franco or Latin letters in the Arabic, and
   pairs whose Arabic is a translation or a formal (MSA) rewrite, found by comparing consonant skeletons. Pack
   consecutive sentences up to 512 characters so the model sees more context.
3. **Encoder-decoder with attention.** The encoder turns each Franco character into a vector that knows its context.
   The decoder writes one Arabic character at a time and uses attention to look at the input characters it needs.
4. **Conformer** = attention (each character can look at the whole sentence) + a small local convolution (each
   character looks closely at its neighbours, useful for letter groups like `sh`, `kh` and `3'`).
5. **E-Branchformer** = attention and convolution as two branches side by side, merged in every layer. In training, an
   extra CTC loss helps the encoder line up input and output characters.
6. **QK-norm** (normalising the attention queries and keys) made the widest Conformer (1,280) train stably; without it,
   its training diverged twice.
7. **Two-phase training.** Phase 1 on all cleaned pairs. Phase 2 removes the 5% of pairs with the highest loss (the
   pairs most likely to be noise) and continues with a smaller learning rate and no label smoothing.
8. **Ensemble + beam search + MBR.** The three models average their next-letter probabilities inside one beam search
   that keeps the 4 best partial outputs, with Latin letters banned. MBR then picks, from the final 4, the output that
   agrees most with the others.
9. **Output conventions.** Digits become `٠` to `٩`; `,` becomes `،`, `?` becomes `؟`, `;` becomes `؛` and `%` becomes
   `٪`, as in the test answers. Quotes stay `"`.

<div style="break-before: page"></div>

## Likely TA questions

**Why no pretrained model (AraBERT, mT5, ...)?** Not allowed by the course rules, and the TA confirmed it. Every model
is trained from scratch on `dataset.csv`, with no outside data.

**Why an ensemble, and why these three?** Different models make different mistakes, and averaging cancels some of
them: best single model 2.2505%, the three together 2.1365%. But only strong models help: adding any weaker fourth
model made it worse (for example 2.1516% with another 1,024-wide Conformer), and so did unequal weights. The three
strongest models with equal weights won.

**How did you avoid overfitting?** The held-out records were never trained on (the split is by record ID). We checked
for copies: no held-out or Kaggle test record appears whole in the training data. And the held-out ranking matched
Kaggle: every system with a lower held-out CER also got a lower public score.

**Why is Kaggle (0.01689) lower than held-out (2.1365%)?** They are different records. Only differences within one set
are comparable, and both sets rank our systems in the same order.

**Where do the remaining errors come from?** Mostly spellings the references themselves are inconsistent about: hamza
on alef (`أ` or `إ` against `ا`), final `ي` against `ى` (ya against alef maqsura), `ة` against `ه` (ta marbuta against
ha), and tanween (`ً`). Rewriting these after decoding made CER worse, because the references follow no single rule.

**Why `٢٠٢١` and `٪` when the training data mostly writes `2021` and `%`?** The TA said the numbers in the test answers
are Arabic, and Kaggle probes showed the same for punctuation: `٪` improved our score from 0.01693 to 0.01689. We
convert after decoding, one character for one, so no retraining is needed. Arabic quotes `« »` made the score much
worse (0.01802), so quotes stay `"`.

**What about English words?** The task says transliterate, not translate. Latin letters are banned in the output and
pairs with Latin letters in the Arabic were removed from training, so `el meeting` becomes `الميتنج`.

**Why beam search and MBR?** Greedy decoding takes the single best letter each time, and on 5 held-out records it got
stuck repeating a letter; beam search keeps 4 candidates and removed those loops. MBR (minimum Bayes risk) picks the
candidate with the smallest expected edit distance to the others, which targets CER directly.

**Where are the 3 feature representations and 2+ models the project PDF asks for?** Report Section 4: one-hot
characters, learned character embeddings, character + n-gram and character + word embeddings on the same BiLSTM, plus
character level against word level. Section 5: rule baselines, a BiLSTM with attention and Transformers; later
Conformers and E-Branchformers (Sections 10 and 11).

**What did not work?** Beam 8, checkpoint averaging, right-to-left reranking, word-piece outputs, CTC rescoring, word
voting, rewriting hamza and other spellings after decoding, and adding weaker models to the ensemble.

**What happened to the first cloud machines?** A safety timer shut down the 8-GPU H100 machines and their disks were
deleted, with most checkpoints. We rebuilt on 8-GPU B300 machines with identical data and trained the larger models
that form the final system. Its three checkpoints are saved on the team Google Drive (`Franco NLP Model/checkpoints/`).

**Can we see it working?** `python -m scripts.demo --checkpoint ...` serves a web page for any checkpoints; the
Hugging Face demo (link in the report, private until the competition ends) runs the two stage 3 Conformers.
