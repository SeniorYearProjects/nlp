# Discussion cheat sheet

**One sentence:** we convert Franco (`ana 3ayez a2ol`) into Egyptian Arabic script (`أنا عايز أقول`) with two
character-level Conformers trained from scratch on the course data and averaged together.

## Numbers to remember

| What | Number |
|---|---|
| Final CER on our held-out split (never used for any decision) | **6.00%** |
| Same, on the records whose Arabic matches the Franco | **3.11%** (about 1 wrong character in 32) |
| Our previous system (four Transformers), same two numbers | 6.40% and 3.47% |
| Records whose Arabic has extra text the Franco does not have | 5.4%, and they cause about **half** of all errors |
| Simplest working baseline (rules + word dictionary) | 14.31% CER on dev |
| Held-out records duplicated in training | 0 (overlap explains at most 0.05 CER points) |
| Data | 542,947 records |

## The pipeline in seven steps

1. **Look at the data** (EDA): find every kind of special case, count it, decide a rule (report Section 3.5).
2. **Clean:** pair lines and sentences; leave out records whose lines do not match (11.3%), pairs with Arabic in the
   Franco or English in the Arabic, and pairs where the Arabic was rewritten in formal Arabic.
3. **Represent:** one character vocabulary for both scripts. Characters beat words because Franco has no fixed spelling.
4. **Stages 1 and 2:** BiLSTM, then Transformers, fine-tuned on test-shaped pairs (6.40%).
5. **Stage 3:** a Conformer: a Transformer with a small convolution in the encoder and relative positions, trained on
   whole lines (up to 512 characters) and stricter cleaning. Then a second copy with another seed.
6. **Decode:** beam search 4, average the two models, ban Latin letters, MBR picks the safest of the beam's answers.
7. **Submit** on Kaggle (`reports/test_day_checklist.md`).

## Likely questions

**What did the EDA find, and how does it connect to the MI course?** A human transliterator decides each odd case by
judgment. Our model is an agent that follows rules: some we set (what goes into training, Latin letters banned in the
output), the rest it learns from the data. So we found 17 kinds of special case, measured each, and gave each one
rule: keep, normalize, or leave out. Example: numbers written as words (`4 ayam` to `أربعة أيام`) are 1.0% of the data,
so we add no rule and the model writes digits like the majority does.

**Why is the CER 6.0% if the model is at 3.1%?** In 5.4% of records the person who wrote the Franco skipped a title or
a paragraph, but the Arabic reference has it. No system can write text that is not in its input. Example: record
488554 has 1.0% CER on the part it was given and 30% on the full reference.

**What is a Conformer, and why is it better?** It is a Transformer whose encoder layers also have a small convolution,
so each character directly sees its neighbours, and whose attention uses relative positions (RoPE). We also fed it
whole lines instead of single sentences, so it has more context to choose between spellings. One Conformer (127M
parameters) beat our four Transformers together (333M).

**Why two Conformers?** Same recipe, different random seeds: they make different mistakes, and averaging fixes some.
Alone each is at 6.15% (greedy); together with beam search 6.00%.

**Why beam search and not greedy?** Greedy picks the single best next character. On 5 held-out records it got stuck
repeating one letter hundreds of times. Beam search keeps 4 candidates and removes all five loops.

**Is there leakage?** The split is by record ID, so no record is in two splits. The dataset is not de-duplicated, so
we checked: no held-out record is also in training, only 0.12% of held-out lines appear in training, and removing the
records with any overlap changes the CER by at most 0.05 points.

**You threw away 11.3% of the data?** Only for training, and only the records whose lines do not match. If we trained on
them, the model would learn to invent text. They are still in our evaluation, so our numbers are honest.

**Why characters and not words or word pieces?** Franco spelling is free (`3ayez`, `3ayz`, `3aiz`), so most word forms
are rare. The word dictionary got 14.31%; character models reach 8.66% on the same dev. We also tried word-piece
(SentencePiece, 8,000 pieces) decoders: 6.81% alone, and no gain when combined with the character models.

**Why are your numbers written as `٢٠٢١` and not `2021`?** The TA confirmed every number in the test answers uses
Arabic digits. The data mostly uses `2021`, so the model writes that, and we swap each digit for its Arabic twin after
decoding (one-to-one, no retraining). Against answers written that way, the swap takes us from 6.52% to 5.91%.
We do the same for `,` `?` `;` `%` (to `،` `؟` `؛` `٪`), which barely matters: the model already writes those 99% of
the time.

**What about English words?** The task says transliterate, not translate. We removed training pairs that keep Latin
letters in the Arabic and banned Latin letters at every decoding step, so `el meeting` becomes `الميتنج`.

**What is MBR?** MBR (minimum Bayes risk) takes the beam's candidate answers and picks the one most similar to all the
others, which targets the character error rate directly.

**How do you know you did not overfit the dev set?** We kept a separate held-out split and scored it only after
choosing on dev. It ranks the systems in the same order as dev.

**Pretrained models or extra data?** None. Everything is trained from scratch on `dataset.csv`.

**What did not work?** Beam 8 (no better than 4), averaging checkpoints ("soups"), right-to-left reranking, word-piece
models, rewriting hamza or digits after decoding (all worse), adding the BiLSTM to the ensemble.

**What would you do with more time?** More Conformer seeds would help a little. Beyond that only better data would
help much: about half the error is missing text in the references, and much of the rest is hamza and similar
spelling where the references disagree with themselves.

**Can we see it working?** The Hugging Face demo (link in the report, private until the competition ends).
