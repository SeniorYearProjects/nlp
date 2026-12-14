# Discussion cheat sheet

**One sentence:** we convert Franco (`ana 3ayez a2ol`) into Egyptian Arabic script (`أنا عايز أقول`) with four
character-level Transformers trained from scratch on the course data and averaged together.

## Numbers to remember

| What | Number |
|---|---|
| Final CER on our held-out split (never used for any decision) | **6.40%** |
| Same, on the records whose Arabic matches the Franco | **3.42%** (about 1 wrong character in 30) |
| Records whose Arabic has extra text the Franco does not have | 5.4%, and they cause **53%** of all errors |
| Simplest working baseline (rules + word dictionary) | 14.31% CER on dev |
| Another team's published model, on the 113 passages we can compare on | they report 3.78%, we get 3.77% |
| Data | 542,947 records, about 10 million sentence pairs |

## The pipeline in six steps

1. **Look at the data** (EDA): find every kind of special case, count it, decide a rule (report Section 3.5).
2. **Clean:** pair lines and sentences; leave out records whose lines do not match (11.3%), pairs with Arabic in the
   Franco or English in the Arabic, and pairs where the Arabic was rewritten in formal Arabic.
3. **Represent:** one character vocabulary for both scripts. Characters beat words because Franco has no fixed spelling.
4. **Train:** BiLSTM, then Transformers (6+6, 8+4, big 12+4), then fine-tune on test-shaped pairs.
5. **Decode:** beam search 4, average the four models, ban Latin letters, MBR picks the safest of the beam's answers.
6. **Submit** on Kaggle (`reports/test_day_checklist.md`).

## Likely questions

**What did the EDA find, and how does it connect to the MI course?** A human transliterator decides each odd case by
judgment. Our model is an agent that follows rules: some we set (what goes into training, Latin letters banned in the
output), the rest it learns from the data. So we found 17 kinds of special case, measured each, and gave each one
rule: keep, normalize, or leave out. Example: numbers written as words (`4 ayam` to `أربعة أيام`) are 1.0% of the data,
so we add no rule and the model writes digits like the majority does.

**Why is the CER 6.4% if the model is at 3.4%?** In 5.4% of records the person who wrote the Franco skipped a title or
a paragraph, but the Arabic reference has it. No system can write text that is not in its input. Example: record
488554 has 1.0% CER on the part it was given and 30% on the full reference.

**You threw away 11.3% of the data?** Only for training, and only the records whose lines do not match. If we trained on
them, the model would learn to invent text. They are still in our evaluation, so our numbers are honest.

**Why characters and not words or word pieces?** Franco spelling is free (`3ayez`, `3ayz`, `3aiz`), so most word forms
are rare. The word dictionary got 14.31%; character models reach 8.66% on the same dev. We also tried word-piece
(SentencePiece, 8,000 pieces) decoders: 6.81% alone, and no gain when combined with the character models.

**What about English words?** The task says transliterate, not translate. We removed training pairs that keep Latin
letters in the Arabic and banned Latin letters at every decoding step, so `el meeting` becomes `الميتنج`.

**Why an ensemble, and what is MBR?** Four models of different sizes and seeds make different mistakes; averaging
their probabilities fixes some. MBR (minimum Bayes risk) takes the beam's candidate answers and picks the one most
similar to all the others, which targets the character error rate directly.

**How do you know you did not overfit the dev set?** We kept a separate held-out split and scored it only at the end.
It ranks the systems in the same order as dev.

**Pretrained models or extra data?** None. Everything is trained from scratch on `dataset.csv`.

**What did not work?** Beam 8 (worse than 4), right-to-left reranking, word-piece models, rewriting hamza or digits
after decoding (all worse), adding the BiLSTM to the ensemble.

**What would you do with more time?** Only better data would help much: about half the error is missing text in the
references, and much of the rest is hamza and similar spelling where the references disagree with themselves.

**Can we see it working?** The Hugging Face demo (link in the report, private until the competition ends), or
`python -m scripts.demo --checkpoint final/transformer_big_ft.pt --vocab final/vocab.json`.
