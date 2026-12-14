---
title: Franco to Egyptian Arabic
emoji: 🔤
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: mit
short_description: Arabizi (Franco) to Egyptian Arabic script transliteration
---

# Franco (Arabizi) to Egyptian Arabic

Converts Egyptian Arabizi (`ana 3ayez a2ol`) into Egyptian Arabic script (`أنا عايز أقول`) while keeping the dialect.

- **Best** mode is the competition system: four character-level Transformer encoder-decoders (two of 123M parameters,
  two of about 43M) fine-tuned on test-shaped pairs, ensembled with weights 2:2:1:1, beam 4, minimum-Bayes-risk
  reranking, and Latin output letters banned so English words come out in Arabic letters.
- **Fast** mode uses only the big model with greedy decoding.

Trained from scratch on the course's `dataset.csv` (542,947 records). No pretrained models or external data.
Held-out CER: 6.40% over all test-shaped records, 3.42% on records whose Arabic reference matches the input
(the rest contain reference text that is missing from the Franco input).
