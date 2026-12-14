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

- **Best** mode is the competition system: two character-level Conformer encoder-decoders (127.4M parameters each,
  same recipe, different seeds) ensembled with beam 4 and minimum-Bayes-risk reranking, with Latin output letters
  banned so English words come out in Arabic letters.
- **Fast** mode uses one Conformer with greedy decoding.

Trained from scratch on the course's `dataset.csv` (542,947 records). No pretrained models or external data.
Held-out CER: 6.00% over all test-shaped records, 3.11% on records whose Arabic reference matches the input
(the rest contain reference text that is missing from the Franco input).
