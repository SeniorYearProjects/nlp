---
language:
- ar
- arz
license: mit
tags:
- transliteration
- arabizi
- franco-arabic
- egyptian-arabic
- seq2seq
- character-level
pipeline_tag: text2text-generation
---

# Franco (Arabizi) to Egyptian Arabic: character Transformer ensemble

Four character-level Transformer encoder-decoders that convert Egyptian Arabizi (Latin letters and digits,
`ana 3ayez a2ol`) into Egyptian Arabic script (`أنا عايز أقول`), keeping the dialect. Built for the Cairo University
CMP 4019 NLP course competition (Fall 2026), trained from scratch on the course dataset only.

| File | Model | Parameters | Ensemble weight |
|---|---|---|---|
| `transformer_big_ft.pt` | 12 encoder + 4 decoder layers, width 768 | 123.3M | 2 |
| `transformer_big2_ft.pt` | same, second seed | 123.3M | 2 |
| `transformer_e8d4_ft2.pt` | 8 + 4 layers, width 512 | 42.3M | 1 |
| `transformer_base_ft.pt` | 6 + 6 layers, width 512 | 44.4M | 1 |
| `vocab.json` | shared character vocabulary (550 symbols) | | |

Each `.pt` holds `{"kind", "config", "state"}` for `franco.models.load_model`. Decoding: beam 4, length
normalization 0.6, minimum-Bayes-risk reranking over the beam, Latin letters banned at every step.

## Results (held-out split, 1,835 test-shaped records, never used for any decision)

| Metric | Value |
|---|---|
| CER (pooled) | 6.40% |
| CER on records whose Arabic reference matches the input | 3.42% |
| CER (mean per record) | 4.56% |
| WER | 11.79% |

About half of the remaining error comes from 5.4% of records whose Arabic reference contains text (titles,
paragraphs) that is missing from the Franco input.

## Usage

```python
from franco.inference import Transliterator
from franco.models import load_model
from franco.vocab import CharVocab

files = ["transformer_big_ft.pt", "transformer_big2_ft.pt", "transformer_e8d4_ft2.pt", "transformer_base_ft.pt"]
models = [load_model(f, "cuda")[0] for f in files]
t = Transliterator(models, CharVocab.load("vocab.json"), device="cuda", beam=4, alpha=0.6,
                   weights=[2, 2, 1, 1], mbr=True, arabic_only=True)
print(t.records(["ezayak ya basha? 3amel eh el naharda?"])[0])
```

The `franco/` package needed to load and decode the models is included in this repository.
