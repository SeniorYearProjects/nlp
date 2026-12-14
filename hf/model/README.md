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

# Franco (Arabizi) to Egyptian Arabic: character Conformer ensemble

Character-level encoder-decoders that convert Egyptian Arabizi (Latin letters and digits, `ana 3ayez a2ol`) into
Egyptian Arabic script (`أنا عايز أقول`), keeping the dialect. Built for the Cairo University CMP 4019 NLP course
competition (Fall 2026), trained from scratch on the course dataset only.

## Final system: two Conformers

| File | Model | Parameters |
|---|---|---|
| `conformer_v2/conformer_v2_fp16.pt` | Conformer, 12 encoder + 4 decoder layers, width 768, float16 copy | 127.4M |
| `conformer_seed2/best.pt` | same recipe, second seed (float32) | 127.4M |
| `conformer_v2/vocab.json` | shared character vocabulary for both Conformers (753 symbols) | |

Decoding: the two models' log-probabilities averaged, beam 4, length normalization 0.6, minimum-Bayes-risk reranking
over the beam, Latin letters banned at every step, sentences of a line packed up to 512 characters.

## Results (held-out split, 1,835 test-shaped records, never used for any decision)

| Metric | Two Conformers (final) | Four Transformers (previous) |
|---|---|---|
| CER (pooled) | **6.00%** | 6.40% |
| CER on records whose Arabic reference matches the input | **3.11%** | 3.47% |
| WER | **10.72%** | 11.79% |

About half of the remaining error comes from 5.4% of records whose Arabic reference contains text (titles,
paragraphs) that is missing from the Franco input.

## Usage

```python
from franco.inference import Transliterator
from franco.models import load_model
from franco.vocab import CharVocab

files = ["conformer_v2/conformer_v2_fp16.pt", "conformer_seed2/best.pt"]
models = [load_model(f, "cuda")[0] for f in files]
t = Transliterator(models, CharVocab.load("conformer_v2/vocab.json"), device="cuda", beam=4, alpha=0.6, mbr=True,
                   max_len=512, pack_lines=True, arabic_only=True)
arabic = str.maketrans("0123456789,?;%", "٠١٢٣٤٥٦٧٨٩،؟؛٪")
print(t.records(["ezayak ya basha? 3amel eh el naharda? 3andi 25%"])[0].translate(arabic))
# إزيك يا باشا؟ عامل إيه النهاردة؟ عندي ٢٥٪
```

The last step writes digits and `,` `?` `;` `%` in their Arabic forms, as the competition's test answers do (5.91% CER
on the held-out split against answers written that way). From the GitHub repository, the same system runs on a CSV
with `python -m scripts.predict` (see its README, "Quick start").

Each `.pt` holds `{"kind", "config", "state"}` for `franco.models.load_model`. The `franco/` package needed to load
and decode the models is included in this repository.

## Previous system: four Transformers

`transformer_big_ft.pt` (12 + 4 layers, width 768, 123.3M, weight 2), `transformer_big2_ft.pt` (second seed, weight
2), `transformer_e8d4_ft2.pt` (8 + 4, width 512, 42.3M, weight 1) and `transformer_base_ft.pt` (6 + 6, width 512,
44.4M, weight 1), with `vocab.json` (550 symbols); pass `weights=[2, 2, 1, 1]` and leave out `max_len` and
`pack_lines`.
