import os
import time

import gradio as gr
import torch

from franco.inference import Transliterator
from franco.models import load_model
from franco.vocab import CharVocab

try:
    import spaces
except ImportError:
    spaces = None

ZERO_GPU = spaces is not None and os.environ.get("SPACES_ZERO_GPU") is not None
DEVICE = "cuda" if ZERO_GPU or torch.cuda.is_available() else "cpu"
MAX_CHARS = 3000

ENSEMBLE = [("models/transformer_big_ft.pt", 2.0), ("models/transformer_big2_ft.pt", 2.0),
            ("models/transformer_e8d4_ft2.pt", 1.0), ("models/transformer_base_ft.pt", 1.0)]
VOCAB = CharVocab.load("models/vocab.json")
MODELS = [load_model(path, "cpu")[0].to(DEVICE) for path, _ in ENSEMBLE]
WEIGHTS = [w for _, w in ENSEMBLE]

BEST = "Best: 4-model ensemble, beam 4 + MBR (the competition system)"
FAST = "Fast: big model only, greedy"

EXAMPLES = [
    ["ezayak ya basha? 3amel eh el naharda?", BEST],
    ["ana 3ayez a2ol en el mashro3 da gamed gedan, w el natayeg kanet a7san mn ma kont mestanni.", BEST],
    ["Ana 3ayz el book da, momken teb3atholi 3ala el WhatsApp?", BEST],
    ["el 7ayah fe masr sa3ba shwaya bas el nas tayebeen.\nmesh 3aref a2olak eh bgad!", FAST],
]


def _decode(text: str, mode: str) -> str:
    if mode == BEST:
        t = Transliterator(MODELS, VOCAB, device=DEVICE, beam=4, alpha=0.6, weights=WEIGHTS, mbr=True,
                           arabic_only=True)
    else:
        t = Transliterator(MODELS[:1], VOCAB, device=DEVICE, beam=1, arabic_only=True)
    with torch.inference_mode():
        return t.records([text])[0]


if ZERO_GPU:
    _decode = spaces.GPU(duration=60)(_decode)


def transliterate(text: str, mode: str) -> tuple[str, str]:
    text = (text or "")[:MAX_CHARS]
    if not text.strip():
        return "", ""
    start = time.time()
    output = _decode(text, mode)
    return output, f"{time.time() - start:.1f} s on {'GPU' if DEVICE == 'cuda' else 'CPU'}"


with gr.Blocks(title="Franco to Egyptian Arabic") as demo:
    gr.Markdown("# Franco (Arabizi) to Egyptian Arabic\n"
                "Character-level Transformers trained from scratch on the course dataset (Cairo University, "
                "CMP 4019 NLP, Fall 2026). English words are transliterated into Arabic letters, not translated. "
                f"Input is cut at {MAX_CHARS} characters.")
    with gr.Row():
        source = gr.Textbox(lines=8, label="Franco (Arabizi)")
        target = gr.Textbox(lines=8, label="Egyptian Arabic", rtl=True)
    mode = gr.Radio([BEST, FAST], value=BEST if DEVICE == "cuda" else FAST, label="System")
    timing = gr.Textbox(label="Time", max_lines=1)
    gr.Button("Transliterate", variant="primary").click(transliterate, [source, mode], [target, timing])
    gr.Examples(EXAMPLES, [source, mode])

demo.queue(max_size=16).launch()
