import argparse
import time

import gradio as gr
import torch

from franco.inference import Transliterator
from franco.models import load_model
from franco.vocab import CharVocab

EXAMPLES = [
    "ezayak ya basha? 3amel eh el naharda?",
    "ana 3ayez a2ol en el mashro3 da gamed gedan, w el natayeg kanet a7san mn ma kont mestanni.",
    "el 7ayah fe masr sa3ba shwaya bas el nas tayebeen.\nmesh 3aref a2olak eh bgad!",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Web demo: Franco (Arabizi) to Egyptian Arabic.")
    parser.add_argument("--checkpoint", nargs="+", required=True, help="several checkpoints are decoded as an ensemble")
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--share", action="store_true", help="also serve on a public gradio.live link (needed on Colab)")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = [load_model(path, device)[0] for path in args.checkpoint]
    vocab = CharVocab.load(args.vocab)

    def transliterate(text: str, beam: float) -> tuple[str, str]:
        start = time.time()
        transliterator = Transliterator(models, vocab, device=device, beam=int(beam), alpha=0.6, mbr=True,
                                        arabic_only=True)
        output = transliterator.records([text])[0]
        return output, f"{time.time() - start:.2f} s on {device} | {len(models)} model(s) | beam {int(beam)}"

    gr.Interface(
        fn=transliterate,
        inputs=[gr.Textbox(lines=6, label="Franco (Arabizi)"), gr.Slider(1, 8, value=4, step=1, label="Beam size")],
        outputs=[gr.Textbox(lines=6, label="Egyptian Arabic", rtl=True), gr.Textbox(label="Decoding")],
        examples=[[text, 4] for text in EXAMPLES],
        title="Franco to Egyptian Arabic",
        description="Character-level Transformer ensemble trained from scratch on the course dataset.",
    ).launch(share=args.share)


if __name__ == "__main__":
    main()
