import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (label, metrics file, step offset): fine-tuned runs start from the step of the checkpoint they were initialized from.
MODELS = [
    ("BiLSTM", "lstm_base_metrics.jsonl", 0),
    ("Transformer 6+6", "transformer_base_metrics.jsonl", 0),
    ("Transformer 8+4", "transformer_e8d4_metrics.jsonl", 0),
    ("6+6 fine-tuned on filtered data", "transformer_base_clean_metrics.jsonl", 60_000),
    ("8+4 fine-tuned on filtered data", "transformer_e8d4_clean_metrics.jsonl", 67_500),
    ("Big 12+4 (EMA weights)", "transformer_big_metrics.jsonl", 0),
]
FEATURES = [
    ("one-hot", "features_lstm_onehot_metrics.jsonl"),
    ("char embedding", "features_lstm_embed_metrics.jsonl"),
    ("char + n-gram", "features_lstm_ngram_metrics.jsonl"),
    ("char + word", "features_lstm_charword_metrics.jsonl"),
]


def read(path: str) -> list[dict]:
    with open(path) as fh:
        rows = [json.loads(line) for line in fh if "dev_loss" in line]
    unique = {row["step"]: row for row in rows}
    return [unique[step] for step in sorted(unique)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot dev curves from the metrics.jsonl files of the training runs.")
    parser.add_argument("--curves", required=True, help="directory with <run>_metrics.jsonl files")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    fig, (ax_loss, ax_cer) = plt.subplots(1, 2, figsize=(12, 4.2))
    for label, name, offset in MODELS:
        rows = read(os.path.join(args.curves, name))
        steps = [(row["step"] + offset) / 1000 for row in rows]
        ax_loss.plot(steps, [row["dev_loss"] for row in rows], label=label)
        ax_cer.plot(steps, [100 * row["dev_cer"] for row in rows], label=label)
    ax_loss.set(xlabel="training step (thousands)", ylabel="dev loss (nats per character)", ylim=(0.135, 0.26))
    ax_cer.set(xlabel="training step (thousands)", ylabel="dev segment CER, greedy (%)", ylim=(5.5, 10.5))
    for ax in (ax_loss, ax_cer):
        ax.grid(alpha=0.3)
    ax_cer.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "training_curves.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4))
    for label, name in FEATURES:
        rows = read(os.path.join(args.curves, name))
        ax.plot([row["step"] / 1000 for row in rows], [100 * row["dev_cer"] for row in rows], marker="o", label=label)
    ax.set(xlabel="training step (thousands)", ylabel="dev segment CER, greedy (%)",
           title="BiLSTM encoder input features (1M training segments)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "feature_curves.png"), dpi=150)


if __name__ == "__main__":
    main()
