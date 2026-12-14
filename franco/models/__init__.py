import os

import torch

from franco.models.conformer import ConformerSeq2Seq
from franco.models.lstm import LSTMSeq2Seq
from franco.models.transformer import TransformerSeq2Seq

MODELS = {"transformer": TransformerSeq2Seq, "conformer": ConformerSeq2Seq, "lstm": LSTMSeq2Seq}


def build_model(kind: str, **config) -> torch.nn.Module:
    return MODELS[kind](**config)


def save_checkpoint(path: str, model: torch.nn.Module, kind: str, **extra) -> None:
    tmp = f"{path}.tmp"
    torch.save({"kind": kind, "config": model.config, "state": model.state_dict(), **extra}, tmp)
    os.replace(tmp, path)


def load_model(path: str, device: str = "cuda") -> tuple[torch.nn.Module, dict]:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = MODELS[checkpoint["kind"]](**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["state"])
    return model, checkpoint
