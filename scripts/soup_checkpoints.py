import argparse
import os

import torch


def main() -> None:
    parser = argparse.ArgumentParser(description="Average weights of several checkpoints with identical architecture (model soup).")
    parser.add_argument("--checkpoints", nargs="+", required=True, help="checkpoint paths to average")
    parser.add_argument("--weights", type=float, nargs="+", help="optional averaging weights (default: uniform)")
    parser.add_argument("--out", required=True, help="output checkpoint path")
    args = parser.parse_args()

    if args.weights is not None and len(args.weights) != len(args.checkpoints):
        raise ValueError(f"{len(args.weights)} weights for {len(args.checkpoints)} checkpoints")
    raw_weights = args.weights or [1.0] * len(args.checkpoints)
    total_w = sum(raw_weights)
    norm_weights = [w / total_w for w in raw_weights]

    kind = None
    config = None
    steps = []
    acc: dict[str, torch.Tensor] | None = None
    dtypes: dict[str, torch.dtype] = {}

    for path, w in zip(args.checkpoints, norm_weights):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if kind is None:
            kind, config = ckpt["kind"], ckpt["config"]
            acc = {}
            for k, v in ckpt["state"].items():
                dtypes[k] = v.dtype
                acc[k] = v.float() * w if v.is_floating_point() else v.clone()
        else:
            if ckpt["kind"] != kind or ckpt["config"] != config:
                raise ValueError(f"architecture mismatch in {path}: {ckpt['kind']} {ckpt['config']} vs {kind} {config}")
            for k, v in ckpt["state"].items():
                if v.is_floating_point():
                    acc[k].add_(v.float(), alpha=w)
        steps.append(ckpt.get("step"))

    assert acc is not None
    state = {k: (v.to(dtypes[k]) if v.is_floating_point() else v) for k, v in acc.items()}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = f"{args.out}.tmp"
    payload = {"kind": kind, "config": config, "state": state, "steps": steps, "soup_sources": list(args.checkpoints)}
    if args.weights is not None:
        payload["soup_weights"] = norm_weights
    torch.save(payload, tmp)
    os.replace(tmp, args.out)
    print(f"wrote checkpoint soup from {len(args.checkpoints)} checkpoints -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
