import argparse
import glob
import os

from huggingface_hub import CommitOperationAdd, HfApi

FINAL = ["transformer_big_ft.pt", "transformer_big2_ft.pt", "transformer_e8d4_ft2.pt", "transformer_base_ft.pt",
         "vocab.json"]


def package_files() -> list[tuple[str, str]]:
    return [(path, path) for path in sorted(glob.glob("franco/**/*.py", recursive=True))]


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload the final ensemble as a model repo and a Gradio demo Space.")
    parser.add_argument("--model-repo", required=True, help="e.g. user/franco-egyptian-arabic")
    parser.add_argument("--space-repo", required=True, help="e.g. user/franco-egyptian-arabic-demo")
    parser.add_argument("--final-dir", default="final")
    parser.add_argument("--space-dir", help="weights for the Space if different, e.g. float16 copies (Spaces hold 1 GB)")
    parser.add_argument("--public", action="store_true", help="default: both repos private")
    parser.add_argument("--hardware", default="zero-a10g",
                        help="Space hardware; free accounts can only create Gradio Spaces on ZeroGPU")
    parser.add_argument("--skip-model", action="store_true")
    args = parser.parse_args()

    api = HfApi()
    weights = [(os.path.join(args.final_dir, name), name) for name in FINAL]

    if not args.skip_model:
        api.create_repo(args.model_repo, private=not args.public, exist_ok=True)
        ops = [CommitOperationAdd(dst, src) for src, dst in weights + [("hf/model/README.md", "README.md")]]
        ops += [CommitOperationAdd(dst, src) for src, dst in package_files()]
        api.create_commit(args.model_repo, ops, commit_message="Final four-model ensemble")
        print("model:", f"https://huggingface.co/{args.model_repo}", flush=True)

    api.create_repo(args.space_repo, repo_type="space", space_sdk="gradio", space_hardware=args.hardware,
                    private=not args.public, exist_ok=True)
    space_dir = args.space_dir or args.final_dir
    ops = [CommitOperationAdd(f"models/{name}", os.path.join(space_dir, name)) for name in FINAL]
    ops += [CommitOperationAdd(dst, src) for src, dst in package_files()]
    ops += [CommitOperationAdd(name, f"hf/space/{name}") for name in ("app.py", "requirements.txt", "README.md")]
    api.create_commit(args.space_repo, ops, repo_type="space", commit_message="Demo")
    print("space:", f"https://huggingface.co/spaces/{args.space_repo}", flush=True)


if __name__ == "__main__":
    main()
