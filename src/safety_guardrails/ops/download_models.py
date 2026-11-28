import os

from huggingface_hub import snapshot_download

from src.safety_guardrails.services.inference import get_toxicity_models


def main() -> None:
    if repo := os.environ.get("MODELS_REPO"):
        snapshot_download(repo, local_dir="models", token=os.environ.get("HF_TOKEN") or None)
        print(f"models from {repo} are in models/", flush=True)
    get_toxicity_models()


if __name__ == "__main__":
    main()
