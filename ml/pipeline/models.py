"""Download pinned public checkpoints only when explicitly requested."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CHECKPOINTS = {
    "small": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
    "l12": ("cross-encoder/ms-marco-MiniLM-L12-v2", "7b0235231ca2674cb8ca8f022859a6eba2b1c968"),
    "modern": ("answerdotai/ModernBERT-base", "8949b909ec900327062f0ebf497f51aef5e6f0c8"),
    "deberta": ("microsoft/deberta-v3-small", "a36c739020e01763fe789b4b85e2df55d6180012"),
    "teacher": ("Qwen/Qwen2.5-0.5B-Instruct", "7ae557604adf67be50417f59c2c2f167def9a775"),
    "reranker": ("BAAI/bge-reranker-base", "2cfc18c9415c912f9d8155881c133215df768a70"),
}


def folder(name, download=False):
    from huggingface_hub import snapshot_download

    repo, revision = CHECKPOINTS[name]
    local = Path(__file__).resolve().parents[1] / "data" / "pipeline" / "local" / revision
    if (local / ("pytorch_model.bin" if name == "deberta" else "model.safetensors")).is_file():
        return str(local)
    files = ["config.json", "tokenizer*.json", "special_tokens_map.json", "vocab.*",
             "merges.txt", "spm.model", "model.safetensors", "LICENSE"]
    if name == "deberta":
        files.append("pytorch_model.bin")
    path = snapshot_download(repo, revision=revision, allow_patterns=files,
                             local_files_only=not download, max_workers=2)
    required = "pytorch_model.bin" if name == "deberta" else "model.safetensors"
    if not (Path(path) / required).is_file():
        raise FileNotFoundError(f"Complete the download with python -m ml.pipeline.models {name}")
    return path


def fetch(name):
    try:
        print(name, folder(name, download=True), flush=True)
    except Exception as exc:
        print(name, type(exc).__name__, str(exc).split('?')[0][:200], flush=True)
        return False
    return True


if __name__ == "__main__":
    import sys

    with ThreadPoolExecutor(3) as pool:
        if not all(pool.map(fetch, sys.argv[1:] or CHECKPOINTS)):
            sys.exit(1)
