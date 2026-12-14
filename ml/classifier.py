"""Compare the window title with the task saved when the window opened."""

import re
from functools import lru_cache

MODEL = "MongoDB/mdbr-leaf-mt"
REVISION = "1ed41b22ce166d66c24f88ebfc340e1f03adb20f"
SYSTEM_APPS = {"systemsettings.exe", "taskmgr.exe", "securityhealthsystray.exe",
               "shellexperiencehost.exe"}
NAVIGATION = re.compile(
    r"^(new tab|untitled|loading|sign in|home|this pc|downloads|desktop|blank page|"
    r"recycle bin|quick access|about:blank|recent files|choose an account|just a moment)\b"
    r"|account verification|password manager|^documents - file explorer$", re.I
)


def label(app, title, score, cutoff=0.52):
    """A window can be useful even if it's part of Windows itself."""
    if NAVIGATION.search(title.strip()):
        return "neutral"
    if app.lower() in SYSTEM_APPS and score < cutoff + 0.04:
        return "neutral"
    return "useful" if score >= cutoff else "distracting"


def load_encoder(folder):
    """Load once, then reuse recent titles and tasks while Attune is running."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                      add_pooling_layer=False).eval()

    @lru_cache(maxsize=256)
    @torch.inference_mode()
    def encode(text):
        tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        return model(**tokens).last_hidden_state.mean(1)[0]

    return encode


def model_folder(model, revision, download=False):
    from huggingface_hub import snapshot_download

    return snapshot_download(model, revision=revision, local_files_only=not download,
                             max_workers=1, allow_patterns=[
                                 "config.json", "model.safetensors", "tokenizer*.json",
                                 "special_tokens_map.json", "vocab.txt", "2_Dense/model.safetensors",
                             ])


def load_similarity(model=MODEL, revision=REVISION):
    from pathlib import Path
    from safetensors.torch import load_file
    from torch.nn.functional import cosine_similarity

    folder = Path(model_folder(model, revision))
    encode = load_encoder(folder)
    # Leaf uses a search prompt for the task and projects both vectors before comparison.
    weights = load_file(folder / "2_Dense/model.safetensors")["linear.weight"] if model == MODEL else None

    def similarity(task, title):
        if weights is None:
            return float(cosine_similarity(encode(task), encode(title), dim=0))
        query = encode("Represent this sentence for searching relevant passages: " + task)
        return float(cosine_similarity(weights @ query, weights @ encode(title), dim=0))

    return similarity
