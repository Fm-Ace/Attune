"""Compare the window title with the task saved when the window opened."""

import re
from functools import lru_cache
from pathlib import Path

MODEL = "BAAI/bge-base-en-v1.5"
REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
HEAD = Path(__file__).with_name("activity-v1.npy")
SYSTEM_APPS = {"systemsettings.exe", "taskmgr.exe", "securityhealthsystray.exe",
               "shellexperiencehost.exe"}
NAVIGATION = re.compile(
    r"^(new tab|untitled|loading|sign in|home|this pc|downloads|desktop|blank page|"
    r"recycle bin|quick access|about:blank|recent files|choose an account|just a moment)\b"
    r"|account verification|password manager|^documents - file explorer$"
    r"|^(file explorer|open|save as|print preview|clipboard history|windows security|"
    r"notification center|microsoft sign-in|enter your password|search)$", re.I
)


def label(app, title, score, cutoff=0.55):
    """A window can be useful even if it's part of Windows itself."""
    if NAVIGATION.search(title.strip()):
        return "neutral"
    if app.lower() in SYSTEM_APPS and score < cutoff + 0.04:
        return "neutral"
    return "useful" if score >= cutoff else "distracting"


def load_encoder(folder, use_cls=False):
    """Load once, then reuse recent titles and tasks while Attune is running."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                      add_pooling_layer=not (folder / "2_Dense").exists()).eval()

    @lru_cache(maxsize=256)
    @torch.inference_mode()
    def encode(text):
        tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        hidden = model(**tokens).last_hidden_state
        return hidden[0, 0] if use_cls else hidden.mean(1)[0]

    return encode


def model_folder(model, revision, download=False):
    from huggingface_hub import snapshot_download

    return snapshot_download(model, revision=revision, local_files_only=not download,
                             max_workers=1, allow_patterns=[
                                 "config.json", "model.safetensors", "tokenizer*.json",
                                 "special_tokens_map.json", "vocab.txt", "2_Dense/model.safetensors",
                             ])


def features(task, title):
    """Keep the title and compare it with the task one dimension at a time."""
    import numpy as np

    return np.r_[title, abs(task - title), 10 * task * title, task @ title, 1.]


def classify(app, title, values, weights):
    if label(app, title, values[-2]) == "neutral":
        return "neutral"
    return "useful" if values @ weights >= 0.1 else "distracting"


def load_classifier():
    import numpy as np

    encode = load_encoder(Path(model_folder(MODEL, REVISION)), use_cls=True)
    weights = np.load(HEAD, allow_pickle=False)

    def normalized(text):
        vector = encode(text).numpy()
        return vector / np.linalg.norm(vector)

    def predict(app, title, task):
        values = features(normalized(task), normalized(title))
        return classify(app, title, values, weights), float(values[-2])

    return predict


def load_similarity(model=MODEL, revision=REVISION, folder=None):
    from safetensors.torch import load_file
    from torch.nn.functional import cosine_similarity

    folder = Path(folder or model_folder(model, revision))
    encode = load_encoder(folder, use_cls=model == "BAAI/bge-base-en-v1.5")
    # Leaf uses a search prompt for the task and projects both vectors before comparison.
    weights = None
    if model == "MongoDB/mdbr-leaf-mt":
        weights = load_file(folder / "2_Dense/model.safetensors")["linear.weight"]

    def similarity(task, title):
        if weights is None:
            return float(cosine_similarity(encode(task), encode(title), dim=0))
        query = encode("Represent this sentence for searching relevant passages: " + task)
        return float(cosine_similarity(weights @ query, weights @ encode(title), dim=0))

    return similarity
