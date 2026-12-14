"""Compare the window title with the task saved when the window opened."""

import re
from functools import lru_cache

MODEL = "thenlper/gte-small"
REVISION = "17e1f347d17fe144873b1201da91788898c639cd"
SYSTEM_APPS = {"systemsettings.exe", "taskmgr.exe", "securityhealthsystray.exe",
               "shellexperiencehost.exe"}
NAVIGATION = re.compile(
    r"^(new tab|untitled|loading|sign in|home|this pc|downloads|desktop|blank page|"
    r"recycle bin|quick access|about:blank|recent files|choose an account|just a moment)\b"
    r"|account verification|password manager|^documents - file explorer$", re.I
)


def label(app, title, score, cutoff=0.78):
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
    model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True).eval()

    @lru_cache(maxsize=256)
    @torch.inference_mode()
    def encode(text):
        tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        return model(**tokens).last_hidden_state.mean(1)[0]

    return encode


def load_similarity():
    from huggingface_hub import snapshot_download
    from torch.nn.functional import cosine_similarity

    folder = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    encode = load_encoder(folder)

    def similarity(task, title):
        return float(cosine_similarity(encode(task), encode(title), dim=0))

    return similarity
