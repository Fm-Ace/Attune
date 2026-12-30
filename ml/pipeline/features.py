"""Build cached features for the same goal and window across frozen model candidates."""
import hashlib
from functools import lru_cache
import json
import re
from pathlib import Path
from uuid import uuid4

import numpy as np

from ml.classifier import BLOCK, HEAD, PAIR, PAIR_V13, REVISION, V9
from .models import CHECKPOINTS

ROOT = Path(__file__).resolve().parents[1] / "data" / "pipeline"


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@lru_cache(maxsize=None)
def version(name):
    import torch
    import transformers

    files = [Path(__file__), Path(__file__).with_name("encoders.py")]
    if name == "combined":
        files += [V9.with_suffix(".safetensors"), HEAD]
    if name == "pair":
        files += [Path(__file__).parents[1] / "pair.py", BLOCK, PAIR_V13, PAIR / "model.safetensors", PAIR / "config.json"]
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
    return digest([name, CHECKPOINTS.get("l12" if name == "l12-head" else name, REVISION), hashes, torch.__version__, transformers.__version__])


def encode(name, rows):
    """Resume at chunk boundaries. Cache model inputs only from the public corpus."""
    from .encoders import Encoder

    cache = ROOT / "features" / name / version(name)
    cache.mkdir(exist_ok=True, parents=True)
    inputs = [(r["task"], r["title"]) for r in rows]
    unique = list(dict.fromkeys(inputs))
    lookup = {}
    encoder = None
    for i in range(0, len(unique), 256):
        chunk = unique[i:i + 256]
        path = cache / (digest(chunk) + ".npy")
        if not path.exists():
            if encoder is None:
                encoder = Encoder(name)
            values = encoder(chunk)
            if len(values) != len(chunk) or not np.isfinite(values).all():
                raise ValueError(f"Invalid encoder output for {name}")
            temp = path.with_suffix("." + uuid4().hex + ".tmp.npy")
            np.save(temp, values, allow_pickle=False)
            temp.replace(path)
        lookup.update(zip(chunk, np.load(path, allow_pickle=False), strict=True))
    return np.stack([lookup[t] for t in inputs])


def lexical(rows):
    """A transparent baseline that only counts word overlap."""
    def overlap(row):
        a, b = (set(re.findall(r"\w+", row[k].casefold())) for k in ("task", "title"))
        return len(a & b) / max(1, len(a | b))
    return np.array([overlap(r) for r in rows])[:, None]
