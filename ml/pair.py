"""Score the task and title together with the bundled MiniLM model."""

from functools import lru_cache

from ml.classifier import BLOCK, HEAD, MODEL, PAIR, PAIR_HEAD, REVISION, V11, model_folder

BASE = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BASE_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def load_pair(head=HEAD):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    # The pinned BGE and MiniLM checkpoints share the same tokenizer.json.
    tokenizer = AutoTokenizer.from_pretrained(model_folder(MODEL, REVISION), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        PAIR, local_files_only=True, use_safetensors=True
    ).eval()

    if head.resolve() == HEAD.resolve():
        from safetensors.torch import load_file

        final = torch.nn.ModuleList([model.bert.encoder.layer[-1], model.bert.pooler, model.classifier])
        final.load_state_dict(load_file(BLOCK))
    elif head.resolve() == V11.resolve():
        import numpy as np

        weights = torch.from_numpy(np.load(PAIR_HEAD, allow_pickle=False)).float()
        model.classifier.load_state_dict({"weight": weights[None, :-1], "bias": weights[-1:]})

    @lru_cache(maxsize=256)
    @torch.inference_mode()
    def score(task, title):
        tokens = tokenizer(task, title, truncation=True, max_length=128, return_tensors="pt")
        # Keep the added feature near unit scale for local ridge adjustments.
        return model(**tokens).logits.item() / 5

    return score
