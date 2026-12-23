"""Score the task and title together with the bundled MiniLM model"""

from functools import lru_cache

from ml.classifier import (
    BLOCK,
    HEAD,
    MODEL,
    PAIR,
    PAIR_HEAD,
    PAIR_V13,
    REVISION,
    V11,
    V12,
    V13,
    model_folder,
)

BASE = "cross-encoder/ms-marco-MiniLM-L-6-v2"
BASE_REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


def load_pair_model(head):
    import torch
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        PAIR, local_files_only=True, use_safetensors=True
    ).eval()

    if head.resolve() in (V12.resolve(), V13.resolve(), HEAD.resolve()):
        from safetensors.torch import load_file

        # Group the last layers in the order used by the saved weights
        final = torch.nn.ModuleList([model.bert.encoder.layer[-1], model.bert.pooler, model.classifier])
        final.load_state_dict(load_file(BLOCK))
    if head.resolve() in (V11.resolve(), V13.resolve(), HEAD.resolve()):
        import numpy as np

        weights = torch.from_numpy(
            np.load(PAIR_HEAD if head.resolve() == V11.resolve() else PAIR_V13, allow_pickle=False)
        ).float()
        model.classifier.load_state_dict({"weight": weights[None, :-1], "bias": weights[-1:]})

    return model


def load_pair(head=HEAD):
    import torch
    from transformers import AutoTokenizer

    # BGE and MiniLM share the same tokenizer.json.
    tokenizer = AutoTokenizer.from_pretrained(model_folder(MODEL, REVISION), local_files_only=True)
    model = load_pair_model(head)

    # Cache repeated pairs and skip gradients when scoring
    @lru_cache(maxsize=256)
    @torch.inference_mode()
    def score(task, title):
        tokens = tokenizer(task, title, truncation=True, max_length=128, return_tensors="pt")
        # Keep the added feature near unit scale for local ridge adjustments.
        return model(**tokens).logits.item() / 5

    return score
