"""Batch frozen encoder inference on CPU without loading models during normal app startup."""
import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from ml.classifier import HEAD, MODEL, REVISION, V9, model_folder
from ml.pair import load_pair_model
from .models import folder


class Encoder:
    def __init__(self, name):
        self.name = name
        torch.set_num_threads(4)
        local = name in ("combined", "pair")
        path = model_folder(MODEL, REVISION) if local else folder("l12" if name == "l12-head" else name)
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, use_fast=name != "deberta"
        )
        if name == "pair":
            self.model = load_pair_model(HEAD)
        else:
            model = AutoModelForSequenceClassification if name in ("l12", "reranker") else AutoModel
            self.model = model.from_pretrained(
                path, local_files_only=True, use_safetensors=name != "deberta",
                attn_implementation="eager", weights_only=True
            ).eval()
        if name == "combined":
            from safetensors.torch import load_file

            self.model.encoder.layer[-1].load_state_dict(load_file(V9.with_suffix(".safetensors")))
            self.head = np.load(HEAD, allow_pickle=False)

    @torch.inference_mode()
    def forward(self, texts, pairs=None):
        batch = 8 if self.name == "teacher" else 32
        vectors = []
        for i in range(0, len(texts), batch):
            other = pairs[i:i + batch] if pairs else None
            tokens = self.tokenizer(texts[i:i + batch], other, padding=True,
                                    truncation=True, max_length=128, return_tensors="pt")
            output = self.model(**tokens)
            if self.name in ("pair", "l12", "reranker"):
                v = output.logits / 5
            elif self.name == "teacher":
                last = tokens.attention_mask.sum(1) - 1
                v = output.last_hidden_state[torch.arange(len(last)), last]
            else:
                v = output.last_hidden_state[:, 0]
            vectors.append(v.float().numpy())
        return np.vstack(vectors)

    def __call__(self, inputs):
        tasks, titles = map(list, zip(*inputs))
        if self.name == "teacher":
            prompts = [f"Goal: {a}\nWindow: {b}\nDoes this help the goal? Answer:"
                       for a, b in inputs]
            return self.forward(prompts)
        if self.name not in ("combined", "small"):
            return self.forward(tasks, titles)
        texts = list(dict.fromkeys(tasks + titles))
        values = self.forward(texts)
        embeddings = dict(zip(texts, values / np.linalg.norm(values, axis=1, keepdims=True)))
        a = np.stack([embeddings[t] for t in tasks])
        b = np.stack([embeddings[t] for t in titles])
        similarity = (a * b).sum(axis=1)
        if self.name == "small":
            return np.column_stack([similarity, np.abs(a - b), a * b])
        # Keep the pair-model contribution separate so the same features serve both heads
        features = np.column_stack([b, np.abs(a - b), 10 * a * b])
        return np.column_stack([features @ self.head[:-3], similarity])
