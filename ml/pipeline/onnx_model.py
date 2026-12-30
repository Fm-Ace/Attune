"""Offline ONNX experiment for the shipped V13 tuned scorer.

Run python -m ml.pipeline.onnx_model to export both encoders. This module
does not replace live predictions, neutral rules or personal adjustments.
"""

from functools import lru_cache
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from ml.classifier import (
    HEAD,
    MODEL,
    REVISION,
    SIMILARITY,
    USEFUL_CUTOFF,
    encoder_files,
    features,
    model_folder,
)

OUTPUT = Path(__file__).resolve().parents[1] / "data" / "pipeline" / "onnx"
INPUTS = ("input_ids", "attention_mask", "token_type_ids")


def _export_graph(folder, path, pair):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModel

    from ml.pair import load_pair_model

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if pair:
                self.model = load_pair_model(HEAD)
            else:
                self.model = AutoModel.from_pretrained(
                    folder, local_files_only=True, use_safetensors=True
                )
                self.model.encoder.layer[-1].load_state_dict(load_file(encoder_files(HEAD)[0]))

        def forward(self, ids, mask, segments):
            result = self.model(input_ids=ids, attention_mask=mask, token_type_ids=segments)
            return result.logits if pair else result.last_hidden_state[:, 0]

    # One example per call matches live inference. Dynamic quantization uses
    # the activation range of the entire input, so batching can change scores.
    ids = torch.tensor([[101, 2000, 102, 2001, 102]])
    with torch.inference_mode():
        torch.onnx.export(
            Encoder().eval(),
            (ids, torch.ones_like(ids), torch.zeros_like(ids)),
            str(path),
            input_names=list(INPUTS),
            output_names=["output"],
            dynamic_axes={name: {1: "length"} for name in INPUTS},
            opset_version=17,
            dynamo=False,
        )


def export():
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    torch.set_num_threads(1)
    folder = Path(model_folder(MODEL, REVISION))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as tmp:
        stage = Path(tmp)
        copyfile(folder / "tokenizer.json", stage / "tokenizer.json")
        copyfile(HEAD, stage / "head.npy")
        for name in ("bge", "pair"):
            path = stage / f"{name}.onnx"
            _export_graph(folder, path, name == "pair")
            quantize_dynamic(
                path,
                stage / f"{name}.int8.onnx",
                op_types_to_quantize=["MatMul"],
                weight_type=QuantType.QInt8,
                per_channel=True,
            )
        for path in stage.iterdir():
            path.replace(OUTPUT / path.name)
    _load.cache_clear()


@lru_cache(maxsize=1)
def _load(quantized, pair_quantized):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(OUTPUT / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=128)
    tokenizer.no_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1

    def session(name, use_int8):
        suffix = ".int8.onnx" if use_int8 else ".onnx"
        return ort.InferenceSession(
            str(OUTPUT / (name + suffix)), options, providers=["CPUExecutionProvider"]
        )

    bge = session("bge", quantized)
    pair = session("pair", pair_quantized)
    weights = np.load(OUTPUT / "head.npy", allow_pickle=False)

    def run(model, first, second=None):
        tokens = tokenizer.encode(first, second)
        inputs = (tokens.ids, tokens.attention_mask, tokens.type_ids)
        feed = {name: np.array([data], dtype=np.int64) for name, data in zip(INPUTS, inputs, strict=True)}
        return model.run(None, feed)[0][0]

    @lru_cache(maxsize=256)
    def encode(text):
        vector = run(bge, text)
        return vector / np.linalg.norm(vector)

    @lru_cache(maxsize=256)
    def score(task, title):
        values = features(encode(task), encode(title))
        pair_score = run(pair, task, title).item() / 5
        values = np.insert(values, SIMILARITY, pair_score)
        return float(values @ weights) - USEFUL_CUTOFF

    return score


def predict(rows, quantized: bool, *, pair_quantized: bool | None = None):
    """Return binary margins for precleaned rows. Zero and above indicate useful."""
    if pair_quantized is None:
        pair_quantized = quantized
    score = _load(quantized, pair_quantized)
    return np.asarray([score(row["task"], row["title"]) for row in rows], dtype=float)


if __name__ == "__main__":
    export()
