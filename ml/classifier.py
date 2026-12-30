"""Compare the window title with the task saved when the window opened"""

import re
from functools import lru_cache
from pathlib import Path

MODEL = "BAAI/bge-base-en-v1.5"
REVISION = "a5beb1e3e68b9ab74eb54cfd186867f64f240e1a"
WEIGHTS = Path(__file__).parent / "weights"
# Each head stores the final scoring weights for one version
ORIGINAL = WEIGHTS / "activity-v1.npy"
V3 = WEIGHTS / "activity-v3.npy"
V5 = WEIGHTS / "activity-v5.npy"
V7 = WEIGHTS / "activity-v7.npy"
V8 = WEIGHTS / "activity-v8.npy"
V9 = WEIGHTS / "activity-v9.npy"
V10 = WEIGHTS / "activity-v10.npy"
V11 = WEIGHTS / "activity-v11.npy"
V12 = WEIGHTS / "activity-v12.npy"
V13 = WEIGHTS / "activity-v13.npy"
HEAD = WEIGHTS / "activity-v13-final.npy"
PAIR_V13 = WEIGHTS / "pair-v13.npy"
BLOCK = WEIGHTS / "block-v12.safetensors"
PAIR_HEAD = WEIGHTS / "pair-v11.npy"
PAIR = WEIGHTS / "pair-v10"
# The last two training features are cosine similarity and a constant bias.
SIMILARITY = -2
USEFUL_CUTOFF = 0.1
SYSTEM_APPS = {
    "systemsettings.exe",
    "taskmgr.exe",
    "securityhealthsystray.exe",
    "shellexperiencehost.exe",
}
# Match screen names, without swallowing page titles such as "Desktop publishing".
NAVIGATION = re.compile(
    r"(?:new tab|untitled(?: window)?|loading|sign in|home|this pc|downloads|desktop|"
    r"blank page|recycle bin|quick access|about:blank|recent files|choose an account|"
    r"just a moment|(?:microsoft )?account verification|password manager)"
    r"(?:\.{3}|…)?(?:\s+[-–\u2014]\s+.+)?"
    r"|documents - file explorer|file explorer|open|save as|print preview|clipboard history|"
    r"windows security|notification center|microsoft sign-in|enter your password|search",
    re.IGNORECASE,
)


def label(app, title, score, cutoff=0.55):
    """Baseline for benchmarks. The trained classifier shares its neutral rules."""
    if NAVIGATION.fullmatch(title.strip()):
        return "neutral"
    # The tracker strips .exe while older exports and benchmarks retain it.
    if app.casefold().removesuffix(".exe") + ".exe" in SYSTEM_APPS and score < cutoff + 0.04:
        return "neutral"
    return "useful" if score >= cutoff else "distracting"


def uses_pair(head):
    return head.resolve() in {path.resolve() for path in (V10, V11, V12, V13, HEAD)}


def encoder_files(head):
    """List every learned encoder file needed to reproduce the head's features."""
    if uses_pair(head):
        files = (V9.with_suffix(".safetensors"), PAIR / "model.safetensors", PAIR / "config.json")
        if head.resolve() in (V13.resolve(), HEAD.resolve()):
            return files + (BLOCK, PAIR_V13)
        if head.resolve() == V12.resolve():
            return files + (BLOCK,)
        return files + (PAIR_HEAD,) if head.resolve() == V11.resolve() else files
    return (head.with_suffix(".safetensors"),)


def load_encoder(folder, use_cls=False, *, tuned=False, head=HEAD):
    """Load once, then reuse recent titles and tasks while Attune is running."""
    # Import ML libraries here so the tracker can run without them installed.
    import torch  # Runs the encoder on one CPU thread.
    from transformers import AutoModel, AutoTokenizer  # Text to tokens, then tokens to vectors.

    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    model = AutoModel.from_pretrained(
        folder,
        local_files_only=True,
        use_safetensors=True,
        add_pooling_layer=not (folder / "2_Dense").exists(),
    ).eval()

    if tuned:
        from safetensors.torch import load_file

        model.encoder.layer[-1].load_state_dict(load_file(encoder_files(head)[0]))

    # Reuse recent text and skip gradient tracking during prediction
    @lru_cache(maxsize=256)
    @torch.inference_mode()
    def encode(text):
        """BGE uses the first token. The other encoders average all tokens."""
        tokens = tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        hidden = model(**tokens).last_hidden_state
        return hidden[0, 0] if use_cls else hidden.mean(1)[0]

    return encode


def model_folder(model, revision, download=False):
    """Find a pinned Hugging Face model locally. Only setup and benchmarks download."""
    bundled = Path(__file__).resolve().parents[1] / "encoder"
    if model == MODEL and revision == REVISION and (bundled / "model.safetensors").is_file():
        return bundled
    from huggingface_hub import snapshot_download

    # Use the pinned version from the local cache unless setup allows a download
    return snapshot_download(
        model,
        revision=revision,
        local_files_only=not download,
        max_workers=1,
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "tokenizer*.json",
            "special_tokens_map.json",
            "vocab.txt",
            "2_Dense/model.safetensors",
        ],
    )


def features(task, title):
    """Build the same NumPy input for training and live predictions."""
    import numpy as np

    # Join the title vector and comparison scores into one row
    return np.r_[title, abs(task - title), 10 * task * title, task @ title, 1.0]


def decision(app, title, values, weights):
    """Return the label and signed distance from the decision threshold."""
    if label(app, title, values[SIMILARITY]) == "neutral":
        return "neutral", None
    margin = float(values @ weights) - USEFUL_CUTOFF
    return ("useful" if margin >= 0 else "distracting"), margin


def classify(app, title, values, weights):
    """Keep the label-only interface for offline benchmarks."""
    return decision(app, title, values, weights)[0]


def load_classifier(*, tuned=True, head=HEAD):
    """Load BGE and the small set of weights trained for Attune once per worker."""
    import numpy as np

    encode = load_encoder(Path(model_folder(MODEL, REVISION)), use_cls=True, tuned=tuned, head=head)
    weights = np.load(head if tuned else V3, allow_pickle=False)

    def normalized(text):
        """Give each vector unit length so its dot product measures similarity."""
        vector = encode(text).numpy()
        # Unit length lets a dot product measure text similarity
        return vector / np.linalg.norm(vector)

    pair = None
    if tuned and uses_pair(head):
        from ml.pair import load_pair

        pair = load_pair(head)

    def vector(task, title):
        values = features(normalized(task), normalized(title))
        if pair is None:
            return values
        # Leave cosine and bias in the last two positions for personal training.
        return np.insert(values, SIMILARITY, pair(task, title))

    def predict(app, title, task):
        """Keep semantic similarity separate from the classifier margin."""
        values = vector(task, title)
        suggestion, margin = decision(app, title, values, weights)
        return suggestion, float(values[SIMILARITY]), margin

    # The idle trainer and shadow evaluator reuse this encoder and its cache.
    def audit():
        from ml.research.experiment import read

        return read("audit")

    predict.audit = audit
    predict.vector = vector
    predict.weights = weights
    return predict


def load_similarity(model=MODEL, revision=REVISION, folder=None):
    """Build the similarity-only scorer used by ml.research.compare."""
    from safetensors.torch import load_file  # Reads Leaf's optional projection weights.
    from torch.nn.functional import cosine_similarity

    folder = Path(folder or model_folder(model, revision))
    encode = load_encoder(folder, use_cls=model == MODEL)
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
