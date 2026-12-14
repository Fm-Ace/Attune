"""Download only the files Attune needs for offline predictions."""

from huggingface_hub import snapshot_download

from ml.classifier import MODEL, REVISION, load_similarity

if __name__ == "__main__":
    snapshot_download(MODEL, revision=REVISION, max_workers=1,
                      allow_patterns=["config.json", "model.safetensors", "tokenizer*.json",
                                      "special_tokens_map.json", "vocab.txt"])
    load_similarity()
    print("GTE-small is ready.")
