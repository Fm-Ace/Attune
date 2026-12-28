"""Fetch pinned tokenizer files and safetensors only. Never load remote code."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import requests

ROOT = Path(__file__).parent
CACHE = ROOT / "cache"


def download(name, rev):
    folder = CACHE / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "ready").unlink(missing_ok=True)
    api = "https://huggingface.co/api/models/" + name
    res = requests.get(api + "/revision/" + rev, params={"blobs": "true"}, timeout=25)
    res.raise_for_status()
    info = res.json()
    if info["sha"] != rev:
        raise ValueError("Revision mismatch")
    files = {f["rfilename"]: f for f in info["siblings"]}
    weights = files["model.safetensors"]
    if weights["size"] > 500_000_000 or shutil.disk_usage(ROOT).free < 8_000_000_000:
        raise ValueError("Size limit")
    license = info.get("cardData", {}).get("license", "unknown")
    print(name, rev, license, weights["size"], flush=True)
    for file in (
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.txt",
        "special_tokens_map.json",
        "model.safetensors",
    ):
        if file not in files:
            continue
        if file != "model.safetensors" and files[file]["size"] > 20_000_000:
            raise ValueError("Tokenizer too large")
        path = folder / file
        local = (
            Path.home()
            / ".cache/huggingface/hub"
            / ("models--" + name.replace("/", "--"))
            / "snapshots"
            / rev
            / file
        )
        if not path.exists() or path.stat().st_size != files[file]["size"]:
            if local.exists():
                shutil.copyfile(local, path)
            else:
                with requests.get(
                    f"https://huggingface.co/{name}/resolve/{rev}/{file}", stream=True, timeout=60
                ) as response:
                    response.raise_for_status()
                    with path.with_suffix(".part").open("wb") as out:
                        response.raw.decode_content = True
                        shutil.copyfileobj(response.raw, out, 1024 * 1024)
                path.with_suffix(".part").replace(path)
        if path.stat().st_size != files[file]["size"]:
            raise ValueError(file)
        if file == "model.safetensors":
            with path.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != weights["lfs"]["sha256"]:
                    raise ValueError("checksum")
    (folder / "ready").write_text(rev)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round2", action="store_true")
    args = parser.parse_args()
    roster = "round2.txt" if args.round2 else "models.txt"
    pins = json.loads((ROOT / "pins.json").read_text())
    for line in (ROOT / roster).read_text().splitlines():
        _, name = line.split()
        download(name, pins[name][0])
    if args.round2:
        name = "BAAI/bge-base-en-v1.5"
        download(name, pins[name][0])
