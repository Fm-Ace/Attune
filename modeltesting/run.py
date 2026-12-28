"""Run from the repository root. Each subprocess gets a fresh peak-memory counter."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent


def choose(models, pins, rows):
    # Unknown license means research only until redistribution terms are clear.
    eligible = [
        r
        for r in rows
        if pins[r["model"]][1] in ("mit", "apache-2.0")
        and r["mb"] < 1000
        and r["cpu"] < 5
        and r["ms"] < 500
    ]
    ranked = [r["model"] for r in sorted(eligible, key=lambda r: (-r["accuracy"], r["ece"]))]
    selected = ranked[:3]
    pair = next((m for m in ranked if models[m] in ("pair", "nli")), None)
    if pair and pair not in selected:
        selected.append(pair)
    if len(selected) < 3:
        raise ValueError("Need three eligible candidates.")
    return selected


def main():
    os.environ.update(
        HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round2", action="store_true", help="Compare the second shortlist")
    parser.add_argument(
        "--final", action="store_true", help="Refit finalists and evaluate on reserved tasks"
    )
    args = parser.parse_args()
    roster = "round2.txt" if args.round2 else "models.txt"
    pins = json.loads((ROOT / "pins.json").read_text())
    models = {
        name: kind for kind, name in (line.split() for line in (ROOT / roster).read_text().splitlines())
    }
    if not models.keys() <= pins.keys():
        raise ValueError("Check pins against models.txt")
    final = args.final
    directory = ROOT / "cache" / ("round2" if args.round2 else "round1")
    directory.mkdir(parents=True, exist_ok=True)
    flags = []
    screen = directory / "screen.jsonl"
    names = list(models)
    if final:
        rows = [json.loads(line) for line in screen.read_text().splitlines()]
        if {r["model"] for r in rows} != set(names):
            raise ValueError("Finish screening first")
        names = choose(models, pins, rows)
        flags.append("--final")
        if args.round2:
            # Compare the first winner with exactly the same new examples.
            models["BAAI/bge-base-en-v1.5"] = "cls"
            names.append("BAAI/bge-base-en-v1.5")
            flags.append("--fresh")
    result = directory / "final.jsonl" if final else screen
    with result.open("w") as stream:
        for name in names:
            print(name, flush=True)
            cmd = [sys.executable, "-m", "modeltesting.bench", models[name], name, *flags]
            row = json.loads(subprocess.check_output(cmd, text=True))
            print(json.dumps(row), file=stream, flush=True)
            print(f"Accuracy {row['accuracy']:.2%}, ECE {row['ece']:.2%}", flush=True)


if __name__ == "__main__":
    main()
