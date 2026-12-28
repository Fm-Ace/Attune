"""Measure isolated warm inference at the tracker's three-second cadence."""

import json
import os
import sys
import time

import numpy as np
import psutil

from modeltesting.bench import ROOT, encoder, examples


def measure(name):
    kinds = {}
    for roster in ["models.txt", "round2.txt"]:
        for line in (ROOT / roster).read_text().splitlines():
            kind, model = line.split()
            kinds[model] = kind
    folder = ROOT / "cache" / name
    if (folder / "ready").read_text() != json.loads((ROOT / "pins.json").read_text())[name][0]:
        raise ValueError(name)
    encode = encoder(kinds[name], folder)
    rows = examples("fresh")
    encode(rows[:1])
    start = time.perf_counter()
    cpu = time.process_time()
    durations = []
    # One new title per task. No cache hits or batching across requests.
    for row in rows[::12]:
        before = time.perf_counter()
        encode([row])
        durations.append(time.perf_counter() - before)
        time.sleep(max(0, 3 - durations[-1]))
    pct = 100 * (time.process_time() - cpu) / ((time.perf_counter() - start) * os.cpu_count())
    return dict(
        model=name,
        mean_ms=1000 * np.mean(durations),
        p95_ms=1000 * np.percentile(durations, 95),
        cpu=pct,
        peak_mb=psutil.Process().memory_info().peak_wset / 1e6,
    )


if __name__ == "__main__":
    print(json.dumps(measure(sys.argv[1])))
