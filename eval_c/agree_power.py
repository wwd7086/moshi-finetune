#!/usr/bin/env python3
"""How many eval files does the AGREEMENT metric actually need?

The corpus-level metric is micro-averaged -- total edits over total reference words -- so its
sampling uncertainty is not the spread of per-file agreements. It comes from resampling whole
files. This bootstraps it directly on the dev split and reports the file count needed to push
the sampling error under the 0.004 decode-seed noise floor, below which more eval files buy
nothing because seed variance dominates.

Note this is a different quantity from the corpus agent's power table, which measures the
variability of each subset's OVERLAPPING-SPEECH RATE -- a property of the data, not of the
metric being optimised.
"""
import importlib.util
import json
import random
import statistics
import sys
from pathlib import Path

SP = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "s", str(SP.parent / "approach-c" / "score.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

name = sys.argv[1] if len(sys.argv) > 1 else "pb0.5.dev.json"
run = json.loads((SP / "runs" / name).read_text())
per = []
for r in run["results"]:
    ref = S.norm(" ".join(r["ref"]), True, True)
    hyp = S.norm(r["hyp"], True, True)
    per.append((S.levenshtein(ref, hyp)[0], len(ref)))


def micro(sample):
    e = sum(x for x, _ in sample)
    w = sum(y for _, y in sample)
    return 1 - e / max(w, 1)


random.seed(0)
print(f"{name}: point estimate on all {len(per)} files = {micro(per):.4f}")
print(f"{'n files':>8s} {'bootstrap sd':>13s}   {'vs 0.004 seed noise':>20s}")
for n in (10, 20, 30, 59, 120, 240, 480):
    sds = [micro([random.choice(per) for _ in range(n)]) for _ in range(400)]
    sd = statistics.stdev(sds)
    note = "dominated by seed noise" if sd < 0.004 else ""
    print(f"{n:8d} {sd:13.4f}   {note:>20s}")
