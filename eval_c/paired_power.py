#!/usr/bin/env python3
"""Paired bootstrap of the DIFFERENCE between two arms scored on the same files.

File-sampling error largely cancels when two arms are decoded on an identical file set, so
the uncertainty on a difference is much smaller than the uncertainty on either absolute
number. That is why a 59-file dev split can resolve a +0.02 gain even though its absolute
agreement carries a sampling sd of ~0.011.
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


def load(n):
    return {r["path"]: r for r in json.loads((SP / "runs" / n).read_text())["results"]}


a, b = load(sys.argv[1]), load(sys.argv[2])
keys = sorted(set(a) & set(b))
per = []
for k in keys:
    ref = S.norm(" ".join(a[k]["ref"]), True, True)
    ea = S.levenshtein(ref, S.norm(a[k]["hyp"], True, True))[0]
    eb = S.levenshtein(ref, S.norm(b[k]["hyp"], True, True))[0]
    per.append((ea, eb, len(ref)))


def delta(s):
    w = sum(x[2] for x in s) or 1
    return (1 - sum(x[1] for x in s) / w) - (1 - sum(x[0] for x in s) / w)


random.seed(0)
d = delta(per)
sds = [delta([random.choice(per) for _ in range(len(per))]) for _ in range(2000)]
sd = statistics.stdev(sds)
srt = sorted(sds)
lo, hi = srt[50], srt[-50]
print(f"{sys.argv[1]} -> {sys.argv[2]}  ({len(per)} files)")
print(f"  paired delta {d:+.4f}   bootstrap sd {sd:.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]")
print(f"  excludes zero: {'YES' if lo > 0 or hi < 0 else 'no'}")
