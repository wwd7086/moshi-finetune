#!/usr/bin/env python3
"""Score runs per-subset as well as pooled, on the identical file set.

A pooled number over a multi-subset eval hides exactly what a multi-subset eval exists to
reveal: a model that gains on the domains it was trained on and loses on the one the old
eval happened to be drawn from.
"""
import collections
import importlib.util
import json
import sys
from pathlib import Path

SP = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "s", str(SP.parent / "approach-c" / "score.py"))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

sub = {}
for line in (SP / "eval_v2_dev.jsonl").read_text().splitlines():
    if line.strip():
        d = json.loads(line)
        sub[d["path"]] = d["subset"]

runs = {}
for arg in sys.argv[1:]:
    n, p = arg.split("=", 1)
    runs[n] = {r["path"]: r for r in json.loads(Path(p).read_text())["results"]}
names = list(runs)
keys = sorted(runs[names[0]])
groups = collections.defaultdict(list)
for k in keys:
    groups[sub.get(k, "?")].append(k)


def sc(ks, run):
    R = [S.norm(" ".join(run[k]["ref"]), True, True) for k in ks]
    H = [S.norm(run[k]["hyp"], True, True) for k in ks]
    c = S.compare(R, H)
    return (c["agreement_rate"], c["ref_words"], c["substitutions"],
            c["deletions"], c["insertions"])


hdr = f"{'subset':18s} {'n':>3s} {'words':>6s}"
for n in names:
    hdr += f" {n:>13s}"
if len(names) == 2:
    hdr += "     delta"
print(hdr)
for g in sorted(groups):
    ks = groups[g]
    vals = [sc(ks, runs[n]) for n in names]
    line = f"{g.split('/')[-1]:18s} {len(ks):3d} {vals[0][1]:6d}"
    for v in vals:
        line += f" {v[0]:13.4f}"
    if len(vals) == 2:
        line += f"  {vals[1][0] - vals[0][0]:+9.4f}"
    print(line)
vals = [sc(keys, runs[n]) for n in names]
line = f"{'POOLED':18s} {len(keys):3d} {vals[0][1]:6d}"
for v in vals:
    line += f" {v[0]:13.4f}"
if len(vals) == 2:
    line += f"  {vals[1][0] - vals[0][0]:+9.4f}"
print(line)
print("\npooled error breakdown (sub / del / ins):")
for n, v in zip(names, vals):
    print(f"  {n:14s} {v[2]:5d} / {v[3]:5d} / {v[4]:5d}")
