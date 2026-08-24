#!/usr/bin/env python3
"""Hard guard: no file the scaled run trains on may appear in any eval split.

Checks the exact manifests `c_scaled.yaml` names against every per-subset eval.jsonl, plus
the two eval_v2 splits and the frozen legacy dev/test. Exits non-zero on any overlap, so it
can gate the launch.
"""
import json
import os
import sys
from pathlib import Path

SP = Path(__file__).resolve().parent
CFG = Path("/home/guest_wenda/moshi-finetune-c/example/c_scaled.yaml")

# training manifests, exactly as the config lists them
train_manifests = []
for line in CFG.read_text().splitlines():
    if line.strip().startswith("train_data:"):
        spec = line.split("'")[1]
        for part in spec.split(","):
            train_manifests.append(part.split(":")[0])
        break
assert train_manifests, "could not parse train_data"


def load_paths(mf):
    out = set()
    base = os.path.dirname(mf)
    for line in open(mf):
        if line.strip():
            p = json.loads(line)["path"]
            out.add(os.path.realpath(p if os.path.isabs(p) else os.path.join(base, p)))
    return out


train = set()
per_manifest = {}
for mf in train_manifests:
    s = load_paths(mf)
    per_manifest[mf] = s
    train |= s
print(f"training files across {len(train_manifests)} manifests: {len(train)}")

# every protected set
protected = {}
ROOTS = ["/home/guest_wenda/duplex_asr_staged", "/home/guest_wenda/duplex_asr_more",
         "/home/guest_wenda/duplex_asr_more2", "/home/guest_wenda/duplex_asr_more3"]
for root in ROOTS:
    if not os.path.isdir(root):
        continue
    for sub in sorted(os.listdir(root)):
        ef = os.path.join(root, sub, "eval.jsonl")
        if os.path.exists(ef):
            protected[f"eval.jsonl:{os.path.basename(root)}/{sub}"] = load_paths(ef)
for extra in ("eval_v2_dev.jsonl", "eval_v2_test.jsonl", "dev.jsonl", "test.jsonl"):
    p = SP / extra
    if p.exists():
        protected[extra] = load_paths(str(p))

bad = 0
total_protected = set()
for name, s in sorted(protected.items()):
    total_protected |= s
    hit = s & train
    flag = "LEAK" if hit else "ok"
    print(f"  {name:44s} {len(s):5d} files  {flag}" + (f"  {len(hit)} overlapping" if hit else ""))
    bad += len(hit)
print(f"\nprotected files in total (deduplicated): {len(total_protected)}")
if bad:
    print(f"!! {bad} PROTECTED FILES APPEAR IN TRAINING -- DO NOT LAUNCH")
    sys.exit(1)
print("PASS: no protected file appears in any training manifest")
