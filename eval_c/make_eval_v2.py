#!/usr/bin/env python3
"""Build a cross-subset eval split for the scaled run.

The dev/test split this whole loop used was drawn from `everyday` alone. A model trained on
nine subsets cannot be honestly measured on one of them: `everyday` would be 5.7% of its
training distribution and 100% of its eval, so the number would answer "how well does it do
on the one domain we happened to start with" rather than "how well does it transcribe".

Construction, deterministic:
  * each subset contributes its own held-out eval.jsonl, capped at CAP_MIN minutes of audio
    so no single large subset dominates the pooled number;
  * files are taken in sorted path order until the cap, then split dev/test by alternating
    index WITHIN each subset, so both halves span all nine;
  * per-subset scores are reported alongside the pooled one -- a pooled number alone hides
    a model that is excellent on seamless and broken on ami.
"""
import json, os

ROOTS = ["/home/guest_wenda/duplex_asr_staged", "/home/guest_wenda/duplex_asr_more",
         "/home/guest_wenda/duplex_asr_more2", "/home/guest_wenda/duplex_asr_more3"]
CAP_MIN = 25.0
MAX_FILE_SEC = 300.0   # longer eval files must be windowed first; see report
SP = "/tmp/claude-3001/-home-guest-wenda/86076900-eccd-4ca6-aee9-48bae4b778e4/scratchpad/c-iter"

dev, test, report = [], [], []
for root in ROOTS:
    for sub in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        ef = os.path.join(root, sub, "eval.jsonl")
        if not os.path.exists(ef):
            continue
        rs = [json.loads(l) for l in open(ef) if l.strip()]
        for r in rs:
            if not os.path.isabs(r["path"]):
                r["path"] = os.path.join(root, sub, r["path"])
            r["subset"] = f"{os.path.basename(root)}/{sub}"
        rs = [r for r in rs if r["duration"] <= MAX_FILE_SEC]
        rs.sort(key=lambda r: r["path"])
        kept, acc = [], 0.0
        for r in rs:
            if acc / 60.0 >= CAP_MIN:
                break
            kept.append(r); acc += r["duration"]
        d = [r for i, r in enumerate(kept) if i % 2 == 0]
        t = [r for i, r in enumerate(kept) if i % 2 == 1]
        dev += d; test += t
        report.append((f"{os.path.basename(root)}/{sub}", len(kept), acc / 60.0,
                       len(d), len(t)))

for name, rows in (("eval_v2_dev", dev), ("eval_v2_test", test)):
    with open(os.path.join(SP, name + ".jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

print(f"{'subset':34s} {'kept':>5s} {'min':>7s} {'dev':>4s} {'test':>5s}  note")
for n, k, m, nd, nt in report:
    note = "TOO FEW FILES for a per-subset number" if k < 8 else ""
    print(f"{n:34s} {k:5d} {m:7.1f} {nd:4d} {nt:5d}  {note}")
print(f"\nTOTAL dev {len(dev)} files / {sum(r['duration'] for r in dev)/60:.0f} min, "
      f"test {len(test)} files / {sum(r['duration'] for r in test)/60:.0f} min")
