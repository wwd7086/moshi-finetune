#!/usr/bin/env python3
"""The agreement-vs-step curves for every run, side by side, all at pad-bias 0.5.

This is the table the whole loop turns on: it is what showed that the loss plateau is not an
agreement plateau, and it is what lets an arm that is behind at step 300 be recognised as
still converging rather than worse.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cscore  # noqa: E402

SP = Path(__file__).resolve().parent
STEPS = ["000100", "000200", "000300", "000400", "000500", "000600"]
RUNS = {
    "baseline": lambda s: SP / "runs" / (f"step{s}.dev.json" if s != "000600"
                                         else "pb0.5.dev.json"),
    "c_pw01": lambda s: SP / "runs" / f"c_pw01_{s}.dev.json",
    "c_adistill": lambda s: SP / "runs" / f"c_adistill_{s}.dev.json",
    "c_combo": lambda s: SP / "runs" / f"c_combo_{s}.dev.json",
    "c_more_prop": lambda s: SP / "runs" / f"c_more_prop_{s}.dev.json",
}

out = {}
print(f"{'run':14s}" + "".join(f"{int(s):>9d}" for s in STEPS))
for name, f in RUNS.items():
    row, cells = {}, ""
    for s in STEPS:
        p = f(s)
        if p.exists():
            v = cscore.score_block(p)["no_fillers_collapsed"]["agreement_rate"]
            row[str(int(s))] = v
            cells += f"{v:9.4f}"
        else:
            cells += f"{'-':>9s}"
    if row:
        print(f"{name:14s}{cells}")
        out[name] = row

(SP / "curves.json").write_text(json.dumps(out, indent=1))
print("\nincrement per 100 steps:")
for name, row in out.items():
    ks = sorted(row, key=int)
    incs = [f"{row[b] - row[a]:+.4f}" for a, b in zip(ks, ks[1:])]
    print(f"  {name:14s} {' '.join(incs)}")
