#!/usr/bin/env python3
"""THE scorer. Fixed at iteration 0; every iteration reports exactly these fields.

The arithmetic is not re-implemented here: `norm`, `collapse_repeats`, `levenshtein` and
`compare` are imported from the approach-C report's `score.py`, so a number produced by this
loop is directly comparable to the 0.803 that started it.

Everything below is AGREEMENT WITH WHISPER-MEDIUM PSEUDO-LABELS, never WER. The references
are machine-generated, the eval split leaks into training, and Whisper's own conventions are
baked into them. These numbers rank systems against a common yardstick; they are not
accuracy.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "orig_score",
    "/tmp/claude-3001/-home-guest-wenda/86076900-eccd-4ca6-aee9-48bae4b778e4/"
    "scratchpad/approach-c/score.py")
_S = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_S)


def score_block(path: Path) -> dict:
    run = json.loads(path.read_text())
    res = run["results"]
    refs = [_S.norm(" ".join(r["ref"])) for r in res]
    hyps = [_S.norm(r["hyp"]) for r in res]
    refs_nf = [_S.norm(" ".join(r["ref"]), True) for r in res]
    hyps_nf = [_S.norm(r["hyp"], True) for r in res]
    refs_c = [_S.norm(" ".join(r["ref"]), True, True) for r in res]
    hyps_c = [_S.norm(r["hyp"], True, True) for r in res]

    tot = sum(len(x) for x in hyps_nf)
    col = sum(len(x) for x in hyps_c)
    block = {
        "raw": _S.compare(refs, hyps),
        "no_fillers": _S.compare(refs_nf, hyps_nf),
        "no_fillers_collapsed": _S.compare(refs_c, hyps_c),
        "repeat_rate": round(1 - col / max(tot, 1), 4),
        "hyp_words_no_fillers": tot,
        "ref_words_no_fillers": sum(len(x) for x in refs_nf),
        "fillers_emitted": sum(len(a) - len(b) for a, b in zip(hyps, hyps_nf)),
        "fillers_in_reference": sum(len(a) - len(b) for a, b in zip(refs, refs_nf)),
    }
    return block


def one_line(name: str, b: dict) -> str:
    c = b["no_fillers_collapsed"]
    return (f"{name:28s} {b['raw']['agreement_rate']:.3f} raw | "
            f"{b['no_fillers']['agreement_rate']:.3f} nf | "
            f"{c['agreement_rate']:.3f} NFC   "
            f"[sub {c['substitutions']} del {c['deletions']} ins {c['insertions']} "
            f"/ {c['ref_words']} ref; repeat {b['repeat_rate']:.3f}; "
            f"hyp/ref {b['hyp_words_no_fillers'] / max(b['ref_words_no_fillers'], 1):.2f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=path.json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = {}
    for spec in args.runs:
        name, path = spec.split("=", 1)
        b = score_block(Path(path))
        b["run_file"] = path
        b["meta"] = json.loads(Path(path).read_text())["meta"]
        out[name] = b
        print(one_line(name, b))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
