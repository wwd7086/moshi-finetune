#!/usr/bin/env python3
"""What is the best score approach C could possibly get, given the row it is trained on?

Builds the USER text row for every eval file with the very `Interleaver` the training uses,
decodes it back with the same piece-joining rule `ceval.py` applies to the model's output,
and scores it against the same Whisper reference. That is the ceiling: no amount of
modelling can beat the supervision.

`build_token_stream` emits ONE token per frame from a deque, and with `keep_and_shift=False`
a new word REPLACES whatever is still pending (`to_append_stack = deque(tokenized)`). At
12.5 Hz a multi-piece word followed closely by the next word therefore loses its tail. This
script measures how much.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, "/home/guest_wenda/moshi-finetune-c")

import importlib.util  # noqa: E402

SP = Path(__file__).resolve().parent
_SPEC = importlib.util.spec_from_file_location(
    "orig_score", str(SP.parent / "approach-c" / "score.py"))
_S = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_S)

from moshi.models import loaders  # noqa: E402
from finetune.data.interleaver import Interleaver  # noqa: E402

FR = 12.5
PAD, EOW, ZERO = 3, 0, -1
DELAY_FRAMES = 6


def row_to_text(ids, spm):
    pieces = []
    for i, t in enumerate(ids):
        t = int(t)
        if i >= DELAY_FRAMES and t not in (0, 3) and t >= 0:
            pieces.append(spm.id_to_piece(t).replace("▁", " "))
    return "".join(pieces).strip()


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    keep_and_shift = len(sys.argv) > 2 and sys.argv[2] == "shift"
    ci = loaders.CheckpointInfo.from_hf_repo("kyutai/moshiko-pytorch-bf16")
    spm = ci.get_text_tokenizer()
    il = Interleaver(spm, FR, PAD, EOW, ZERO, keep_main_only=True,
                     main_speaker_label="SPEAKER_USER", audio_delay=-0.5,
                     keep_and_shift=keep_and_shift, device="cpu")

    rows = [json.loads(l) for l in (SP / f"{split}.jsonl").read_text().splitlines() if l.strip()]
    refs, hyps, n_pieces, n_emitted = [], [], 0, 0
    for r in rows:
        info = json.loads(Path(r["path"]).with_suffix(".json").read_text())
        aligns = sorted(info["alignments"], key=lambda a: a[1][0])
        ref = [w for w, ts, sp in aligns if sp == "SPEAKER_USER"]
        dur = r["duration"] + 1.0
        row = il.prepare_item([tuple(a) for a in aligns], dur)[0, 0].tolist()
        for w, ts, sp in aligns:
            if sp == "SPEAKER_USER":
                n_pieces += len(spm.encode(w.strip()))
        n_emitted += sum(1 for t in row if t not in (0, 3) and t >= 0)
        refs.append(" ".join(ref))
        hyps.append(row_to_text(row, spm))

    for name, drop_f, coll in (("raw", False, False), ("no_fillers", True, False),
                               ("no_fillers_collapsed", True, True)):
        R = [_S.norm(x, drop_f, coll) for x in refs]
        H = [_S.norm(x, drop_f, coll) for x in hyps]
        c = _S.compare(R, H)
        print(f"{split:5s} keep_and_shift={keep_and_shift} {name:22s} "
              f"agreement {c['agreement_rate']:.4f}  "
              f"sub {c['substitutions']} del {c['deletions']} ins {c['insertions']} "
              f"/ {c['ref_words']} ref")
    print(f"  user word pieces in alignments: {n_pieces}; "
          f"non-padding tokens the target row actually carries: {n_emitted} "
          f"({n_emitted / max(n_pieces, 1):.3f} of them survive)")


if __name__ == "__main__":
    main()
