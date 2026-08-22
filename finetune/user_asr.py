"""Where the user-side transcript comes from, for both shapes of the feature.

`train.py` and `eval.py` need the same two decisions in both places:

  * does the model take the user text row as an INPUT (approach C) or not (approach B)?
  * which tensor of `LMOutput` carries the user-side logits?

Keeping them here means the training loop and the evaluation loop cannot drift apart, which
is the classic way an "eval loss" ends up measuring something the training never optimised.
"""

from __future__ import annotations

import torch

from .args import TrainArgs
from .data.data_loader import Batch


def second_stream_kwargs(args: TrainArgs, batch: Batch) -> dict[str, torch.Tensor]:
    """Extra kwargs for `LMModel.forward`.

    Approach C is teacher-forced during training: the model is given the GROUND-TRUTH user
    token as the second half of the muxed text row, and predicts the next one. At inference
    it is given its own previous prediction instead, which is the exposure bias the eval has
    to measure separately (streaming vs teacher-forced).

    `LMModel.forward` does the muxing itself, on a copy, so `batch.codes` stays un-muxed and
    the text and audio losses keep reading their targets straight out of it.
    """
    if not (args.user_asr.enable and args.user_asr.mode == "second_stream"):
        return {}
    assert batch.user_text is not None, (
        "user_asr.mode=second_stream but the loader produced no user text row")
    return {"second_text_codes": batch.user_text}


def user_asr_logits(args: TrainArgs, output) -> tuple[torch.Tensor, torch.Tensor]:
    """The user-side logits and their validity mask, whichever shape is in use."""
    if args.user_asr.mode == "second_stream":
        assert output.second_text_logits is not None, (
            "user_asr.mode=second_stream but the model has no second text stream")
        return output.second_text_logits, output.second_text_mask
    assert output.extra_heads_logits is not None, (
        "user_asr.mode=head but the model has no extra head")
    return output.extra_heads_logits[0], output.extra_heads_mask
