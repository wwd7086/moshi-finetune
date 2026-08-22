import torch
from torch.nn import functional as F


def compute_loss_with_mask(
    logits: torch.Tensor,
    target: torch.Tensor,
    target_mask: torch.Tensor,
    mode: str,
    first_codebook_weight_multiplier: float = 1.0,
    text_padding_weight: float = 1.0,
    text_padding_ids: set[int] | None = None,
):
    target = torch.where(target_mask, target, torch.zeros_like(target))

    weights = target_mask.float()
    if mode == "audio":
        weights[:, 0] *= first_codebook_weight_multiplier
    elif mode == "text":
        assert text_padding_ids is not None
        for id in text_padding_ids:
            weights[target == id] *= text_padding_weight

    logits = logits.view(-1, logits.size(-1)).float()
    target = target.view(-1)
    weights = weights.view(-1)
    mb_loss = F.cross_entropy(logits, target, reduction="none")
    mb_loss = torch.where(weights > 0.0, mb_loss * weights, torch.zeros_like(mb_loss))
    mb_loss = torch.sum(mb_loss) / torch.sum(weights)

    return mb_loss


def compute_user_asr_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    zero_token_id: int,
    padding_ids: set[int],
    padding_weight: float,
):
    """Cross entropy of the auxiliary user-ASR head against the user text row.

    Mirrors `compute_loss_with_mask(mode="text")` but takes its target from a tensor that
    lives OUTSIDE `codes`, because the user text row is a training target only and is
    never an input to the model.

    Positions where the target is `zero_token_id` are dropped: those are the frames past
    the end of the file and, when the head runs with a positive delay, the first
    `delay * frame_rate` frames of the window, for which the word that should be emitted
    was spoken before the window began.
    """
    target_mask = valid_mask & (target != zero_token_id)
    target = torch.where(target_mask, target, torch.zeros_like(target))

    weights = target_mask.float()
    for id in padding_ids:
        weights[target == id] *= padding_weight

    logits = logits.view(-1, logits.size(-1)).float()
    target = target.view(-1)
    weights = weights.view(-1)
    mb_loss = F.cross_entropy(logits, target, reduction="none")
    mb_loss = torch.where(weights > 0.0, mb_loss * weights, torch.zeros_like(mb_loss))
    denom = torch.sum(weights)
    mb_loss = torch.sum(mb_loss) / torch.clamp(denom, min=1.0)
    return mb_loss, target_mask
