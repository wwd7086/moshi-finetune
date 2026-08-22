import functools
import logging
import math
from typing import Callable, Union

import safetensors
import torch
import torch.distributed.fsdp.wrap as torch_wrap
from moshi.models.lm import LMModel
from moshi.models.loaders import CheckpointInfo, _is_safetensors
from moshi.modules.transformer import StreamingTransformerLayer
from torch.distributed.fsdp import BackwardPrefetch
from torch.distributed.fsdp.api import ShardingStrategy
from torch.distributed.fsdp.fully_sharded_data_parallel import FullyShardedDataParallel

from .args import TrainArgs
from .distributed import get_rank, get_world_size

logger = logging.getLogger(__name__)


def main_logger_info(message: str) -> None:
    if get_rank() == 0:
        logger.info(message)


def get_fsdp_policy(is_lora: bool) -> Callable[[torch.nn.Module], bool]:
    """
    This function instantiates the FSDP wrap policy.
    - Each Transformers block becomes its own FSDP group so that only a single
      Transformer block is sharded at a time
    - If LoRA is enabled, we additionally create separate FSDP sub-groups for
      every trainable and non-trainable parameter group since this is a
      requirement for mixed requires_grad=True/False training. See:
      https://pytorch.org/docs/stable/fsdp.html
    """

    # Each transformer block becomes a FSDP group, each being sharded separately
    transformer_block_wrap_policy = functools.partial(
        torch_wrap.transformer_auto_wrap_policy,
        transformer_layer_cls=(StreamingTransformerLayer,),
    )

    if not is_lora:
        return transformer_block_wrap_policy

    def fsdp_lora_policy_fn(module):
        return all(p.requires_grad for p in module.parameters())

    # For LoRA training, trainable and non-trainable parameters need to be put into
    # different FSDP groups
    fsdp_lora_policy = functools.partial(
        torch_wrap.lambda_auto_wrap_policy, lambda_fn=fsdp_lora_policy_fn
    )

    policies = [fsdp_lora_policy, transformer_block_wrap_policy]

    return functools.partial(torch_wrap._or_policy, policies=policies)


def log_train_params(model: Union[torch.nn.Module, FullyShardedDataParallel]):
    world_size = get_world_size()

    num_params = world_size * sum(p.numel() for p in model.parameters())
    num_train_params = world_size * sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    main_logger_info(
        f"{num_train_params:,.0f} out of {num_params:,.0f} parameters are finetuned "
        f"({num_train_params / num_params * 100:.2f}%)."
    )


def initialize_lora_parameters(model: torch.nn.Module, param_dtype: torch.dtype):
    """
    Initialize LoRA layers with Kaiming uniform and zeros.
    See original paper for more info: https://arxiv.org/abs/2106.09685 and
    original github repo:
    https://github.com/microsoft/LoRA/blob/a0a92e0f26c067cf94747bdbf1ce73793fa44d19/loralib/layers.py#L122
    """
    for m_name, module in model.named_modules():
        if all(p.is_meta for p in module.parameters()):
            for p_name, param in module.named_parameters():
                module._parameters[p_name] = torch.nn.Parameter(
                    torch.empty_like(param, device="cpu", dtype=param_dtype)
                )
                param = module._parameters[p_name]

                if m_name.split(".")[-1] == "lora_A":
                    torch.nn.init.kaiming_uniform_(param, a=math.sqrt(5))
                elif m_name.split(".")[-1] == "lora_B":
                    torch.nn.init.zeros_(param)
                else:
                    raise ValueError("Only Lora layers should be randomly initialized.")


def get_text_card(checkpointer_info: CheckpointInfo) -> int:
    """Size of the model's text vocabulary, which is the width of the user-ASR head."""
    from moshi.models import loaders

    lm_config = checkpointer_info.lm_config or loaders._lm_kwargs
    return int(lm_config["text_card"])


def init_user_asr_head(model: LMModel, args: TrainArgs, param_dtype: torch.dtype) -> None:
    """Materialise `extra_heads[0]`, which no base checkpoint provides.

    The head is created on the meta device with the rest of the model and is absent from
    the base state dict, so it must be given real storage here -- before
    `initialize_lora_parameters`, which raises on any meta parameter that is not a LoRA
    factor.

    By default it is warm-started from `text_linear`. Both read the very same tensor (the
    post-`out_norm` trunk output) and both write into the same 32k word-piece vocabulary,
    so `text_linear` is a far better starting point than noise: the head begins by
    decoding trunk states into plausible word pieces and only has to learn to describe the
    user's channel instead of Moshi's own monologue.
    """
    assert len(model.extra_heads) == 1, model.extra_heads
    head = model.extra_heads[0]
    # `text_linear` has already been wrapped by LoRA at this point, in which case the
    # pretrained weight lives in `frozen_W` (the LoRA factors are still zero anyway).
    text_linear = model.text_linear
    source = getattr(text_linear, "weight", None)
    if source is None:
        source = text_linear.frozen_W.weight
    assert head.weight.shape == source.shape, (head.weight.shape, source.shape)
    if args.user_asr.init_from_text_linear:
        init = source.detach().clone().to(dtype=param_dtype)
    else:
        std = 1.0 / math.sqrt(head.in_features)
        init = torch.empty(head.weight.shape, dtype=torch.float32)
        torch.nn.init.trunc_normal_(init, mean=0.0, std=std, a=-3 * std, b=3 * std)
        init = init.to(dtype=param_dtype)
    head.weight = torch.nn.Parameter(init)
    logger.info(
        f"user-ASR head initialised ({tuple(head.weight.shape)}, "
        f"{'from text_linear' if args.user_asr.init_from_text_linear else 'random'})"
    )


def base_weight_fingerprint(model: torch.nn.Module) -> tuple[str, int]:
    """A sha256 over every parameter that is NOT the auxiliary head.

    A config that says `lora.enable: false` is a claim, not a guarantee: a stray
    `requires_grad`, a weight-decay term reaching a frozen tensor, or an in-place cast in
    the mixed-precision helpers would all modify the base model while the config kept
    insisting the trunk was frozen. Hashing the bytes before and after training turns the
    claim into evidence.
    """
    import hashlib

    h = hashlib.sha256()
    n = 0
    for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if name.startswith("extra_heads."):
            continue
        h.update(name.encode())
        h.update(param.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        n += param.numel()
    return h.hexdigest(), n


def get_fsdp_model(
    args: TrainArgs, checkpointer_info: CheckpointInfo
) -> FullyShardedDataParallel | LMModel:
    """
    Initializes and returns a FullyShardedDataParallel (FSDP) LMModel or a non sharded LMModel if one GPU available.
    Args:
        args (TrainArgs): A configuration object containing training arguments
            and settings. Key attributes include:
            - param_dtype: The data type for model parameters (e.g., "bfloat16", "float32").
            - gradient_checkpointing: Whether to enable gradient checkpointing.
            - lora: Configuration for LoRA fine-tuning, including enabling, rank, and scaling.
            - full_finetuning: Whether to enable full model fine-tuning or only LoRA fine-tuning.
        checkpointer_info: provide the initial checkpoint to train from.
    Notes:
        - The function uses meta-device initialization for memory efficiency.
        - Then parameters are initialized on the first GPU (rank=0) only.
    """

    if args.param_dtype == "bfloat16":
        param_dtype = torch.bfloat16
    elif args.param_dtype == "float32":
        param_dtype = torch.float32

    lm_kwargs_overrides = {
        "gradient_checkpointing": args.gradient_checkpointing,
        "lora": args.lora.enable,
        "lora_rank": args.lora.rank,
        "lora_scaling": args.lora.scaling,
    }
    if args.user_asr.enable:
        # Approach B: one auxiliary head over the text vocabulary. `extra_heads` already
        # attaches to `transformer_out`, is already saved/loaded by the standard state
        # dict, and is already exposed by `LMGen.step_with_extra_heads` and by the Rust
        # core -- so no new plumbing is needed anywhere to deploy it.
        lm_kwargs_overrides["extra_heads_num_heads"] = 1
        lm_kwargs_overrides["extra_heads_dim"] = get_text_card(checkpointer_info)

    with torch.device("meta"):
        model = checkpointer_info.get_moshi(
            device="meta",
            dtype=param_dtype,
            lm_kwargs_overrides=lm_kwargs_overrides,
            load_weight=False,
        )

    if get_rank() == 0:
        moshi_weight = checkpointer_info.moshi_weights

        assert _is_safetensors(moshi_weight), "Model is not safetensors"
        model_state_dict = safetensors.torch.load_file(moshi_weight)

        logger.info(f"Converting model to dtype {param_dtype} ...")

        for k, v in model_state_dict.items():
            model_state_dict[k] = v.to(param_dtype)

        model.load_state_dict(model_state_dict, strict=False, assign=True)

        if args.user_asr.enable:
            init_user_asr_head(model, args, param_dtype)

        if args.lora.enable and not args.full_finetuning:
            logger.info("Initializing lora layers ...")
            # initialize LoRA layers
            initialize_lora_parameters(model, param_dtype)

        assert not any(p.is_meta for p in model.parameters()), (
            "All parameters should be initialized by now"
        )
        assert all(p.dtype == param_dtype for p in model.parameters()), (
            f"All parameters should be on {param_dtype}"
        )

        logger.info("Finished initialization!")
        param_init_fn = None
    else:

        def param_init_fn(m):
            m.to_empty(device=torch.cuda.current_device(), recurse=False)
            m.to(param_dtype)

        assert all(p.is_meta for p in model.parameters()), (
            "All parameters should be on meta"
        )

    torch.distributed.barrier()

    # Freeze everything that is not being trained, before wrapping.
    #
    # Three regimes, and the middle one is new:
    #   full_finetuning         -> everything trains;
    #   lora.enable             -> the LoRA factors (and the head, and optionally the
    #                              embeddings) train, the rest is frozen;
    #   neither, user_asr.enable -> FROZEN TRUNK: the auxiliary head is the only trainable
    #                              tensor in the model. Not one base weight receives a
    #                              gradient, so Moshi is untouched by construction rather
    #                              than by measurement -- see `base_weight_fingerprint`.
    if args.full_finetuning:
        for param in model.parameters():
            param.requires_grad = True
    else:
        for name, param in model.named_parameters():
            if args.lora.enable and "lora" in name:
                param.requires_grad = True
            elif args.user_asr.enable and name.startswith("extra_heads."):
                # The auxiliary head is trained densely: it starts from no pretrained
                # weight of its own, so a low-rank correction on top of a frozen random
                # projection would be meaningless.
                param.requires_grad = True
            elif args.lora.enable and args.lora.ft_embed and "emb" in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
        assert any(p.requires_grad for p in model.parameters()), (
            "nothing is trainable: enable lora, full_finetuning, or user_asr")

    if get_world_size() == 1:
        return model.cuda()

    # Any regime other than full finetuning has mixed requires_grad and therefore needs
    # the extra per-trainability wrap groups, not just LoRA.
    auto_wrap_policy = get_fsdp_policy(not args.full_finetuning)

    main_logger_info(f"Sharding model over {get_world_size()} GPUs ...")

    wrapped_model = FullyShardedDataParallel(
        model,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        auto_wrap_policy=auto_wrap_policy,
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        limit_all_gathers=True,
        device_id=torch.cuda.current_device(),
        sync_module_states=True,
        param_init_fn=param_init_fn,
        use_orig_params=True,
    )

    main_logger_info("Model sharded!")

    log_train_params(wrapped_model)

    return wrapped_model
