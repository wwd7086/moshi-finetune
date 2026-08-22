import dataclasses
import logging
import os
import pprint
import shutil
from contextlib import ExitStack
from pathlib import Path

import fire
import torch.cuda
import torch.distributed as dist
from torch.optim import AdamW, lr_scheduler

# from torch.profiler import ProfilerActivity, profile

from finetune.args import TrainArgs
from finetune.checkpointing import Checkpointer
from finetune.data.data_loader import build_data_loader
from finetune.data.interleaver import InterleavedTokenizer, Interleaver
from finetune.distributed import (
    BACKEND,
    avg_aggregate,
    get_rank,
    get_world_size,
    is_torchrun,
    set_device,
)
from finetune.eval import evaluate
from finetune.loss import compute_loss_with_mask, compute_user_asr_loss
from finetune.mixed_precision import (
    downcast_mixed_precision,
    prepare_mixed_precision,
    upcast_mixed_precision,
)
from finetune.monitoring.metrics_logger import (
    MetricsLogger,
    eval_log_msg,
    get_eval_logs,
    get_train_logs,
    train_log_msg,
)
from finetune.monitoring.utils import set_logger
from finetune.utils import TrainState, logged_closing, set_random_seed
from finetune.wrapped_model import base_weight_fingerprint, get_fsdp_model
from moshi.models import loaders

logger = logging.getLogger("train")


def main_logger_info(message: str) -> None:
    if get_rank() == 0:
        logger.info(message)


def train(config: str):
    args: TrainArgs = TrainArgs.load(config, drop_extra_fields=False)
    set_logger(logging.INFO)

    with ExitStack() as exit_stack:
        _train(args, exit_stack)
    logger.info("Closed everything!")


def _train(args: TrainArgs, exit_stack: ExitStack):
    # 1. Initial setup and checks
    set_random_seed(args.seed)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    # Init NCCL
    if "LOCAL_RANK" in os.environ:
        set_device()
        logger.info("Going to init comms...")

        dist.init_process_group(backend=BACKEND)
    else:
        logger.error(
            "PyTorch environment is not correctly initialized. This message should only be displayed when testing."
        )

    # 2. Init run dir
    main_logger_info(f"Run dir: {args.run_dir}")
    run_dir = Path(args.run_dir)

    if is_torchrun():
        if run_dir.exists() and not args.overwrite_run_dir:
            raise RuntimeError(
                f"Run dir {run_dir} already exists. Make sure to either rename `run_dir` or remove {run_dir}."
            )
        elif run_dir.exists():
            main_logger_info(f"Removing run dir {run_dir}...")
            shutil.rmtree(run_dir)

    if args.full_finetuning:
        assert not args.lora.enable, "LoRA should not be enabled for full finetuning."
    elif not args.lora.enable:
        # FROZEN TRUNK. With neither full finetuning nor LoRA there has to be something
        # else to train, and the auxiliary user-ASR head is the only such thing: every
        # base weight stays exactly as the pretrained checkpoint had it.
        assert args.user_asr.enable, (
            "Neither `full_finetuning` nor `lora.enable` is set, so the only trainable "
            "tensor would be the user-ASR head -- but `user_asr.enable` is false, which "
            "leaves nothing to train."
        )

    dist.barrier()
    run_dir.mkdir(exist_ok=True, parents=True)

    args_path = run_dir / "args.yaml"
    if not args_path.exists():
        args.save(args_path)

    main_logger_info(f"TrainArgs: {pprint.pformat(dataclasses.asdict(args))}")

    # 3. Get loggers
    metrics_logger: MetricsLogger = MetricsLogger(
        run_dir,
        tag="train",
        is_master=get_rank() == 0,
        wandb_args=args.wandb,
        config=dataclasses.asdict(args),
    )
    exit_stack.enter_context(logged_closing(metrics_logger, "metrics_logger"))

    eval_logger: MetricsLogger = MetricsLogger(
        run_dir,
        tag="eval",
        is_master=get_rank() == 0,
        wandb_args=args.wandb,
        config=dataclasses.asdict(args),
    )
    exit_stack.enter_context(logged_closing(eval_logger, "eval_logger"))

    # 4.1 Load function calling audio encoder and tokenizer
    main_logger_info("Loading Mimi and Moshi...")
    checkpoint_info = loaders.CheckpointInfo.from_hf_repo(
        hf_repo=args.moshi_paths.hf_repo_id,
        moshi_weights=args.moshi_paths.moshi_path,
        mimi_weights=args.moshi_paths.mimi_path,
        tokenizer=args.moshi_paths.tokenizer_path,
        config_path=args.moshi_paths.config_path,
    )

    # A COPY. This dict is only the config written next to the checkpoint; `loaders._lm_kwargs`
    # is a module-level global and `get_moshi_lm` falls back to it when a repo has no
    # config.json, so mutating it in place edits the kwargs the model is built from --
    # anything added here would be forwarded straight into StreamingTransformerLayer.
    lm_config = dict(
        loaders._lm_kwargs
        if checkpoint_info.raw_config is None
        else checkpoint_info.raw_config
    )
    lm_config["lora"] = args.lora.enable
    lm_config["lora_rank"] = args.lora.rank
    lm_config["lora_scaling"] = args.lora.scaling
    if args.user_asr.enable:
        # Recorded in the checkpoint's config.json so that inference can rebuild the same
        # architecture straight from it:
        #   python -m moshi.server --config-path <ckpt>/config.json \
        #       --lora-weight <ckpt>/lora.safetensors --user-asr-head
        lm_config["extra_heads_num_heads"] = 1
        lm_config["extra_heads_dim"] = lm_config["text_card"]
        # `stt_config` is popped out of the config by `CheckpointInfo.from_hf_repo` and
        # never reaches `LMModel.__init__` (which forwards unknown kwargs straight into
        # StreamingTransformer), so it is the right place for the head's metadata. It is
        # also exactly where the server already looks for `audio_delay_seconds`.
        lm_config["stt_config"] = {
            "user_asr_head": True,
            "audio_delay_seconds": args.user_asr.delay_sec,
            "speaker_label": args.user_asr.speaker_label,
        }

    mimi = checkpoint_info.get_mimi(device="cuda")
    mimi.eval()
    for p in mimi.parameters():
        p.requires_grad = False

    # 4.2 Load and shard model, prepare interleaver for audio/text tokens.
    model = get_fsdp_model(args, checkpoint_info)

    # Evidence, not assertion: hash every non-head parameter now, and again at the end.
    # If the trunk is really frozen the two digests are equal to the byte.
    trunk_frozen = not args.full_finetuning and not args.lora.enable
    fingerprint_before = None
    if trunk_frozen:
        fingerprint_before, n_base = base_weight_fingerprint(model)
        main_logger_info(
            f"frozen trunk: sha256 of {n_base:,} base parameters before training = "
            f"{fingerprint_before}"
        )

    spm = checkpoint_info.get_text_tokenizer()

    interleaver = Interleaver(
        spm,
        mimi.frame_rate,
        model.text_padding_token_id,
        model.end_of_text_padding_id,
        model.zero_token_id,
        keep_main_only=True,
    )
    user_interleaver = None
    if args.user_asr.enable:
        # Approach B. Same tokenizer, same frame rate, same special tokens -- only the
        # speaker kept differs, plus a NEGATIVE `audio_delay` which shifts the user text
        # LATE by `delay_sec` so the head at frame t emits what was said at t - delay_sec
        # and has that much right context to do it with.
        user_interleaver = Interleaver(
            spm,
            mimi.frame_rate,
            model.text_padding_token_id,
            model.end_of_text_padding_id,
            model.zero_token_id,
            keep_main_only=True,
            main_speaker_label=args.user_asr.speaker_label,
            audio_delay=-args.user_asr.delay_sec,
        )
    interleaved_tokenizer = InterleavedTokenizer(
        mimi, interleaver, duration_sec=args.duration_sec,
        user_interleaver=user_interleaver,
    )

    # 5. Load data loaders
    data_loader = build_data_loader(
        instruct_tokenizer=interleaved_tokenizer,
        args=args.data,
        batch_size=args.batch_size,
        seed=args.seed,
        rank=get_rank(),  # DDP rank
        world_size=get_world_size(),  # DDP world_size
        is_eval=False,
    )

    def make_eval_data_loader():
        # Rebuilt for every evaluation on purpose. `build_data_loader` is a generator over
        # a FINITE dataset when `is_eval=True`, so a single instance is exhausted by the
        # first `evaluate()` call and every later one would see zero batches and divide by
        # zero when averaging.
        return build_data_loader(
            instruct_tokenizer=interleaved_tokenizer,
            args=args.data,
            batch_size=args.batch_size,
            seed=None,
            rank=get_rank(),  # DDP rank
            world_size=get_world_size(),  # DDP world_size
            is_eval=True,
        )

    # 6. Load model
    # Define mixed precision
    param_dtype = getattr(torch, args.param_dtype)
    optim_dtype = torch.float32

    assert args.lora is not None, "`args.lora` should be set to a valid value."

    # 7. Load optimizer
    head_lr = args.optim.head_lr
    if args.user_asr.enable and head_lr is not None and head_lr != args.optim.lr:
        trunk_params, head_params = [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            (head_params if "extra_heads." in name else trunk_params).append(param)
        assert head_params, "user_asr is enabled but no head parameter is trainable"
        # With a frozen trunk `trunk_params` is empty. An empty param group is legal but
        # pointless, and it would put a second entry in `scheduler.get_last_lr()` that the
        # logger then reports as a trunk learning rate that nothing is using.
        param_groups = [{"params": head_params, "lr": head_lr}]
        max_lr = [head_lr]
        if trunk_params:
            param_groups.insert(0, {"params": trunk_params, "lr": args.optim.lr})
            max_lr.insert(0, args.optim.lr)
        main_logger_info(
            f"optimizer: {sum(p.numel() for p in trunk_params):,} trunk (LoRA) params at "
            f"lr {args.optim.lr:.1e}, {sum(p.numel() for p in head_params):,} head params "
            f"at lr {head_lr:.1e}"
        )
    else:
        param_groups = model.parameters()
        max_lr = args.optim.lr

    optimizer = AdamW(
        param_groups,
        lr=args.optim.lr,
        betas=(0.9, 0.95),
        eps=1e-08,
        weight_decay=args.optim.weight_decay,
    )

    scheduler = lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lr,
        total_steps=args.max_steps,
        pct_start=args.optim.pct_start,
    )

    state = TrainState(args.max_steps)

    # 8. Initialize checkpointer
    if args.do_ckpt:
        checkpointer = Checkpointer(
            model=model,
            state=state,
            config=lm_config,
            run_dir=run_dir,
            optimizer=optimizer,
            num_ckpt_keep=args.num_ckpt_keep,
            full_finetuning=args.full_finetuning,
        )
    # 9. Prepare mixed precision
    prepare_mixed_precision(
        model.parameters(), param_dtype=param_dtype, optim_dtype=optim_dtype
    )

    # 11. train!
    model.train()
    torch.cuda.empty_cache()

    while state.step < args.max_steps:
        state.start_step()
        is_last_step = state.step == args.max_steps

        optimizer.zero_grad()

        loss = torch.tensor([0.0], device="cuda")
        text_loss_acc = torch.tensor([0.0], device="cuda")
        audio_loss_acc = torch.tensor([0.0], device="cuda")
        user_loss_acc = torch.tensor([0.0], device="cuda")
        n_batch_tokens: int = 0
        n_real_tokens: int = 0
        n_user_target_frames: int = 0

        for i in range(args.num_microbatches):
            batch = next(data_loader)
            codes = batch.codes

            condition_tensors = None
            if batch.condition_attributes is not None:
                condition_tensors = model.condition_provider.prepare(
                    batch.condition_attributes
                )

            # forward / backward
            output = model(codes=codes, condition_tensors=condition_tensors)
            text_loss = compute_loss_with_mask(
                output.text_logits,
                codes[:, : model.audio_offset],
                output.text_mask,
                mode="text",
                text_padding_weight=args.text_padding_weight,
                text_padding_ids={
                    model.text_padding_token_id,
                    model.end_of_text_padding_id,
                },
            )
            audio_loss = compute_loss_with_mask(
                output.logits,
                codes[:, model.audio_offset : model.audio_offset + model.dep_q],
                output.mask,
                mode="audio",
                first_codebook_weight_multiplier=args.first_codebook_weight_multiplier,
            )

            mb_loss = text_loss + audio_loss
            user_loss = None
            if args.user_asr.enable:
                assert batch.user_text is not None, (
                    "user_asr is enabled but the loader produced no user text row"
                )
                assert output.extra_heads_logits is not None, (
                    "user_asr is enabled but the model has no extra head"
                )
                user_loss, user_target_mask = compute_user_asr_loss(
                    output.extra_heads_logits[0],
                    batch.user_text,
                    output.extra_heads_mask,
                    zero_token_id=model.zero_token_id,
                    padding_ids={
                        model.text_padding_token_id,
                        model.end_of_text_padding_id,
                    },
                    padding_weight=args.user_asr.padding_weight,
                )
                mb_loss = mb_loss + args.user_asr.loss_weight * user_loss
                n_user_target_frames += int(torch.sum(user_target_mask).item())
            mb_loss.backward()

            loss += mb_loss.detach()
            text_loss_acc += text_loss.detach()
            audio_loss_acc += audio_loss.detach()
            if user_loss is not None:
                user_loss_acc += user_loss.detach()
            n_batch_tokens += output.text_mask.numel() + output.mask.numel()
            n_real_tokens += (
                torch.sum(output.text_mask).item() + torch.sum(output.mask).item()
            )

            if i < args.num_microbatches - 1:
                # synchronize CUDA to re-run backward
                assert args.num_microbatches > 1  # should not happen
                torch.cuda.synchronize()

        if args.num_microbatches > 1:
            loss /= args.num_microbatches
            text_loss_acc /= args.num_microbatches
            audio_loss_acc /= args.num_microbatches
            user_loss_acc /= args.num_microbatches
            for p in model.parameters():
                if p.requires_grad:
                    assert p.grad is not None
                    p.grad.div_(args.num_microbatches)

        # upcast params for optimizer update
        upcast_mixed_precision(model.parameters(), optim_dtype=optim_dtype)

        # clip grad norm
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_norm)

        # optimizer step
        optimizer.step()

        # downcast params for forward & backward
        downcast_mixed_precision(model.parameters(), param_dtype=param_dtype)

        last_lrs = scheduler.get_last_lr()
        last_lr = last_lrs[0]
        scheduler.step()

        # Host sync
        loss_item = loss.item()
        avg_loss = avg_aggregate(loss_item)
        avg_text_loss = avg_aggregate(text_loss_acc.item())
        avg_audio_loss = avg_aggregate(audio_loss_acc.item())
        avg_user_loss = avg_aggregate(user_loss_acc.item())

        if args.do_eval and (
            (args.eval_freq > 0 and state.step % args.eval_freq == 0) or is_last_step
        ):
            # write perplexity to state
            evaluate(model, make_eval_data_loader(), state, args)

            eval_logs = get_eval_logs(
                state.step,
                avg_loss,
                state.this_eval_perplexity,
                state.this_eval_loss,
                state.this_text_loss,
                state.this_audio_loss,
            )
            if args.user_asr.enable and state.this_user_asr_loss is not None:
                eval_logs["user_asr_eval_loss"] = state.this_user_asr_loss

            main_logger_info(eval_log_msg(eval_logs))
            eval_logger.log(eval_logs, step=state.step)

        # Timing
        state.end_step(n_batch_tokens)

        if state.step % args.log_freq == 0:
            train_logs = get_train_logs(
                state,
                avg_loss,
                n_real_tokens,
                last_lr,
                torch.cuda.max_memory_allocated(),
                torch.cuda.memory_allocated(),
                args,
            )
            # The three components are reported separately: the text and audio terms are
            # kept in the objective purely as regularisers on the trunk, and drift in
            # either of them is the thing that would make approach B unshippable.
            if len(last_lrs) > 1:
                train_logs["head_lr"] = last_lrs[-1]
            train_logs["text_loss"] = avg_text_loss
            train_logs["audio_loss"] = avg_audio_loss
            if args.user_asr.enable:
                train_logs["user_asr_loss"] = avg_user_loss
                train_logs["user_asr_target_frames"] = n_user_target_frames
            main_logger_info(
                train_log_msg(state, logs=train_logs, loss=avg_loss)
                + f" - text: {avg_text_loss:.3f} - audio: {avg_audio_loss:.3f}"
                + (f" - user_asr: {avg_user_loss:.3f}" if args.user_asr.enable else "")
            )
            metrics_logger.log(train_logs, step=state.step)

        if args.do_ckpt and (
            (args.ckpt_freq > 0 and state.step % args.ckpt_freq == 0) or is_last_step
        ):
            checkpointer.save_checkpoint(
                save_only_lora=not args.full_finetuning and args.save_adapters,
                dtype=param_dtype,
            )

    if trunk_frozen:
        fingerprint_after, _ = base_weight_fingerprint(model)
        main_logger_info(
            f"frozen trunk: sha256 of base parameters after training  = {fingerprint_after}"
        )
        assert fingerprint_after == fingerprint_before, (
            "THE TRUNK MOVED. Every base parameter was supposed to be frozen but the "
            f"digest changed: {fingerprint_before} -> {fingerprint_after}. Any result "
            "from this run about leaving Moshi untouched is void."
        )
        main_logger_info(
            "frozen trunk VERIFIED: base weights are bit-identical before and after "
            f"{args.max_steps} steps."
        )

    main_logger_info("done!")


if __name__ == "__main__":
    """See README.md for usage."""
    fire.Fire(train)
