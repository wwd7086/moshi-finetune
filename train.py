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
from finetune.user_asr import second_stream_kwargs, user_asr_logits
from finetune.utils import TrainState, logged_closing, set_random_seed
from finetune.wrapped_model import get_fsdp_model, is_fast_second_stream_param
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
    else:
        assert args.lora.enable, "LoRA should be enabled for partial finetuning"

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
    if args.user_asr.enable and args.user_asr.mode == "head":
        # Recorded in the checkpoint's config.json so that inference can rebuild the same
        # architecture straight from it:
        #   python -m moshi.server --config-path <ckpt>/config.json \
        #       --lora-weight <ckpt>/lora.safetensors --user-asr-head
        lm_config["extra_heads_num_heads"] = 1
        lm_config["extra_heads_dim"] = lm_config["text_card"]
    if args.user_asr.enable and args.user_asr.mode == "second_stream":
        # Same idea for approach C:
        #   python -m moshi.server --config-path <ckpt>/config.json \
        #       --lora-weight <ckpt>/lora.safetensors --user-asr-second-stream
        lm_config["demux_second_text_stream"] = True
        lm_config["predict_second_text_stream"] = True
    if args.user_asr.enable:
        # `stt_config` is popped out of the config by `CheckpointInfo.from_hf_repo` and
        # never reaches `LMModel.__init__` (which forwards unknown kwargs straight into
        # StreamingTransformer), so it is the right place for the user-ASR metadata. It is
        # also exactly where the server already looks for `audio_delay_seconds`.
        lm_config["stt_config"] = {
            "user_asr_head": args.user_asr.mode == "head",
            "user_asr_second_stream": args.user_asr.mode == "second_stream",
            "audio_delay_seconds": args.user_asr.delay_sec,
            "speaker_label": args.user_asr.speaker_label,
        }

    mimi = checkpoint_info.get_mimi(device="cuda")
    mimi.eval()
    for p in mimi.parameters():
        p.requires_grad = False

    # 4.2 Load and shard model, prepare interleaver for audio/text tokens.
    model = get_fsdp_model(args, checkpoint_info)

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
        # Same tokenizer, same frame rate, same special tokens -- only the speaker kept
        # differs, plus a NEGATIVE `audio_delay` which shifts the user text LATE by
        # `delay_sec` so that frame t emits what was said at t - delay_sec and has that much
        # right context to do it with. Identical for approach B and approach C: C needs no
        # new data, only the same row fed differently.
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
        user_row_dir=args.user_asr.row_dir if args.user_asr.enable else None,
        user_row_delay_frames=int(round(args.user_asr.delay_sec * mimi.frame_rate)),
        user_asr_only_prefixes=tuple(
            p for p in args.data.user_asr_only_prefixes.split(",") if p),
    )
    if args.data.user_asr_only_prefixes:
        main_logger_info(
            f"user-ASR-only sources (their audio and text reach the model as input but do "
            f"NOT train Moshi's own rows): {args.data.user_asr_only_prefixes}")
    if args.user_asr.enable and args.user_asr.row_dir:
        main_logger_info(
            f"user text row read from precomputed teacher rows in "
            f"{args.user_asr.row_dir} (the `Interleaver` over Whisper alignments is "
            f"bypassed for the user side; Moshi's own text row is unaffected)")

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

        def is_head(name: str) -> bool:
            # Approach B: the read-out head. Approach C: the second stream's OUTPUT
            # projection and the `out2` input projections -- the parameters that start from
            # nothing. `out1` deliberately stays in the trunk group: it sits on the path the
            # pretrained embedding already takes, and moving it fast would move Moshi's own
            # text embedding with it.
            if "extra_heads." in name:
                return True
            return is_fast_second_stream_param(name)

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            (head_params if is_head(name) else trunk_params).append(param)
        assert head_params, "user_asr is enabled but no head parameter is trainable"
        param_groups = [
            {"params": trunk_params, "lr": args.optim.lr},
            {"params": head_params, "lr": head_lr},
        ]
        max_lr = [args.optim.lr, head_lr]
        main_logger_info(
            f"optimizer: {sum(p.numel() for p in trunk_params):,} trunk params (LoRA, plus "
            f"the identity-initialised `out1` in second_stream mode) at "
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

            # forward / backward. In approach C the user text row is ALSO an input: it
            # is muxed into the text row inside `forward` (on a copy, so `codes` below still
            # holds the un-muxed targets) and the model is teacher-forced on it.
            output = model(codes=codes, condition_tensors=condition_tensors,
                           **second_stream_kwargs(args, batch))
            if batch.moshi_loss is not None and not bool(batch.moshi_loss.all()):
                # Items from a corpus with no assistant on the main channel: keep them out
                # of Moshi's own text and audio losses. The user-ASR loss below is
                # untouched, which is the whole point of including them.
                keep = batch.moshi_loss.to(output.text_mask.device)[:, None, None]
                output.text_mask = output.text_mask & keep
                output.mask = output.mask & keep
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
                user_logits, user_valid = user_asr_logits(args, output)
                user_loss, user_target_mask = compute_user_asr_loss(
                    user_logits,
                    batch.user_text,
                    user_valid,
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

    main_logger_info("done!")


if __name__ == "__main__":
    """See README.md for usage."""
    fire.Fire(train)
