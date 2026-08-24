import logging
import os
from dataclasses import dataclass, field

from simple_parsing.helpers import Serializable

from .data.args import DataArgs


@dataclass
class LoraArgs(Serializable):
    enable: bool = False
    rank: int = 64
    scaling: float = 2.0
    ft_embed: bool = False

    def __post_init__(self) -> None:
        if self.enable:
            assert self.rank > 0
            assert self.scaling > 0.0


@dataclass
class UserAsrArgs(Serializable):
    """Training a transcript of the USER alongside Moshi's own inner monologue.

    Two shapes, selected by `mode`:

    "head" (approach B)
        `LMModel.extra_heads[0]`, a bias-free Linear(dim -> text_card) applied to
        `transformer_out`. Nothing it produces is fed back into the model, so Moshi's own
        generation path is bit-identical with and without it -- and, for the same reason,
        it has no idea what it emitted on the previous frame.

    "second_stream" (approach C)
        A real second text stream. The token is sampled from a dedicated `text_linear2`
        projection, muxed together with Moshi's own text token into the single text row,
        and read back apart by the demuxing `text_emb` at the next frame. That gives the
        user side autoregressive context -- which is precisely what "head" lacks -- at the
        cost of putting a possibly-wrong ASR token into Moshi's own input.
    """

    enable: bool = False
    mode: str = "head"
    # Seconds the user text is shifted LATE relative to the user audio, i.e. the head at
    # frame t emits the word-piece spoken at t - delay_sec. Matches `stt-1b-en_fr`'s
    # `audio_delay_seconds = 0.5`, and is the value the staged-data alignment check used.
    delay_sec: float = 0.5
    speaker_label: str = "SPEAKER_USER"
    # Weight of the loss on this head, relative to the (kept) text and audio losses.
    loss_weight: float = 1.0
    # Down-weighting of the padding / end-of-padding frames of the user text row, exactly
    # as `text_padding_weight` does for Moshi's own text row.
    padding_weight: float = 0.5
    # Warm-start the head (or, in "second_stream" mode, `text_linear2`) from the model's
    # own `text_linear`, which already maps trunk states onto this very vocabulary. Random
    # init also works but converges far slower.
    init_from_text_linear: bool = True
    # Distillation targets. When set, the user text row is read verbatim from
    # `<row_dir>/<flac stem>.arow.npy` -- one int16 token per Mimi frame, as produced by
    # `label_a.py` from `kyutai/stt-1b-en_fr` -- instead of being built by the
    # `Interleaver` from Whisper word alignments. The teacher emits on exactly this frame
    # grid with exactly this 0.5 s delay, so no timestamp is re-quantised, and the target
    # becomes a sequence the student can reproduce frame for frame.
    row_dir: str | None = None

    def __post_init__(self):
        assert self.mode in ("head", "second_stream"), self.mode


@dataclass
class OptimArgs(Serializable):
    lr: float = 1e-4
    weight_decay: float = 0.1
    pct_start: float = 0.05
    # Separate learning rate for the auxiliary user-ASR head. The head has to move a long
    # way (it starts as a copy of `text_linear` and must learn to describe a different
    # speaker) while the trunk must move as little as possible, because every bit of trunk
    # drift shows up in Moshi's own speech and monologue. `None` means "same as lr".
    head_lr: float | None = None


@dataclass
class WandbArgs(Serializable):
    project: str | None = None  # Fill this argument to use wandb.
    offline: bool = False
    key: str | None = None
    run_name: str | None = None

    def __post_init__(self) -> None:
        if self.project is not None:
            try:
                import wandb  # noqa: F401
            except ImportError:
                raise ImportError(
                    "`wandb` not installed. Either make sure `wandb` is installed or set `wandb:project` to None."
                )

            if len(self.project) == 0:
                raise ValueError("`wandb.project` must not be an empty string.")


@dataclass
class ModelPaths(Serializable):
    hf_repo_id: str | None = "kyutai/moshiko-pytorch-bf16"
    mimi_path: str | None = None
    moshi_path: str | None = None
    tokenizer_path: str | None = None
    config_path: str | None = None

    def __post_init__(self) -> None:
        if self.hf_repo_id is not None and self.config_path is None:
            print(
                "Warning: `hf_repo_id` is set but `config_path` is None. "
                "This will load default models."
            )


@dataclass
class TrainArgs(Serializable):
    data: DataArgs

    run_dir: str  # Path to the directory where everything will be saved. It needs to be empty.
    # Name of the wandb run, if None it will be set to the name of the run_dir.
    moshi_paths: ModelPaths = field(default_factory=ModelPaths)
    first_codebook_weight_multiplier: float = 1.0
    text_padding_weight: float = 0.5

    optim: OptimArgs = field(default_factory=OptimArgs)
    user_asr: UserAsrArgs = field(default_factory=UserAsrArgs)
    seed: int = 0
    # Number of steps to accumulate gradients before doing an optimizer step.
    num_microbatches: int = 1

    duration_sec: float = 10
    batch_size: int = 1
    max_norm: float = 1.0  # Gradient clipping.
    max_steps: int = 100  # Number of training steps.
    log_freq: int = 1  # Number of steps between each logging.

    # Number of steps between each checkpoint saving. If inferior to 1, only the last checkpoint will be saved.
    ckpt_freq: int = 0
    save_adapters: bool = True
    # If False, no checkpoints will be saved. This is useful for development.
    do_ckpt: bool = True
    num_ckpt_keep: int | None = 3
    eval_freq: int = 0
    do_eval: bool = False

    # Efficiency
    # Determines whether gradient checkpointing should be utilized or not
    # during the training process. Gradient checkpointing can be beneficial in
    # reducing memory usage at the cost of slightly longer training times.
    gradient_checkpointing: bool = True

    world_size: int | None = field(init=False, default=None)

    # logging
    wandb: WandbArgs = field(default_factory=WandbArgs)

    # LoRA
    lora: LoraArgs | None = field(default_factory=LoraArgs)
    full_finetuning: bool = False

    param_dtype: str = "bfloat16"

    overwrite_run_dir: bool = False

    def __post_init__(self) -> None:
        assert getattr(self, "world_size", None) is None
        self.world_size = int(os.environ.get("WORLD_SIZE", -1))

        if self.wandb.offline:
            command = f"cd {self.run_dir}; wandb sync --sync-all"
            logging.info(f"to sync wandb offline, run: {command}")

        assert self.num_microbatches >= 1

        assert self.num_ckpt_keep is None or self.num_ckpt_keep >= 1

        if not self.save_adapters:
            logging.warning(
                "You have disabled `save_adapters` and are thus merging the "
                "trained LoRA checkpoint into the base model upon checkpointing. "
                "This might lead to OOM errors - make sure you have enough CPU "
                "and GPU memory."
            )
