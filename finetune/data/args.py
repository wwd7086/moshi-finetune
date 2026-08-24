import logging
from dataclasses import dataclass

from simple_parsing.helpers import Serializable

logger = logging.getLogger("data")


@dataclass()
class DataArgs(Serializable):
    """
     Arguments for data loading. Train and eval data should be jsonl files
    with  "path" and "duration" fields for each audio .wav file.
    """

    train_data: str = ""
    shuffle: bool = False
    eval_data: str = ""
    # Comma-separated path prefixes whose items contribute the user-ASR loss ONLY. Their
    # audio and text still reach the model as input; they simply do not train Moshi's own
    # text and audio rows. Use it for corpora where the main channel is another human
    # rather than an assistant.
    user_asr_only_prefixes: str = ""
