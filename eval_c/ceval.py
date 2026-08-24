#!/usr/bin/env python3
"""THE approach-C iteration harness. Fixed at iteration 0 and not changed afterwards.

Streams the USER channel of a manifest through Moshi + the second text stream exactly the
way `moshi.server --user-asr-second-stream` does, but BATCHED: B files are stepped together
with the shorter ones zero-padded at the end. The transformer is causal and each batch item
carries its own streaming state, so padding at the end cannot reach back into earlier
frames; the only thing batching changes is which random draws Moshi's own (sampled) text and
audio rows get. Batches are therefore FIXED (sorted by duration, chunked) so that every
iteration sees the identical grouping and the comparison stays honest.

Decode-time knobs, all applied to `text_linear2`'s logits just before sampling:
  --pad-bias   subtract this from the logit of the padding token (id 3). 89% of target
               frames are padding, so this is the recall/precision dial.
  --eow-bias   same for the end-of-word token (id 0).
  --temp2/--topk2  sampling on the second stream (default: greedy, temp 0).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, "/home/guest_wenda/moshi-finetune-c")

import numpy as np  # noqa: E402
import sphn  # noqa: E402
import torch  # noqa: E402

from moshi.models import loaders, LMGen  # noqa: E402
from moshi.utils.asr import AsrWordAssembler  # noqa: E402

MOSHI_REPO = "kyutai/moshiko-pytorch-bf16"
TAIL_SILENCE_SEC = 1.0
SPEAKER_USER = "SPEAKER_USER"


def load_manifest(manifest: Path):
    out = []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        p = Path(d["path"])
        if not p.is_absolute():
            p = manifest.parent / p
        out.append((p, float(d["duration"])))
    return out


def reference_words(flac: Path, label: str = SPEAKER_USER):
    info = json.loads(flac.with_suffix(".json").read_text())
    aligns = sorted(info["alignments"], key=lambda a: a[1][0])
    return [w for w, ts, sp in aligns if sp == label]


def read_user(flac: Path, sample_rate: int) -> np.ndarray:
    wav, sr = sphn.read(str(flac), sample_rate=sample_rate)
    assert wav.shape[0] == 2, (flac, wav.shape)
    wav = wav.astype(np.float32)
    pad = np.zeros((wav.shape[0], int(TAIL_SILENCE_SEC * sample_rate)), dtype=np.float32)
    wav = np.concatenate([wav, pad], axis=1)
    return wav[1]


class Decoder:
    """The decode-time knobs on the second text stream, all in one place.

    `proc` is `LMGen.second_text_logits_processor`: it sees `[B, 1, 1, Card]` logits after
    CFG and before sampling. `note` is `LMGen.on_second_text_hook`: it sees the token that
    was actually sampled, which is how the repeat penalty knows what the previous frame
    emitted.
    """

    def __init__(self, pad_bias, eow_bias, repeat_penalty, repeat_window,
                 pad_id, eow_id, device, inword_pad_bias=0.0, continuation=None):
        self.pad_bias = pad_bias
        self.eow_bias = eow_bias
        self.repeat_penalty = repeat_penalty
        self.repeat_window = repeat_window
        self.pad_id = pad_id
        self.eow_id = eow_id
        self.device = device
        # "Finish the word you started": 31% of the substitutions left after the padding
        # bias are one string being a prefix of the other -- "i'm" -> "i'", "smoothies" ->
        # "smooth", "roasting" -> "roast". A word's pieces are always on CONSECUTIVE frames
        # in the target row (`build_token_stream` drains its deque one piece per frame and
        # never pads inside a run), so a truncation is the model choosing to pad in the
        # middle of a run. This applies an extra anti-padding bias exactly when the last
        # thing emitted was a continuation piece, i.e. one that does not open a new word.
        self.inword_pad_bias = inword_pad_bias
        self.continuation = continuation   # bool tensor [Card], or None
        self.hist: torch.Tensor | None = None  # [B, window] of recent emitted tokens
        self.in_word: torch.Tensor | None = None  # [B] bool

    def reset(self, B: int):
        self.hist = torch.full((B, max(self.repeat_window, 1)), -1,
                               dtype=torch.long, device=self.device)
        self.in_word = torch.zeros(B, dtype=torch.bool, device=self.device)

    def active(self) -> bool:
        return (self.pad_bias != 0.0 or self.eow_bias != 0.0
                or self.inword_pad_bias != 0.0
                or (self.repeat_penalty != 0.0 and self.repeat_window > 0))

    def needs_hook(self) -> bool:
        return ((self.repeat_penalty != 0.0 and self.repeat_window > 0)
                or self.inword_pad_bias != 0.0)

    def proc(self, logits: torch.Tensor) -> torch.Tensor:
        if self.pad_bias != 0.0:
            logits[..., self.pad_id] -= self.pad_bias
        if self.eow_bias != 0.0:
            logits[..., self.eow_id] -= self.eow_bias
        if self.inword_pad_bias != 0.0 and self.in_word is not None:
            b = self.in_word.to(logits.dtype) * self.inword_pad_bias
            logits[:, 0, 0, self.pad_id] -= b
            logits[:, 0, 0, self.eow_id] -= b
        if self.repeat_penalty != 0.0 and self.repeat_window > 0 and self.hist is not None:
            flat = logits[:, 0, 0]                       # [B, Card]
            h = self.hist                                # [B, W]
            valid = h >= 0
            safe = h.clamp(min=0)
            pen = torch.zeros_like(flat)
            pen.scatter_(1, safe, valid.to(pen.dtype) * self.repeat_penalty)
            flat -= pen
        return logits

    def note(self, tok: torch.Tensor):
        """`tok` is [B]; only real word pieces are remembered, padding and end-of-word are
        not repeats in any meaningful sense and must stay free to fire every frame."""
        keep = (tok != self.pad_id) & (tok != self.eow_id)
        if self.inword_pad_bias != 0.0 and self.continuation is not None:
            # A run of pieces is "open" while the last emitted piece was a continuation,
            # i.e. one that does not carry the word-start marker. Padding or end-of-word
            # closes it.
            self.in_word = keep & self.continuation[tok.clamp(min=0)]
        if self.repeat_window <= 0 or self.hist is None:
            return
        new = torch.where(keep, tok, torch.full_like(tok, -1))
        if self.repeat_window == 1:
            self.hist[:, 0] = torch.where(keep, new, self.hist[:, 0])
        else:
            rolled = torch.roll(self.hist, 1, dims=1)
            rolled[:, 0] = new
            self.hist = torch.where(keep[:, None], rolled, self.hist)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--pad-bias", type=float, default=0.0)
    ap.add_argument("--eow-bias", type=float, default=0.0)
    ap.add_argument("--repeat-penalty", type=float, default=0.0,
                    help="subtract this from the logit of any word piece emitted in the "
                         "last --repeat-window frames; 100 is effectively a hard mask")
    ap.add_argument("--repeat-window", type=int, default=1)
    ap.add_argument("--inword-pad-bias", type=float, default=0.0,
                    help="extra anti-padding bias applied only while the last emitted "
                         "token was a continuation piece, i.e. mid-word")
    ap.add_argument("--no-depformer-second", action="store_true",
                    help="feed the Depformer Moshi's own text token instead of the muxed "
                         "one, cutting the user stream's route into the audio codebooks")
    ap.add_argument("--temp2", type=float, default=0.0)
    ap.add_argument("--topk2", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42424242)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--delay-frames", type=int, default=None,
                    help="override the ASR delay used to place word timestamps and to "
                         "suppress the first frames; defaults to the checkpoint's config")
    args = ap.parse_args()

    device, dtype = "cuda", torch.bfloat16
    ckpt = Path(args.ckpt)
    ci = loaders.CheckpointInfo.from_hf_repo(
        MOSHI_REPO, config_path=str(ckpt / "config.json"),
        lora_weights=str(ckpt / "lora.safetensors"))
    lm = ci.get_moshi(device=device, dtype=dtype, fuse_lora=True)
    assert lm.predict_second_text_stream, "checkpoint has no second text stream"
    mimi = ci.get_mimi(device=device)
    spm = ci.get_text_tokenizer()

    gen_cfg = dict(ci.lm_gen_config)
    if args.temp2 > 0.0:
        gen_cfg["use_sampling_text2"] = True
        gen_cfg["temp_text2"] = args.temp2
        gen_cfg["top_k_text2"] = args.topk2
    continuation = None
    if args.inword_pad_bias != 0.0:
        # A piece "opens" a word iff its surface form carries sentencepiece's word-start
        # marker. Everything else -- "'", "m", "eries" -- continues the previous one.
        flags = [not spm.id_to_piece(i).startswith("▁") for i in range(lm.text_card)]
        for i in (lm.text_padding_token_id, lm.end_of_text_padding_id):
            flags[i] = False
        continuation = torch.tensor(flags, dtype=torch.bool, device=device)
        print(f"continuation pieces: {int(continuation.sum())}/{lm.text_card}")

    lm_gen = LMGen(lm, **gen_cfg)
    dec = Decoder(args.pad_bias, args.eow_bias, args.repeat_penalty, args.repeat_window,
                  lm.text_padding_token_id, lm.end_of_text_padding_id, device,
                  inword_pad_bias=args.inword_pad_bias, continuation=continuation)
    if dec.active():
        lm_gen.second_text_logits_processor = dec.proc
        if dec.needs_hook():
            lm_gen.on_second_text_hook = dec.note
    if args.no_depformer_second:
        lm_gen.depformer_use_second_text = False

    num_codebooks = lm.num_codebooks - lm.dep_q - 1
    delay_sec = float(ci.stt_config.get("audio_delay_seconds", 0.5))
    delay = args.delay_frames if args.delay_frames is not None else int(
        round(delay_sec * mimi.frame_rate))
    frame_size = int(mimi.sample_rate / mimi.frame_rate)
    max_delay = lm_gen.max_delay

    files = load_manifest(Path(args.manifest))[:args.limit]
    # Deterministic, length-sorted batching: identical grouping every iteration.
    order = sorted(range(len(files)), key=lambda i: (-files[i][1], str(files[i][0])))
    batches = [order[i:i + args.batch_size] for i in range(0, len(order), args.batch_size)]

    print(f"{len(files)} files, {len(batches)} batches of <= {args.batch_size}, "
          f"asr delay {delay} frames, pad_bias {args.pad_bias}, eow_bias {args.eow_bias}, "
          f"repeat_penalty {args.repeat_penalty}/w{args.repeat_window}, "
          f"no_depformer_second {args.no_depformer_second}, gen_cfg {gen_cfg}", flush=True)

    results = [None] * len(files)
    t0 = time.time()
    for bi, idxs in enumerate(batches):
        torch.manual_seed(args.seed + bi)
        waves = [read_user(files[i][0], mimi.sample_rate) for i in idxs]
        nframes = [len(w) // frame_size for w in waves]
        nmax = max(nframes)
        B = len(idxs)
        buf = np.zeros((B, 1, nmax * frame_size), dtype=np.float32)
        for b, w in enumerate(waves):
            buf[b, 0, :nframes[b] * frame_size] = w[:nframes[b] * frame_size]
        user = torch.from_numpy(buf).to(device)

        gpu_moshi, gpu_user = [], []
        dec.reset(B)
        with torch.no_grad(), mimi.streaming(B), lm_gen.streaming(B):
            for f in range(nmax):
                chunk = user[..., f * frame_size:(f + 1) * frame_size]
                codes = mimi.encode(chunk)
                for c in range(codes.shape[-1]):
                    out = lm_gen.step_with_second_text_stream(
                        codes[:, :num_codebooks, c:c + 1])
                    if out is None:
                        continue
                    tok, second = out
                    gpu_moshi.append(tok[:, 0, 0].clone())
                    gpu_user.append(second.clone())
        moshi_ids = torch.stack(gpu_moshi).cpu().numpy()   # [T, B]
        user_ids = torch.stack(gpu_user).cpu().numpy()     # [T, B]

        for b, i in enumerate(idxs):
            n = max(min(nframes[b] - max_delay, moshi_ids.shape[0]), 0)
            words = AsrWordAssembler(delay, mimi.frame_rate)
            pieces, wlist, moshi_pieces = [], [], []
            for k in range(n):
                mt, t = int(moshi_ids[k, b]), int(user_ids[k, b])
                if mt not in (0, 3):
                    moshi_pieces.append(spm.id_to_piece(mt).replace("▁", " "))
                for w in words.step(t, spm.decode):
                    wlist.append([w.text, round(w.start_time, 2), round(w.stop_time, 2)])
                if words.step_idx >= delay and t not in (0, 3):
                    pieces.append(spm.id_to_piece(t).replace("▁", " "))
            results[i] = {
                "path": str(files[i][0]), "duration": files[i][1],
                "ref": reference_words(files[i][0]),
                "hyp": "".join(pieces).strip(),
                "words": wlist,
                "moshi_text": "".join(moshi_pieces).strip(),
            }
        print(f"  batch {bi + 1}/{len(batches)}  {time.time() - t0:.0f}s", flush=True)

    meta = {
        "model": f"moshi+second-stream {args.ckpt}",
        "mode": "C", "manifest": args.manifest, "asr_delay_frames": delay,
        "batch_size": args.batch_size, "pad_bias": args.pad_bias,
        "eow_bias": args.eow_bias, "temp2": args.temp2, "topk2": args.topk2,
        "repeat_penalty": args.repeat_penalty, "repeat_window": args.repeat_window,
        "inword_pad_bias": args.inword_pad_bias,
        "no_depformer_second": args.no_depformer_second,
        "seed": args.seed, "lm_gen_config": gen_cfg,
        "wall_seconds": round(time.time() - t0, 1),
        "audio_seconds": round(sum(d for _, d in files), 1),
    }
    Path(args.out).write_text(json.dumps({"meta": meta, "results": results}, indent=1))
    print(f"wrote {args.out}  ({meta['wall_seconds']}s for {meta['audio_seconds']}s audio, "
          f"{meta['audio_seconds'] / max(meta['wall_seconds'], 1e-9):.1f}x realtime)")


if __name__ == "__main__":
    main()
