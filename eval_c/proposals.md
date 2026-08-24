# Approach C — iteration plan

Objective: raise agreement-with-Whisper-pseudo-labels (no-fillers + repeats-collapsed) on
the held-out set from **0.803** toward approach A's **0.970**. Written before running the
experiments, so the plan is inspectable rather than reconstructed.

## Protocol (fixed at iteration 0, not changed afterwards)

* **Split.** The 118 eval files, sorted by path, alternating index → `dev.jsonl` (59 files,
  2791.5 s) and `test.jsonl` (59 files, 2802.3 s). Every tuning decision is made on dev.
  Test is decoded only for the baseline and for the final recipe.
* **Harness.** `ceval.py` — the same streaming path `moshi.server --user-asr-second-stream`
  runs, but batched 8 files at a time with fixed, length-sorted batches. The transformer is
  causal and each batch item has its own streaming state, so end-padding cannot reach
  backwards; the only thing batching changes is which random draws Moshi's *own* sampled
  text and audio rows get, and that is held constant by fixing the grouping and the seed.
  12× realtime, so a dev decode is ~3.5 min instead of ~13.
* **Scorer.** `cscore.py`, which imports `norm` / `collapse_repeats` / `levenshtein` /
  `compare` from the approach-C report's `score.py` rather than reimplementing them, so a
  number here is directly comparable to the 0.803 this loop starts from. Reported fields,
  identical every iteration: agreement raw / no-fillers / no-fillers+collapsed, with
  substitutions, deletions and insertions for each, repeat rate, and hyp/ref length ratio.
* **Never WER.** The references are Whisper-medium output, the split leaks into training,
  and Whisper's disfluency conventions are baked in. Everything is *agreement*.
* **Plateau.** Stop when three consecutive iterations fail to beat the best dev score by
  more than 0.005.

## What the starting diagnostics actually say

Three things shape the ranking below.

1. **The word-level gap is deletions**: 415 sub / 515 del / 62 ins (no-fillers+collapsed)
   against A's 42 / 94 / 15. The hypothesis is ~91% as long as the reference.
2. **But the frame-level story is not silence.** `stream_diag.json` records 1670 emissions
   against 1803 target word frames — 0.93 emissions per target word frame. C emits roughly
   the right *number* of tokens; only 11% land on the exact target frame in streaming
   versus 85% teacher-forced. That collapse is largely a *timing* artefact: once the model
   emits a piece one frame off, its own history is offset and every later frame mismatches
   the ground-truth row position. The honest damage is the 0.804 → 0.841 word-level gap.
   So the objective should be read as "the right words, in the wrong places, with some
   dropped", not "a model that refuses to speak".
3. **The loss plateau is a schedule artefact, not a data ceiling.** The cosine schedule
   drove `lr` to 8e-12 by step 600. "No improvement in the last 200 steps" is what a
   schedule that has finished looks like. This does *not* license "just train longer" as a
   separate idea, but it does mean the **learning rate** is a live variable that has never
   been tuned for C — the trunk sits at `2e-6`, inherited from B.

## Ranked proposals

Ordered by expected payoff per hour. Decode-only experiments cost ~3.5 min of GPU; a
retrain costs ~3.5 h (600 steps at 19 s/step), and two can run concurrently, one per card.

### 1. Padding-logit bias sweep — decode-only, ~3.5 min per point
**Mechanism.** 89% of target frames are padding, so `text_linear2`'s softmax has an
enormous prior on token 3 and needs a large margin before it will emit. Subtracting a
constant δ from logit[3] shifts the emit/stay-silent decision boundary along exactly one
axis, converting deletions into emissions. This is the cheap approximation of proposal 8
(a separate speak-now gate).
**Why C can afford it and B could not.** B had no feedback: pushing it to emit produced the
same word on every frame it was confident (repeat rate 0.336). C's token is muxed back into
the text row, so the trunk knows it already said the word — its repeat rate is 0.063.
**Risk.** Over-emission, and every spurious token is fed back and can derail the trunk.
Sweep δ ∈ {0.5, 1, 2, 3, 4, 6} and take the dev optimum; report the whole curve, since the
shape (how fast insertions grow) is the transferable finding, not the argmax.

### 2. Repeat suppression at decode — decode-only, ~3.5 min
**Mechanism.** 6.3% of emitted tokens are immediate repeats. The scorer already collapses
those, so removing them cannot help the metric *directly* — but a repeat is also **fed back
into the trunk**, where it is a lie about what the user said and plausibly the thing that
knocks the stream off its timeline (see diagnostic 2). Masking the previous non-padding
token at the next frame is a one-line decode rule that tests whether repeats are a symptom
or a cause. Pairs naturally with 1: a padding bias makes repeats more likely, so the two
knobs should be swept together at the end.

### 3. Approach-A distillation of the *training* targets — ~1 h to label + 3.5 h to train
**Mechanism, and why this is the highest ceiling here.** C's target row is built by
`Interleaver` from Whisper-timestamped word alignments, shifted late by 0.5 s. Whisper's
word timings are not on Mimi's 12.5 Hz grid and are not what a frame-synchronous model can
actually produce; sloppy target *timing* is precisely the defect that yields a model whose
words are right but whose frames are wrong — diagnostic 2. Approach A (`stt-1b-en_fr`)
emits a token per Mimi frame on the identical grid with the identical 0.5 s delay, and
scores 0.970. Running A over the 29.2 h of training audio produces a target row that is,
frame for frame, *exactly* a sequence C can imitate. C then becomes a distillation of A and
its ceiling becomes A's, not Whisper's.
**Secondary benefit.** It breaks the ~7.2 h supervision ceiling for any *unlabelled*
two-channel audio the data agent finds, with no transcript needed.
**Risk.** The eval reference is Whisper, so training on A's labels moves C's *conventions*
away from the yardstick. The metric strips fillers, which is the largest single convention
difference (A vs Whisper is 0.971 no-fillers, 0.936 raw), so most of that is already
neutralised — but this must be reported honestly, and a mixed target (A timing, Whisper
wording) is the fallback if the convention shift costs more than the timing gain.
**Engineering.** Needs a path in the data loader that reads a precomputed per-frame token
row instead of running the `Interleaver`. Moderate.

### 4. `padding_weight: 0.1` retrain — ~3.5 h
**Mechanism.** C inherited 0.5 from B, where it was never tuned for a stream that can
remember. B's ablation at 0.1 lifted word-frame recall 0.52 → 0.685 and cut
padding-answers 33% → 8%, but over-emitted 2.1× because it had no way to know it had
already spoken. C has exactly that mechanism. This is the training-time version of
proposal 1, and running both tells us whether the silence prior is better fixed in the
objective or at decode time — a genuinely useful thing to know before scaling.
**Risk.** Over-emission again, this time baked in and not tunable at decode.

### 5. Trunk learning rate — ~3.5 h
**Mechanism.** `lr: 2e-6` on the LoRA is inherited from B, where the trunk only had to
stay still because the head read off it. In C the trunk must *learn to listen* to the user
channel well enough to drive a new output row, and 2e-6 over 600 steps may simply not be
enough movement. The plateau being a schedule artefact (see above) makes this the most
under-examined hyper-parameter in the config. Test `lr: 1e-5`.
**Risk.** This is the parameter that protects Moshi's own generation. Any gain must be
reported alongside the out-of-domain regression probe, or it is not a gain.

### 6. Lookahead / `delay_sec` — ~3.5 h per point, report as a curve
**Mechanism.** 0.5 s is copied from A, which copied it from `stt-1b-en_fr`; Kyutai's own
2.6B STT uses 2.5 s. More acoustic evidence before committing attacks deletions directly.
**Explicitly a trade against what C is for** — it is a full-duplex conversational system and
latency is the product. Report recall against delay as a curve, not a winner. One point
(1.0 s) is enough to establish the slope.

### 7. Depformer path ablation — variant 1 decode-only, variant 2 ~3.5 h
**The fact.** `state.graphed_depth(cache_text_token, transformer_out)` is passed the
**muxed** token, and `depformer_text_emb` is built with `demux_second_stream=True`, so
slot 0's embedding is `out1(E[moshi]) + out2(E[user])` through a second, independent
projection pair at `depformer_dim` 1024. Moshi's *audio codebooks* are therefore
conditioned on what the user said 0.5 s ago, giving a mistranscription a second, quieter
route into Moshi's behaviour alongside the trunk one.
**Variant 1** (free): demux `cache_text_token` and pass only Moshi's component to the
Depformer, on the existing checkpoint. **Variant 2** (retrain): train with the Depformer
fed only Moshi's token — the clean answer, worth GPU time only if variant 1 is interesting.
**Read variant 1 carefully.** The checkpoint was trained with the muxed value reaching the
Depformer, so removing it at inference is a train/test mismatch, and a drop conflates "this
path is load-bearing" with "distribution shift".
**Prediction.** The second text token comes from `text_linear2(transformer_out)` — the
trunk, not the Depformer — so changing the Depformer's input **cannot** change the
transcription at that frame. The only route is indirect: Depformer → audio codebooks →
cache rows 1–8 → next frame's trunk input. So expect transcription roughly flat and audio
behaviour changed. If transcription moves a lot, that indirect path is stronger than
anyone thought and *that* is the finding.
**Why it is on the list at all.** It is a safety/simplification experiment, not a recall
fix: one fewer route for a bad transcription to corrupt Moshi's speech, at no accuracy
cost, and slightly fewer parameters. The out-of-domain regression (base Moshi emits 50
non-padding tokens on the French clips, C's fine-tune emits 2) is what currently makes C
unshippable, and if cutting this path recovers part of that it localises the regression to
the audio side rather than the LoRA alone. It must not displace 1, 3 or 4.

### 8. Split the head into a speak-now gate + a word chooser — ~3.5 h + architecture work
The principled version of 1: a single 32k softmax answering "nothing" 89% of the time is an
awkward objective, and a dedicated binary gate can be calibrated independently of the word
distribution. Deferred behind 1 because the bias sweep buys most of the same effect for
3.5 min and tells us whether the gate is worth building.

### 9. Checkpoint averaging — decode-only, ~10 min
Average the LoRA/head weights of checkpoints 300–600. Free variance reduction if the last
few hundred steps are wandering on a plateau; nothing if the schedule really did converge.
Cheap enough to be worth one slot.

### 10. Sampling on the second stream — decode-only, ~3.5 min
Currently greedy, matching A's `temp = 0`. Greedy argmax under a heavy padding prior is
exactly what produces "stuck" behaviour, and a low temperature with a small top-k might
escape it. Expected to hurt (a sampled mistake here is fed back and cannot be retracted),
but it costs one decode and a well-established negative is worth having.

### 11. Frozen trunk (C-frozen) — ~3.5 h
Targets shippability rather than accuracy: C's 167 M new parameters (`out1` / `out2` /
`text_linear2`) shape how the stream *enters* the model, not just how it is read out, so
unlike B-frozen this is not a linear probe. Only worth a slot if the accuracy work has
plateaued and the out-of-domain regression is the binding constraint.

## Explicitly not pursued

* **Longer training.** The schedule finished; extending it is confounded with re-tuning the
  schedule, and proposal 5 tests the same question (is the trunk undertrained?) more
  directly.
* **Exposure-bias fixes** (scheduled sampling, student forcing). Streaming 0.803 vs
  teacher-forced 0.840 is only 0.037 of headroom, and the frame-level collapse that looks
  like massive exposure bias is mostly a timing artefact of the frame-level metric.
* **Beam search over the second stream.** Each hypothesis needs its own trunk state, so a
  beam of k costs k× the 7B model per frame. Incompatible with the latency budget C exists
  to protect.

## Addendum — the supervision ceiling lifted mid-loop

`/home/guest_wenda/duplex_asr_more2/` landed with **143.2 h** of staged, channel-separated
conversation (seamless 96.07 h CC-BY-NC-4.0, ami 32.80 h CC BY 4.0, maptask 14.31 h
CC BY 4.0). Pooled user speech goes **9.05 → 65.64 h (7.3×)** and genuine overlap 36×. That
re-weights the list above:

* **Proposal 3 (A distillation) loses its main argument.** Its value was breaking the ~7.2 h
  supervision ceiling without transcripts; that ceiling is now 65.6 h of real speech with
  real timings. The run already in flight is still worth finishing, but it is now a clean
  test of a *narrower* question — does the precision of the target's word timing matter? —
  because the measured ceiling barely moves (0.9767 vs the Whisper row's 0.9795). The
  158× realtime labelling throughput remains the durable result: ~6 GPU-hours per 1000 h.
* **Data-hungry ideas become viable.** Larger LoRA rank, a bigger `text_linear2`, longer
  schedules — all of which overfit at 7.2 h and may not at 65 h.
* **A new top-priority experiment: train on the pooled data and evaluate on the same
  `everyday` dev/test.** Two runs, one variable between them — the mixing weight. `c_more_prop`
  samples each corpus in proportion to its hours (everyday 17.7%); `c_more_half` raises
  `everyday` to exactly 50%. This is the question whoever scales this next has to answer.
* **One thing that is not a plain scale-up, and must not be.** On all three new corpora the
  main channel is *another human*, not an assistant. Training Moshi's own text and audio
  rows on it is precisely the reason the original config excludes `pods` ("two podcasters
  with no assistant role, so its left channel would teach Moshi to be a podcast host").
  Both pooled configs therefore set `data.user_asr_only_prefixes`: the new corpora reach the
  model as *input* — the conversation is the context the second stream needs — but do not
  train Moshi's own rows. Their right channel trains the user-ASR loss exactly as before.
* **A plateau now means something different.** If the three-iteration stopping criterion
  fires at 7.2 h, that is a statement about the data, not about the ideas, and it must be
  reported as such.
* **Licence.** seamless is CC-BY-NC-4.0, non-commercial. ami and maptask are CC BY 4.0.

## Order of execution

1. Baseline on dev and test with the fixed harness (must reproduce ≈0.803 on all 118).
2. Decode-only sweeps: padding bias (1), repeat suppression (2), their combination,
   sampling (10), Depformer ablation variant 1 (7), checkpoint averaging (9).
3. Two retrains in parallel per slot, one per card, one variable each:
   slot 1 = `padding_weight: 0.1` (4) and trunk `lr: 1e-5` (5);
   slot 2 = A-distillation (3) and `delay_sec: 1.0` (6), depending on what slot 1 says.
4. Re-sweep the decode knobs on whichever retrain wins — the training-time and decode-time
   silence priors interact and the optimum of one moves the other.
5. Final recipe decoded on test, once.
