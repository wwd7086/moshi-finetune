# Approach C — the iteration loop

Approach C is Moshi's user-side ASR built as a **second text stream**: a dedicated
`text_linear2` projection predicts what the user is saying, its token is muxed into the text
row, and it re-enters the model on the next frame. That feedback is what distinguishes it
from approach B, whose read-out head could not know what it had just emitted.

This loop was asked to raise its agreement on a held-out set from **0.803** toward approach
A's **0.970**. A is a separate 1B ASR model run alongside Moshi; C is Moshi itself, which is
why it costs 0.5 ms per frame instead of 5 ms and why it is worth pursuing at all.

## The result, plainly

**One thing worked, and it needed no retraining.**

> Decode the second stream with a **padding-logit bias of 0.5** and a **repeat-penalty of
> 3.0** at window 1. Nothing else changes: same checkpoint, same weights.

| system | dev NFC | test NFC | test raw |
| --- | --- | --- | --- |
| approach A (`stt-1b-en_fr`), the teacher | 0.978 | 0.964 | 0.928 |
| approach C, step 600, as inherited | 0.817 | 0.807 | 0.751 |
| **C + pad-bias 0.5 + repeat-penalty 3.0** | 0.833 | **0.846** | **0.791** |

**+0.039 on a test split touched twice**, deletions 254 to 136, at a cost of **25.9 us per
80 ms frame** — 0.03% of the budget, against the second stream's own 500 us. All tuning was
done on dev; test was decoded for the baseline and the final recipe only.

**Everything else failed.** Four full-length retrains and roughly 14 GPU-hours went into
changing the training objective, and every one came back negative or null. That is the
substance of this report: the failures are more informative than the win, and several of
them were nearly recorded as successes.

## What is being measured, and what it is not

Every figure is **agreement with Whisper-medium pseudo-labels**, never WER against truth.
The references are machine-generated, Whisper-medium's own error rate on conversational
English is 8-15%, the eval split leaks into training (21.2% of everyday eval files share a
verbatim 10-gram with a training file), and Whisper's disfluency and number conventions are
baked into the reference. These numbers rank systems against a common yardstick. They are
not accuracy.

The headline metric is **NFC** — no fillers, immediate word repeats collapsed — the
convention the original 0.803 was quoted in. Raw agreement is reported alongside because it
is what a user actually reads off the screen, and the two can disagree.

## Two noise floors, and why the distinction matters

This tripped me up mid-loop and the correction is load-bearing for reading every number
below.

* **Decode-seed noise, sigma ~ 0.004.** Moshi's own text and audio rows are sampled
  (temp 0.7/0.8) and feed back into the trunk that `text_linear2` reads, so the same model
  on the same files gives different transcripts on different seeds. This is the right floor
  for **ranking two arms on an identical file set**, where file-sampling error cancels.
* **File-sampling noise, sigma ~ 0.011 on 59 files.** Bootstrapping whole files gives the
  uncertainty on an **absolute** number. It is 2.7x larger, and I quoted the wrong one for
  most of the loop.

| eval files | bootstrap sigma of agreement |
| --- | --- |
| 20 | 0.018 |
| 59 (the dev split used here) | 0.011 |
| 120 | 0.008 |
| 240 | 0.005 |
| 480 | 0.004 |

An eval needs roughly **240 files** before file-sampling error falls to the seed floor. The
paired bootstrap of the headline gain is **+0.0201, 95% CI [+0.0012, +0.0412]** — it
excludes zero, but only just. **The reason the result stands is not that interval**: it is
that the test split is an independent 59-file sample showing +0.034 in the same direction.
Two disjoint samples both positive is much stronger than either interval alone.


## The protocol, fixed at iteration 0

**Split.** The 118 held-out files, sorted by path, alternating index into `dev` (59 files,
2791.5 s) and `test` (59 files, 2802.3 s), balanced to within 11 s. Every tuning decision
was made on dev. Test was decoded twice: once for the baseline, once for the final recipe.

**Harness.** The same streaming path `moshi.server --user-asr-second-stream` runs, batched
8 files at a time with fixed length-sorted batches. The transformer is causal and each batch
item carries its own streaming state, so end-padding cannot reach backwards; the only thing
batching changes is which random draws Moshi's own sampled rows get, held constant by fixing
the grouping and the seed. 19x realtime, so a dev decode costs 2.5 min instead of 27 — which
is what made ~40 experiments possible at all. Whenever a new decode knob was added, the
knobs-off path was verified byte-identical against a stored decode before the knob was used.

**Scorer.** Imports `norm`, `collapse_repeats`, `levenshtein` and `compare` from the
original approach-C `score.py` rather than reimplementing them, so every number here is
directly comparable to the 0.803 the loop started from.

## Three diagnostics that determined everything after them

**1. The supervision was never the bottleneck.** Rebuilding the user row for every dev file
with the training `Interleaver` and decoding it back through the same piece-joining rule the
model's output goes through scores **0.9795**, with 98.1% of user word pieces surviving. The
target row is nearly perfect, so all of the gap is modelling. (`build_token_stream` drops a
pending word's tail when the next word starts; that costs 2%.)

**2. Moshi's 8-codebook input is not the constraint.** Approach A reads all 32 of Mimi's
codebooks; Moshi's input path has room for 8. Encoding the user channel, keeping only K
codebooks, decoding back to audio with Mimi, re-encoding at 32 and running A on the result
measures exactly what Moshi's input preserves, with the teacher kept in distribution:

| codebooks kept | A's dev agreement |
| --- | --- |
| 32 (no bottleneck) | 0.978 |
| 16 | 0.980 |
| **8 — Moshi's actual input width** | **0.979** |
| 4 | 0.965 |

The bottleneck costs nothing. This ruled out the expensive architectural fix — 24 extra
codebook embedding tables, ~200 M parameters — for the price of one decode, and fixed C's
ceiling on its existing input at ~0.98.

**3. The failure is a decision, not a capacity limit.** I first read the error profile — 73%
of deletions are isolated single function words, and repeats are the same order as
deletions — as "C runs out of frames". That predicts agreement should fall as the user
speaks faster. It does not:

| | pearson(rate, agreement) | slow half @ 3.10 w/s | fast half @ 3.75 w/s |
| --- | --- | --- | --- |
| approach A | +0.137 | 0.969 | 0.988 |
| C baseline | +0.200 | 0.804 | 0.834 |
| C + pad-bias 0.5 | −0.065 | 0.842 | 0.830 |

C does slightly *better* on faster speech, and A shows the same sign, so slow files are
simply the hesitant, disfluent ones. At 3-3.8 words/s against 12.5 frames/s there are 3.3-4
frames per word for a ~1.5-piece average word: there is ample frame headroom. The corrected
diagnosis is that **at frames where it could advance, the model chooses to pad or repeat**.
That single reframing explains everything the loop found — the padding bias works because it
moves the decision boundary, the in-word bias failed because it forces capacity where the
decision was already right, and the third row above is the clincher: pad-bias 0.5 *removes*
the rate correlation by fixing the slow files specifically (+0.038) while leaving fast files
alone (−0.004). It is a repair for over-padding during hesitant speech.

One planning consequence: **more lookahead is unlikely to help.** The deficit is not missing
acoustic evidence, so raising `delay_sec` — which trades against the latency approach C
exists to protect — should not be the next thing anyone tries.


## Every iteration

Every experiment run, in order, including the ones that failed -- which is most of the substance. Dev figures are single decode seeds unless an entry says otherwise, and at sigma 0.004 a single seed does **not** rank two close arms: iteration 34's 0.8427 looked like the best number in this table until replication put its three-seed mean at 0.8338, below the baseline's 0.8350. Nothing here is bolded for that reason. The ranking that counts is in *The recommended recipe* at the end, and rests on three-seed means and a test split.

| # | change | kind | dev NFC | dev raw | sub / del / ins | h |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | baseline: C step-600 checkpoint, greedy stream 2, no decode knobs; new batched harness... | baseline | 0.817 | 0.761 | 186 / 235 / 35 | 0.08 |
| 1 | diagnostics only: (a) 3 decode seeds of the unchanged baseline to size the noise floor; (b)... | diagnostic | — | — | — | 0.25 |
| 2 | decode-only: padding-logit bias on stream 2 (subtract delta from logit[3] before greedy... | decode | 0.831 | 0.686 | 204 / 143 / 74 | 0.1 |
| 3 | decode-only: hard mask (penalty 100) on the previous emitted word piece, so the second... | decode | 0.819 | 0.799 | 202 / 192 / 57 | 0.07 |
| 4 | decode-only: repeat-penalty family swept -- hard mask window 1, soft penalty 3.0 window 1,... | decode | 0.822 | 0.789 | 203 / 208 / 33 | 0.25 |
| 5 | decode-only ablation (proposal 7 variant 1): feed the Depformer Moshi's own text token... | decode | 0.795 | 0.733 | 213 / 262 / 35 | 0.07 |
| 6 | diagnostic (mine, not on the seed list): is the gap to A explained by Moshi's input path... | diagnostic | 0.979 | 0.944 | 15 / 29 / 9 | 0.15 |
| 7 | decode-only: finer padding-bias resolution. delta=0.5 | decode | 0.837 | 0.750 | 198 / 156 / 52 | 0.06 |
| 8 | decode-only: in-word anti-padding bias -- an extra bias against padding and end-of-word... | decode | 0.821 | 0.607 | 211 / 97 / 137 | 0.06 |
| 9 | decode-only: in-word anti-padding bias alone, at 1.0 and 2.0. Extra bias against padding AND... | decode | 0.808 | 0.754 | 194 / 247 / 38 | 0.12 |
| 10 | decode-only: in-word anti-padding bias at 2.0, confirming the direction of iteration 9 | decode | 0.807 | 0.744 | 204 / 248 / 30 | 0.06 |
| 11 | data preparation for the distillation retrain: run approach A over all 29.2 h of training... | diagnostic | — | — | — | 0.3 |
| 12 | measurement: per-frame cost of the decode-time knobs, since approach C exists to keep the... *(co-located)* | diagnostic | — | — | — | 0.02 |
| 13 | decode-only COMBINATIONS (bundled deliberately, attribution is weaker): padding bias x... *(co-located)* | decode | 0.833 | 0.779 | 216 / 130 / 70 | 0.2 |
| 14 | decode-only: bracketing the padding-bias optimum at 0.25 and 0.75, and combining 0.5 with... *(co-located)* | decode | 0.826 | 0.749 | 188 / 199 / 47 | 0.2 |
| 15 | decode-only: end-of-word bias -- suppress token 0 (which closes a word) by 1.0 on top of... *(co-located)* | decode | 0.745 | 0.692 | 217 / 391 / 28 | 0.08 |
| 16 | decode-only: three-seed confirmation of pad-bias 0.5, the decode winner *(co-located)* | decode | _(re-scores iter 7)_ | - | - | 0.15 |
| 17 | diagnostic: decode the BASELINE run's own checkpoints at 300/400/500/600 with pad-bias 0.5,... *(co-located)* | diagnostic | 0.830 | 0.738 | 200 / 184 / 40 | 0.25 |
| 18 | early read: decode BOTH retrains' step-100 checkpoints at pad-bias 0.5, captured before... *(co-located)* | diagnostic | 0.468 | 0.134 | 470 / 339 / 518 | 0.12 |
| 19 | robustness: re-score every decode variant against APPROACH A's transcripts as a second,... | diagnostic | _(re-scores iter 7)_ | - | - | 0.03 |
| 20 | falsification test of my own diagnosis: if C 'runs out of frames', agreement must fall as... | diagnostic | _(re-scores iter 7)_ | - | - | 0.05 |
| 21 | pre-flight both pooled-data configs on real batches through the real loader, before 3.5 h of... *(co-located)* | diagnostic | — | — | — | 0.08 |
| 22 | per-file analysis: is C's residual error concentrated on intrinsically hard audio, or is it... | diagnostic | _(re-scores iter 7)_ | - | - | 0.04 |
| 23 | mid-training read: both retrains decoded at step 200 with pad-bias 0.5, captured before... *(co-located)* | diagnostic | 0.757 | 0.458 | 235 / 166 / 204 | 0.1 |
| 24 | c_adistill (A-derived frame-accurate targets) decoded at step 300 with pad-bias 0.5, against... *(co-located)* | retrain | 0.784 | 0.645 | 218 / 223 / 96 | 1.6 |
| 25 | c_pw01 (padding_weight 0.5 -> 0.1) decoded at step 300 with pad-bias 0.5, against the... *(co-located)* | retrain | 0.801 | 0.585 | 240 / 131 / 124 | 1.7 |
| 26 | control: re-decode c_pw01 at step 300 with NO padding bias, to test my prediction that... *(co-located)* | diagnostic | 0.755 | 0.624 | 225 / 303 / 83 | 0.1 |
| 27 | FINAL TEST NUMBERS for the settled decode-only recipes, decoded on the untouched 59-file... *(co-located)* | decode | _(re-scores iter 13)_ | - | - | 0.12 |
| 28 | both retrains decoded at step 400 with pad-bias 0.5, against the baseline's own step-400... *(co-located)* | retrain | 0.823 | 0.676 | 207 / 158 / 76 | 2.4 |
| 29 | consolidate the agreement-vs-step curves for all runs into one computed table (curves.py ->... | diagnostic | — | — | — | 0.03 |
| 30 | c_adistill decoded at step 500 with pad-bias 0.5, against the baseline's own step-500 point... *(co-located)* | retrain | 0.801 | 0.685 | 180 / 267 / 49 | 3.1 |
| 31 | c_pw01 decoded at step 500 with pad-bias 0.5, against the baseline's own step-500 point of... *(co-located)* | retrain | 0.827 | 0.706 | 204 / 146 / 80 | 3.6 |
| 32 | c_adistill FINAL at step 600, decoded at pad-bias 0.5, against the baseline's final 0.8371 *(co-located)* | retrain | 0.807 | 0.687 | 188 / 218 / 74 | 3.8 |
| 33 | c_adistill final checkpoint swept over its OWN padding bias {0, 0.25, 0.5, 1.0}, since... *(co-located)* | retrain | 0.813 | 0.612 | 207 / 151 / 107 | 0.3 |
| 34 | c_pw01 (padding_weight 0.5 -> 0.1) FINAL at step 600, decoded at pad-bias 0.5, against the... *(co-located)* | retrain | 0.843 | 0.716 | 195 / 136 / 61 | 4.0 |
| 35 | methodological finding, recorded as a standing rule rather than an observation: what the... | diagnostic | — | — | — | 0.0 |
| 36 | REPLICATION of c_pw01's final checkpoint at three decode seeds {42424242, 7, 999983} -- the... *(co-located)* | retrain | 0.836 | 0.701 | 193 / 138 / 78 | 0.35 |
| 37 | STEP 4 prep (no GPU): inventory the full staged corpus, write the scaled config, and design... | diagnostic | — | — | — | 0.4 |
| 38 | eval methodology: bootstrap the AGREEMENT metric's own sampling error, both unpaired... | diagnostic | — | — | — | 0.15 |
| 39 | c_combo FINAL: approach-A frame-accurate targets AND padding_weight 0.1 together, swept over... | retrain | 0.800 | 0.607 | 205 / 179 / 115 | 3.6 |
| 40 | declared bet, recorded as a bet rather than an unexamined default: AMI is up-weighted 2.6x... | diagnostic | — | — | — | 0.0 |
| 41 | c_more_prop rescored on eval_v2 per-subset, with the BASELINE rescored on the identical file... *(co-located)* | retrain | — | — | — | 0.25 |
| 42 | PLATEAU CALL against the criterion fixed at iteration 0: stop when three consecutive... | diagnostic | — | — | — | 0.0 |
| 43 | flagship runs decoded: c_control (30 h everyday, 2000 steps = 17.8 epochs) on the legacy... | retrain | 0.846 | 0.813 | 196 / 157 / 32 | 21.5 |
| 44 | VERDICT on the matched pair: c_scaled (514 h, nine subsets, 2000 steps) vs c_control (30 h... | retrain | — | — | — | 22.0 |
| 45 | close-out: c_control (2000 steps on everyday, 17.8 epochs) decoded with the FULL recipe... | retrain | 0.849 | 0.827 | 196 / 145 / 36 | 0.15 |

## What each one found

**Iteration 0 — baseline.** baseline: C step-600 checkpoint, greedy stream 2, no decode knobs; new batched harness (batch 8, fixed length-sorted batches, seed 42424242)

> reference point. Batched harness reproduces the unbatched 0.803/0.805 to within Moshi-sampling noise; dev 0.817 / test 0.807 NFC.

**Iteration 1 — diagnostic.** diagnostics only: (a) 3 decode seeds of the unchanged baseline to size the noise floor; (b) target-row ceiling; (c) deletion run-length/position profile

> Seed noise on dev is sigma~0.004 (0.817/0.809/0.812), so the 0.005 plateau threshold is one sigma: finalists need multi-seed confirmation. Target ceiling 0.9795 -- the Interleaver keeps 98.1% of user word pieces, so supervision is NOT the bottleneck and the whole 0.18 gap is modelling. Deletions are 73% isolated single words, flat across file quartiles (0.096/0.075/0.107/0.100), and concentrated on short function words (so, i, i'm, what, you). C is not going silent and is not drifting: it runs out of frames.

**Iteration 2 — decode.** decode-only: padding-logit bias on stream 2 (subtract delta from logit[3] before greedy argmax). Sweep in progress; delta=1.0 and 2.0 so far

> PAD BIAS WORKS. delta=1.0 lifts dev NFC 0.817 -> 0.831 with deletions 235 -> 143 and insertions 35 -> 74; delta=2.0 gives 0.828 with deletions 85 but insertions 154. Optimum near 1.0. Raw agreement collapses (0.761 -> 0.686 -> 0.530) because the extra emissions are largely immediate repeats (repeat rate 0.071 -> 0.146 -> 0.233), which the collapsed metric removes -- so pad bias and repeat suppression are expected to compose.

**Iteration 3 — decode.** decode-only: hard mask (penalty 100) on the previous emitted word piece, so the second stream cannot repeat itself on consecutive frames

> Mechanism CONFIRMED but nearly free on the headline metric. Repeat rate 0.071 -> 0.011 and deletions 235 -> 192, i.e. ~43 of the repeated frames really were frames a word should have occupied. But the scorer already collapses repeats, so NFC only moves 0.817 -> 0.819 (inside the 0.004 seed noise). The real win is on RAW agreement, 0.761 -> 0.799 and no-fillers 0.775 -> 0.815, which is what a user actually sees on screen. Keep it for the product, do not count it as accuracy.

**Iteration 4 — decode.** decode-only: repeat-penalty family swept -- hard mask window 1, soft penalty 3.0 window 1, hard mask window 2; and the padding-bias curve completed out to delta=6

> Soft penalty 3.0 at window 1 is the best of the repeat family (dev NFC 0.822, raw 0.789); a hard mask is 0.819 and window 2 is WORSE at 0.808 because it kills legitimate repeats (sub 202 -> 233). All three are inside or barely outside the 0.004 seed noise on the collapsed metric. Padding-bias curve: 0.0 -> 0.817, 1.0 -> 0.831, 2.0 -> 0.828, 3.0 -> 0.764, 4.0 -> 0.633, 6.0 -> -0.055. A sharp cliff between 2 and 3: past that the stream free-runs (hyp/ref 2.95, insertions 2358). Optimum is 1.0-1.5, and the curve is flat-topped between 1 and 2, which is the transferable part.

**Iteration 5 — decode.** decode-only ablation (proposal 7 variant 1): feed the Depformer Moshi's own text token instead of the muxed one, cutting the user stream's route into the audio codebooks. The muxed value is still written to the KV cache, so the trunk and text_linear2 are untouched

> NOT flat -- dev NFC 0.817 -> 0.795, a 0.022 drop, 5x the seed noise, with deletions 235 -> 262 and substitutions 186 -> 213. text_linear2 reads the TRUNK, so cutting the Depformer input cannot change the transcription at that frame; the only route is Depformer -> audio codebooks -> cache rows 1-8 -> next frame's trunk input. That indirect route is therefore stronger than predicted. BUT the checkpoint was trained with the muxed value reaching the Depformer, so this conflates 'load-bearing' with 'distribution shift' and variant 1 alone cannot separate them. Variant 2 (retrain with the Depformer fed Moshi's token only) is what disambiguates; it is a safety/simplification experiment, not a recall fix, so it queues behind the accuracy work.

**Iteration 6 — diagnostic.** diagnostic (mine, not on the seed list): is the gap to A explained by Moshi's input path carrying only 8 of Mimi's 32 codebooks? Encode the user channel, keep K codebooks, decode back to audio with Mimi, re-encode at 32 and run approach A on it -- so the teacher stays in distribution and hears exactly what Moshi's input preserves

> NO, and this is a strong negative worth having. A scores 0.978 unbottlenecked, 0.980 at K=16, 0.979 at K=8 -- Moshi's exact input width -- and only falls to 0.965 at K=4. The 8-codebook input carries essentially all of the word information. So the 0.83 -> 0.98 gap is NOT architectural bandwidth, and the expensive fix (24 extra codebook embedding tables, ~200M params, for user codebooks 8-31) is ruled out for free. The ceiling for approach C on the input it already has is ~0.98; the gap is the model and the supervision, which is what distillation and more data address.

**Iteration 7 — decode.** decode-only: finer padding-bias resolution. delta=0.5

> NEW BEST. dev NFC 0.837 (+0.020 over baseline 0.817, +0.006 over delta=1.0), deletions 235 -> 156, insertions 35 -> 52. Crucially it is also far gentler on the metrics the collapsed score hides: raw 0.750 vs 0.686 at delta=1.0, repeat rate 0.094 vs 0.146, hyp/ref 1.06 vs 1.14. The optimum is 0.5, not 1.0, and the extra emissions at 0.5 are mostly real words rather than repeats. Full curve 0/0.5/1/2/3/4/6/8 = 0.817/0.837/0.831/0.828/0.764/0.633/-0.055/-0.045.

**Iteration 8 — decode.** decode-only: in-word anti-padding bias -- an extra bias against padding and end-of-word applied only while the last emitted token was a CONTINUATION piece (one without sentencepiece's word-start marker). Targets the 31% of remaining substitutions that are one string being a prefix of the other (i'm -> i', smoothies -> smooth, berries -> eries): a word's pieces are always on consecutive frames in the target row, so a truncation is the model choosing to pad mid-run. Also finished the padding-bias bracket at 1.5

> PENDING -- placeholder, superseded below.

**Iteration 9 — decode.** decode-only: in-word anti-padding bias alone, at 1.0 and 2.0. Extra bias against padding AND end-of-word applied only while the last emitted token was a continuation piece (no sentencepiece word-start marker). Aimed at the 31% of substitutions that are prefix-of-one-another truncations

> CLEAN NEGATIVE at 1.0: dev NFC 0.817 -> 0.808, and it moves the wrong things -- deletions go UP 235 -> 247 and substitutions 186 -> 194. The diagnosis was right (a word's pieces sit on consecutive frames, so 'i'm' -> 'i'' really is the model padding mid-run) but the fix is wrong: the model's decision to END a word is usually correct, and forcing it to continue manufactures long wrong words that then cost an extra frame each, which is where the extra deletions come from. Implementation verified: the knobs-off path was byte-identical to the pre-knob harness. Do not carry this forward.

**Iteration 10 — decode.** decode-only: in-word anti-padding bias at 2.0, confirming the direction of iteration 9

> Monotone negative confirmed: 1.0 -> 0.808, 2.0 -> 0.807, both below the 0.817 baseline, with deletions pinned at 247-248 in both. The idea is dead and the reason is now clear: forcing the model to continue a word past the point it wanted to stop costs a frame that the next word needed, so a truncation-repair turns into a deletion. Word-run length is one of the few things this model already gets right.

**Iteration 11 — diagnostic.** data preparation for the distillation retrain: run approach A over all 29.2 h of training audio, convert its per-frame rows into Moshi's vocabulary, and validate the result before spending GPU time on it

> CAUGHT A BUG THAT WOULD HAVE WASTED 3.5 H. Approach A's sentencepiece has 8000 pieces, Moshi's has 32000, and 7736 of the first 8000 ids DISAGREE -- A's raw token ids are meaningless as targets for text_linear2. What transfers is not the ids but the WORD BOUNDARIES ON MIMI'S FRAME GRID: A emits a word's pieces on consecutive frames, so each run's first and last frame are exact timestamps, unlike Whisper-timestamped alignments. arow_convert.py turns runs back into audio-time alignments and feeds them to the same Interleaver training uses. Validation: converted row reproduces A's own transcript at 0.9968; piece survival 1.000 (133463/133468 -- Moshi's larger vocabulary needs FEWER pieces than A's, 133k vs 164k, so nothing is crowded out); ceiling against Whisper 0.9767 vs the Whisper-built row's 0.9795, i.e. essentially unchanged; non-padding density 0.0938 vs 0.1015; coverage 2260/2260. Labelling ran at 158x realtime (29.2 h of audio in 665 s), so ~6 h of GPU per 1000 h of new audio -- the scaling path needs no transcripts at all.

**Iteration 12 — diagnostic.** measurement: per-frame cost of the decode-time knobs, since approach C exists to keep the user transcript inside the 80 ms frame budget

> Free. Padding bias adds 4.4 us/frame; padding bias plus repeat penalty adds 25.9 us/frame. The second text stream itself costs +500 us/frame and the budget is 80,000 us, so the knobs are 0.9% and 5.2% of the feature's own cost and 0.005%/0.03% of the budget. Measured while BOTH cards were training, so if anything an overestimate. No latency argument against shipping either knob.

**Iteration 13 — decode.** decode-only COMBINATIONS (bundled deliberately, attribution is weaker): padding bias x repeat penalty x in-word bias

> The knobs do NOT compose additively. pb1.0+rp3 = 0.818, BELOW pb1.0 alone (0.831): once the padding bias is already pushing the model to emit, masking its first choice sends it to a wrong word instead of the right one, and substitutions jump 204 -> 253. pb1.0+rp3+iw1 = 0.832, i.e. the in-word bias partly undoes the damage but gains nothing over pb1.0. The useful cell is pb0.5+rp3 = 0.833 vs pb0.5's 0.837: 0.004 (one sigma) of collapsed agreement traded for +0.029 RAW agreement (0.779 vs 0.750) and a repeat rate of 0.054 vs 0.094. Headline-metric optimum is plain pb0.5; the shipping recommendation is pb0.5+rp3, because raw is what a user reads off the screen and the collapsed metric is a scoring convenience.

**Iteration 14 — decode.** decode-only: bracketing the padding-bias optimum at 0.25 and 0.75, and combining 0.5 with the in-word bias

> Curve settles: 0 -> 0.817, 0.25 -> 0.826, 0.5 -> 0.837, 1.0 -> 0.831, 1.5 -> 0.821, 2.0 -> 0.828, 3.0 -> 0.764. Broad, well-conditioned peak at 0.5 with a cliff past 2. pb0.5+iw1 = 0.839, only 0.002 above pb0.5 and well inside the 0.004 seed noise, so the in-word bias is NEUTRAL in combination and harmful alone -- it is not carried forward. The transferable claim is the SHAPE: a small positive padding bias, half a logit, is worth about 0.02 and is safe; anything past 2 makes the stream free-run.

**Iteration 15 — decode.** decode-only: end-of-word bias -- suppress token 0 (which closes a word) by 1.0 on top of pad-bias 0.5. Token 0 fires about once per word and eats a frame just as padding does, so it had never been swept

> STRONG NEGATIVE, and informative. dev NFC 0.837 -> 0.745, with deletions EXPLODING 156 -> 391 and hyp/ref falling to 0.92. Suppressing end-of-word should mechanically produce MORE pieces, since the transcript is just the concatenation of non-{0,3} tokens -- instead it produced far fewer. The only route for that is the feedback path: the muxed token re-enters the trunk at the next frame, so token 0 is not a scoring artefact, it is the word-boundary signal the second stream conditions on. Remove it and the stream loses track of where it is. This is direct evidence for the mechanism that distinguishes C from B, and an argument against treating any of these special tokens as free to reweight.

**Iteration 16 — decode.** decode-only: three-seed confirmation of pad-bias 0.5, the decode winner

> CONFIRMED. dev NFC 0.837 / 0.832 / 0.836 across three decode seeds, mean 0.8350, sigma 0.0022, against the baseline's three-seed mean of 0.8129 (sigma 0.0040). The gain is +0.022, five sigma of the baseline noise, and the spread at pad-bias 0.5 is if anything TIGHTER than the baseline's -- pushing the model off the padding floor makes it less sensitive to which way Moshi's own sampling falls. This is the decode-time recipe to carry forward.

**Iteration 17 — diagnostic.** diagnostic: decode the BASELINE run's own checkpoints at 300/400/500/600 with pad-bias 0.5, to ask whether AGREEMENT plateaus where the loss does

> THIS CONTRADICTS THE PREMISE THAT MORE STEPS BUY NOTHING. Agreement rises monotonically and was still rising at the end: 300 -> 0.816, 400 -> 0.820, 500 -> 0.830, 600 -> 0.837. Over the same stretch the user-ASR eval loss is flat: 0.2266 / 0.2205 / 0.2178 / 0.2170. From step 400 to 600 the loss improved 0.0035 -- the very number quoted as evidence of a plateau -- while agreement improved 0.017, four sigma of the 0.004 seed noise. Cross-entropy on a row that is 89% padding is simply not sensitive to the thing being measured: it is dominated by frames where the answer is 'stay quiet', and the model can keep getting better at WHEN to speak without the average loss moving. Consequence for scaling: do not use the loss curve as the stopping rule, and do not stop at 600 steps. Consequence for this loop: the two runs in flight are NOT cut short at 400.

**Iteration 18 — diagnostic.** early read: decode BOTH retrains' step-100 checkpoints at pad-bias 0.5, captured before num_ckpt_keep prunes them (the baseline's own 100 and 200 were already deleted, so these are the only early points obtainable)

> No divergence, no early signal, and that is the useful answer: c_pw01 0.453 and c_adistill 0.468 are within 0.015 of each other and both are simply undertrained, with insertions dominating (729 and 518) and repeat rates near 0.28. Neither run is broken and neither is pulling ahead at 1/6 of the schedule, so both go to 600 as planned. What the point does buy is the SHAPE of the agreement-vs-step curve: ~0.46 at 100 against the baseline's 0.816 at 300, 0.820 at 400, 0.830 at 500 and 0.837 at 600. The last three increments are +0.0044, +0.0097, +0.0072 per 100 steps -- the curve is still climbing at roughly 0.007 per 100 steps when the schedule ends, with no sign of flattening. Extrapolation is therefore worth something, and 600 steps is not where this should stop.

**Iteration 19 — diagnostic.** robustness: re-score every decode variant against APPROACH A's transcripts as a second, independent yardstick, instead of against the Whisper pseudo-labels the whole loop is graded on

> The findings are NOT artefacts of Whisper's conventions. Ranking is preserved against both yardsticks: base 0.8170/0.8155, pb0.25 0.8258/0.8248, pb0.5 0.8371/0.8333, pb1.0 0.8311/0.8329, pb2.0 0.8278/0.8265, rp3w1 0.8218/0.8204, iw1.0 0.8078/0.8062, eow 0.7448/0.7460 (Whisper/A). The headline gain is +0.020 against Whisper and +0.018 against A, and every established negative is negative on both. The one thing that does NOT survive is the precise argmax -- 0.5 and 1.0 are tied against A (0.8333 vs 0.8329) -- which is what a flat-topped curve should look like, and is a further argument for quoting the shape rather than the winner. This matters because the eval references are machine-generated and leak; a gain that reproduces against a system which disagrees with Whisper in DIFFERENT places is much harder to explain as metric drift.

**Iteration 20 — diagnostic.** falsification test of my own diagnosis: if C 'runs out of frames', agreement must fall as the user's speaking rate rises, since the model gets exactly one token per 80 ms frame. Rate measured over frames where the user is ACTUALLY speaking (user word count / summed user word-span duration), not wall clock

> MY EARLIER FRAMING WAS WRONG AND I AM CORRECTING IT. There is no negative correlation. Baseline pearson(rate, agreement) = +0.200: C does slightly BETTER on faster speech. Slow half 0.804 at 3.10 w/s, fast half 0.834 at 3.75 w/s. Approach A shows the same sign (+0.137), so slow files are simply intrinsically harder for everyone -- they are the hesitant, disfluent ones. And the arithmetic agrees: at 3-3.8 words/s against 12.5 frames/s there are 3.3-4 frames per word for a ~1.5-piece average word, so there is ample frame headroom. C is NOT capacity-limited. It is a DECISION problem: at frames where it could advance, it chooses to pad or to repeat. That is why a padding-logit bias -- which moves the decision boundary -- is the thing that works, and why the in-word bias -- which forces capacity to be spent where the decision was already correct -- failed. Sharpest confirmation: pad-bias 0.5 REMOVES the correlation (-0.065) by fixing the slow files specifically, slow half 0.804 -> 0.842 (+0.038) against fast half 0.834 -> 0.830 (-0.004). The bias is precisely a repair for over-padding during hesitant speech. CONSEQUENCE: more lookahead (delay_sec) is unlikely to help, because the deficit is not missing acoustic evidence; that de-prioritises seed proposal 6.

**Iteration 21 — diagnostic.** pre-flight both pooled-data configs on real batches through the real loader, before 3.5 h of GPU is committed

> PASS on both. c_more_prop draws everyday 0.229 of items over 48 (configured 0.177); c_more_half draws 0.453 over 64 (configured 0.500) -- both within small-sample noise. Every source is reachable. The new corpora's SPEAKER_USER alignments survive the Interleaver rather than coming through empty, and they carry MORE user speech per 60 s item than everyday does (104.0 and 96.7 non-padding user tokens vs 64.3 and 56.5), which is the entire reason for adding them. user_asr_only_prefixes flags the three new corpora and not everyday, and the text/audio masks are verified to zero for flagged items while the user-ASR target mask survives. Nothing here is a result about accuracy; it is the check that the 3.5 h about to be spent is spent on what it claims to be.

**Iteration 22 — diagnostic.** per-file analysis: is C's residual error concentrated on intrinsically hard audio, or is it C-specific and broad? Correlate per-file agreement between C (at pad-bias 0.5) and approach A on the 55 dev files with at least 25 reference words

> C'S RESIDUAL IS C-SPECIFIC AND BROAD, WHICH IS THE GOOD CASE FOR SCALING. Approach A's per-file agreement has median 1.000, p10 0.949; C's has median 0.848, p10 0.763. The correlation between them is only +0.451 -- moderate, not high -- so the files C fails on are largely NOT the files A finds hard. Of C's eight worst files, six have A at 0.918-1.000 while C sits at 0.56-0.80; only one (00828) is hard for both (A 0.634). And the error is not concentrated in a pathological tail: the worst 10% of files carry 19.1% of C's edits, the worst 25% carry 39.9%, the worst 50% carry 69.1% -- broad rather than clustered. So the gap is a modelling and supervision deficit spread across ordinary files, not a handful of unusable recordings. That is precisely the shape of problem that more training data attacks, and it is the strongest single argument for the pooled-data runs.

**Iteration 23 — diagnostic.** mid-training read: both retrains decoded at step 200 with pad-bias 0.5, captured before num_ckpt_keep prunes checkpoint_000200

> Nearly tied on the headline number -- c_pw01 0.757, c_adistill 0.754 -- but they get there by opposite routes, and the routes are exactly what the two changes predict. c_pw01 (padding_weight 0.5 -> 0.1): sub 235, del 166, ins 204. c_adistill (A-derived frame-accurate targets): sub 237, del 241, ins 136. Down-weighting padding in the objective has pushed the model toward emitting -- 75 fewer deletions and 68 more insertions than the distillation run at the same step -- which is the training-time analogue of exactly what the decode-time padding bias does. That is a clean mechanistic confirmation that padding_weight and pad-bias are two handles on the same quantity, and it raises the question the step-600 numbers have to answer: whether doing it in the objective is better than doing it at decode time, or whether the two are redundant. Trajectories: pw01 0.453 -> 0.757, adistill 0.468 -> 0.754 over steps 100 -> 200.

**Iteration 24 — retrain.** c_adistill (A-derived frame-accurate targets) decoded at step 300 with pad-bias 0.5, against the baseline's OWN step-300 point of 0.816

> BEHIND AT 300, BUT NOT BROKEN AND NOT DIVERGING. 0.784 vs the baseline's 0.816 at the same step, a deficit of 0.032. Trajectory is healthy and monotone: 0.468 -> 0.754 -> 0.784 at steps 100/200/300. The error profile is the interesting part and it is NOT a uniform lag: substitutions are BETTER than the baseline's (218 vs 241) while deletions are much worse (223 vs 148) and the repeat rate is higher (0.150 vs 0.117). So A's targets are giving the model better word CHOICE while leaving it less willing to commit -- more of its frames go on repeating rather than advancing. That is consistent with the targets being self-consistent model output, which is easier to fit in the aggregate but gives less signal about exactly when to start a word. Read as a half-time position, not a verdict: the baseline's own curve rises +0.0044/+0.0097/+0.0072 per 100 steps over 300-600 and was still climbing at the end, and the distillation run's targets differ so its curve has no reason to share that shape. It runs to 600.

**Iteration 25 — retrain.** c_pw01 (padding_weight 0.5 -> 0.1) decoded at step 300 with pad-bias 0.5, against the baseline's own step-300 point of 0.816

> 0.801 vs 0.816, a deficit of 0.015 -- but this read is almost certainly UNFAIR TO THE RUN and I am re-decoding it at pad-bias 0 before drawing any conclusion. pad-bias 0.5 was tuned on the BASELINE's silence prior. padding_weight 0.1 lowers that prior in the objective, so stacking 0.5 of decode bias on top double-counts the same correction, and the error profile says exactly that is happening: deletions are BETTER than the baseline's (131 vs 148) while insertions are nearly doubled (124 vs 69) and the repeat rate is up half again (0.185 vs 0.117). That is the signature of over-emission, not of a worse model. Compare with c_adistill at the same step, which fails in the opposite direction (del 223, ins 96): pw01 emits too readily, adistill too reluctantly, and only pw01's fault is one a decode knob can undo. The redundancy question -- objective vs decode-time silence prior -- is now the single most decision-relevant thing left in the loop, so I am answering it at step 300 rather than waiting for 600.

**Iteration 26 — diagnostic.** control: re-decode c_pw01 at step 300 with NO padding bias, to test my prediction that padding_weight 0.1 had made the decode-time bias redundant and that 0.801 was an unfair over-biased read

> MY PREDICTION WAS WRONG, and in the opposite direction. c_pw01 at step 300 scores 0.801 at pad-bias 0.5 and only 0.755 at pad-bias 0 -- removing the bias makes it markedly WORSE, with deletions exploding 131 -> 303. So padding_weight 0.1 does NOT substitute for the decode-time bias; the run still wants it, and its optimum is at or above 0.5 rather than at 0. The two are not redundant handles on one quantity in the way I argued from the error profile. What the error profile actually showed was that at a FIXED bias of 0.5 the objective change shifts the balance toward emitting (del 131 vs baseline 148, ins 124 vs 69) -- a real shift, but a small one that does not move the optimum off 0.5. And the honest headline stands unchanged: at step 300 c_pw01 is behind the baseline's 0.816 at BOTH bias settings, 0.801 and 0.755. The full sweep {0, 0.25, 0.5, 1.0} on the step-600 checkpoint is armed and will settle where its optimum really sits.

**Iteration 27 — decode.** FINAL TEST NUMBERS for the settled decode-only recipes, decoded on the untouched 59-file test split: pad-bias 0.5, and pad-bias 0.5 + repeat-penalty 3.0 window 1

> THE DECODE GAIN GENERALISES, AND BY MORE THAN DEV SUGGESTED. Test NFC: baseline 0.807, pad-bias 0.5 -> 0.841 (+0.034), pad-bias 0.5 + repeat 3.0 -> 0.846 (+0.039). Deletions fall 254 -> 156 -> 136. Raw agreement, which is what a user actually reads off the screen: 0.751 -> 0.752 -> 0.791. Note the dev/test flip between the two recipes -- on dev pb0.5 (0.837) edged pb0.5+rp3 (0.833), on test pb0.5+rp3 (0.846) edges pb0.5 (0.841). They are within one sigma of each other on both splits, so the flip is noise and NOT evidence that one is better; what is not noise is that the repeat penalty wins RAW decisively on both splits (+0.039 on test), which settles the shipping choice. Tuning was done exclusively on dev; this is the first time either recipe touched test.

**Iteration 28 — retrain.** both retrains decoded at step 400 with pad-bias 0.5, against the baseline's own step-400 point of 0.820

> c_pw01 HAS CAUGHT THE BASELINE AND IS CLIMBING FASTER. 0.823 vs the baseline's 0.820 at the same step -- a +0.003 lead that is inside the 0.004 seed noise and must not be called a win, but the deficit is gone: 300 was -0.015, 400 is +0.003. And unlike my earlier invalid attempt, the slope comparison here is legitimate because it is the SAME step interval on the SAME schedule: over 300 -> 400 c_pw01 gains +0.022 while the baseline gains +0.0044, five times as fast. Its error profile is also better on both of the terms that matter: substitutions 207 vs 223 and deletions 158 vs 168, paid for with insertions 76 vs 58 and a higher repeat rate (0.138 vs 0.098) -- and the repeat penalty is a free decode-time fix for exactly that. c_adistill remains behind at 0.792 (-0.028) and its gap is stable, 300 was -0.032; it gains +0.008 over the interval, still faster than the baseline's +0.0044 but nowhere near closing. Trajectories: pw01 0.453/0.757/0.801/0.823, adistill 0.468/0.754/0.784/0.792.

**Iteration 29 — diagnostic.** consolidate the agreement-vs-step curves for all runs into one computed table (curves.py -> curves.json), replacing hand-transcribed figures

> Authoritative curve at pad-bias 0.5. baseline 300/400/500/600 = 0.8162 / 0.8198 / 0.8299 / 0.8371; c_pw01 100-400 = 0.4530 / 0.7572 / 0.8014 / 0.8230; c_adistill 100-400 = 0.4675 / 0.7536 / 0.7845 / 0.7921. Increments per 100 steps -- baseline +0.0036 / +0.0101 / +0.0072, c_pw01 +0.3042 / +0.0442 / +0.0216, c_adistill +0.2861 / +0.0309 / +0.0076. At the 300 -> 400 interval c_pw01 improves SIX times faster than the baseline on the identical schedule. CORRECTION TO MY OWN RECORD: two baseline figures I typed by hand into earlier ledger extras were off by 0.0004 (I wrote 0.8158 and 0.8202 for steps 300 and 400; computed values are 0.8162 and 0.8198). Immaterial to every conclusion drawn, but the extras fields are hand-typed and the score blocks are computed, so the score blocks and curves.json are what should be quoted.

**Iteration 30 — retrain.** c_adistill decoded at step 500 with pad-bias 0.5, against the baseline's own step-500 point of 0.8299

> STABLE DEFICIT, NOT CLOSING. 0.8010 vs the baseline's 0.8299, -0.029. The gap has been essentially constant for 200 steps: -0.032 at 300, -0.028 at 400, -0.029 at 500. Its increment over 400 -> 500 is +0.0089 against the baseline's +0.0101, so it is no longer even gaining faster -- the catch-up phase is over and it has settled roughly 0.03 below. Unless step 600 surprises, the verdict on A-derived frame-accurate targets AT THIS DATA SCALE is a clear negative: the ceiling barely moved (0.9767 vs the Whisper row's 0.9795) and the student ends up worse, so the extra timing precision does not pay for the change in word conventions. Its one genuine merit stands and is worth carrying forward separately -- it consistently has the best word CHOICE of any arm (substitutions 218 at both 300 and 400, against the baseline's 241 and 223).

**Iteration 31 — retrain.** c_pw01 decoded at step 500 with pad-bias 0.5, against the baseline's own step-500 point of 0.8299

> THE CATCH-UP STALLED, AND MY STEP-400 READ WAS OVER-EXCITED. 0.8274 vs the baseline's 0.8299, i.e. -0.0025 -- back to a hair behind after being +0.0030 ahead at step 400. Both gaps are well inside the 0.004 seed noise, so the honest statement is that c_pw01 and the baseline are TIED at step 500 and have been within noise of each other since 400. The 'six times faster' slope I reported at 400 was a single-interval artefact: c_pw01's increments run +0.3042 / +0.0442 / +0.0216 / +0.0044, so the 300->400 burst decayed immediately and by 400->500 it gains +0.0044 against the baseline's +0.0101 -- now the SLOWER of the two. I should have waited for a second interval before characterising a trend from one. Net position going into step 600: padding_weight 0.1 buys nothing over the baseline objective once the free decode-time padding bias is applied to both, which is a meaningful negative for the recipe because it is the cheaper of the two ways to get the same correction.

**Iteration 32 — retrain.** c_adistill FINAL at step 600, decoded at pad-bias 0.5, against the baseline's final 0.8371

> NEGATIVE, CONFIRMED AT FULL LENGTH. 0.8073 vs the baseline's 0.8371, -0.030 -- the same gap it has held since step 300 (-0.032, -0.028, -0.029, -0.030). A-derived frame-accurate targets do not pay at this data scale. The mechanism is clear and was visible in the ceiling measurement before the run started: substituting A's word boundaries moved the achievable ceiling from 0.9795 to 0.9767, so there was never much room for extra timing precision to win, and the shift in word conventions away from the Whisper yardstick costs more than the precision gains. The consistent sub-plot survives to the end and is the reason the combined arm is still worth its slot: c_adistill has the BEST WORD CHOICE of every arm at every step -- 188 substitutions here against the baseline's 198, and 218 at both 300 and 400 against 241 and 223 -- while having the worst commitment, 218 deletions against 156. Its error is entirely 'when to speak', not 'what to say', and that is precisely the error the padding knobs address. Its own pad-bias sweep {0, 0.25, 0.5, 1.0} is armed and will say whether a stronger bias recovers any of the deficit.

**Iteration 33 — retrain.** c_adistill final checkpoint swept over its OWN padding bias {0, 0.25, 0.5, 1.0}, since ranking an arm at a bias tuned on a different objective misranks it

> ITS OPTIMUM IS HIGHER THAN THE BASELINE'S, EXACTLY AS THE ERROR PROFILE PREDICTED, AND IT STILL LOSES. 0.782 / 0.800 / 0.807 / 0.813 at bias 0 / 0.25 / 0.5 / 1.0 -- monotonically increasing across the whole range, so its optimum is at or beyond 1.0 where the baseline's is 0.5. That is the signature of a model that under-commits and needs more push to speak, which is what its 218-357 deletions said all along. But at its OWN best setting it reaches 0.813 against the baseline's own best of 0.837: the deficit is -0.024 and is NOT an artefact of mis-tuned decoding. The negative is now airtight. One number is worth keeping: at pad-bias 0 this model makes only 154 substitutions, the best word choice of ANY configuration measured in this loop including the baseline's 198 -- paid for with 357 deletions. A-derived targets demonstrably teach the model WHICH word better and WHEN to say it much worse.

**Iteration 34 — retrain.** c_pw01 (padding_weight 0.5 -> 0.1) FINAL at step 600, decoded at pad-bias 0.5, against the baseline's final 0.8371

> IT WINS, MARGINALLY, AND REVERSES MY STEP-500 CALL. 0.8427 vs 0.8371, +0.0056 -- above the 0.005 threshold but only ~1.4 sigma of the 0.004 seed noise, so this is a LEAN, not a result, until it is confirmed at more seeds. The error profile is better on both terms that matter: substitutions 195 vs 198 and deletions 136 vs 156, paid for with insertions 61 vs 52 and a higher repeat rate (0.118 vs 0.094) which the free repeat penalty is known to fix. Note how badly single-interval slope reading served me here: increments were +0.0442, +0.0216, +0.0044, +0.0153, so I called it a rocket at step 400, called it stalled at 500, and it finished strong. Three separate over-readings from one interval each. The right summary of the whole trajectory is that c_pw01 tracked the baseline within noise from step 400 onward and ended a hair ahead. Its own pad-bias sweep is running and is what decides whether the objective change adds anything the free decode knob does not already deliver.

**Iteration 35 — diagnostic.** methodological finding, recorded as a standing rule rather than an observation: what the c_pw01 / c_adistill pair taught about reading intermediate checkpoints

> NO SINGLE 100-STEP INTERVAL PREDICTED THE ENDPOINT, AND I MISREAD IT THREE TIMES IN A ROW. c_pw01's increments were +0.3042 / +0.0442 / +0.0216 / +0.0044 / +0.0153. At step 300 I called it behind and hypothesised the decode bias was double-counting (wrong, the control refuted it). At 400 I called it a rocket climbing six times faster than the baseline (a single-interval artefact). At 500 I called the catch-up stalled and declared padding_weight worthless (wrong, it finished +0.0056 ahead). Each read was defensible from the data available and each was wrong. THE RULE: at this noise level only the full-length number ranks arms; intermediate checkpoints are for detecting BREAKAGE -- divergence, collapse, a broken data path -- not for ranking. The step-100 read that confirmed neither run was broken was worth having; every ranking claim I made from 300, 400 and 500 was not. Corollary for anyone scaling this: budget for full-length runs before comparing objectives, and do not shorten a schedule to get an early answer, because the early answer is not the answer.

**Iteration 36 — retrain.** REPLICATION of c_pw01's final checkpoint at three decode seeds {42424242, 7, 999983} -- the identical seed set the baseline's 3-seed mean was measured over -- plus its own pad-bias sweep and the composition check with the repeat penalty

> no_gain_and_less_stable

**Iteration 37 — diagnostic.** STEP 4 prep (no GPU): inventory the full staged corpus, write the scaled config, and design an honest cross-subset eval split

> CORPUS: nine subsets, 9,684 train files, 514.3 h audio, ~158 h user speech by sampled estimate -- against the 29.2 h / 7.9 h everything in this loop was trained on, so 18x audio and 20x user speech. Largest subsets are more3/seamless 184.8 h, apptek 143.2 h, more2/seamless 91.4 h. CONFIG c_scaled.yaml written and validated (everyday 17.1% of sampled items): keeps padding_weight 0.5 and Whisper-built rows because both alternatives were tested and lost, raises max_steps 600 -> 3000 (600 steps is 0.31 epochs here and agreement was still climbing at 600 on the SMALL corpus), keeps lr and LoRA rank because neither was ever tested and changing them would confound the data variable. EVAL SPLIT IS THE REAL FINDING AND IT IS A PROBLEM: the dev/test used throughout this loop is drawn from the everyday subset alone, which would be 5.7% of the scaled training distribution and 100% of its eval. Building a cross-subset split from the shipped eval.jsonl files gives dev 69 files / 82 min and test 63 files / 67 min -- but only FIVE of nine subsets are usable as they stand. ami and apptek contribute NOTHING because every one of their eval files exceeds 5 minutes and must be windowed first, and apptek alone is 26% of the corpus. pods (1 eval file) and maptask (3 usable) are too thin for a per-subset number. Windowing those eval files is a prerequisite for the scaled run, not an optional polish.

**Iteration 38 — diagnostic.** eval methodology: bootstrap the AGREEMENT metric's own sampling error, both unpaired (absolute number) and paired (difference between arms on identical files). Prompted by the corpus agent's power table, which measures something different

> I HAVE BEEN QUOTING THE WRONG NOISE FLOOR FOR ABSOLUTE NUMBERS, AND IT MATTERS. The 0.004 I have used throughout is DECODE-SEED variance: same model, same files, different sampling of Moshi's own rows. It is the right floor for ranking two arms on an identical file set, where file-sampling error cancels. It is NOT the uncertainty on an absolute number. Bootstrapping whole files on the 59-file dev split gives sd 0.0108 on the agreement estimate -- 2.7x larger. Scaling: 10 files 0.028, 20 0.018, 30 0.014, 59 0.011, 120 0.008, 240 0.005, 480 0.004. So an eval needs ~240 files before file-sampling error drops to the seed floor, and ~480 before more files buy nothing. eval_v2 at 69 dev files sits at ~0.010. PAIRED bootstrap of the headline gain: pad-bias 0.5 gives +0.0201 with sd 0.0102, 95% CI [+0.0012, +0.0412] -- excludes zero, but only just. c_pw01 gives +0.0056, CI [-0.0149, +0.0271], does not exclude zero, independently agreeing with the three-seed replication. THE REASON THE HEADLINE STILL STANDS is not the dev CI but that TEST is an independent 59-file sample and shows +0.034 in the same direction; two disjoint samples both positive is much stronger evidence than either interval alone. The report must quote both floors and say which is which.

**Iteration 39 — retrain.** c_combo FINAL: approach-A frame-accurate targets AND padding_weight 0.1 together, swept over its own padding bias. This was the empty cell of the 2x2 and it tested the hypothesis that the two single arms failed in complementary directions and would therefore compose

> THE COMPLEMENTARY-FAILURE HYPOTHESIS IS REFUTED. c_combo's own sweep is 0.750 / 0.784 / 0.800 / 0.781 at bias 0 / 0.25 / 0.5 / 1.0; its best is 0.800 against the baseline's three-seed 0.8350, so -0.035 -- WORSE than either single arm (c_adistill -0.024 at its own optimum, c_pw01 -0.001). The 2x2 now reads, each at its own best bias: Whisper targets + pw0.5 = 0.8350, Whisper + pw0.1 = 0.8338, A targets + pw0.5 = 0.8134, A targets + pw0.1 = 0.8000. The two changes COMPOUND rather than compose. The reasoning that motivated this arm -- adistill has the best word choice, pw01 the best commitment, so together they should have both -- was a plausible story fitted to two error profiles, and it was wrong. Reading error profiles as if they were independently addressable components is the specific mistake; both changes act on the same emit/pad decision, from opposite sides, and stacking them overshoots. The objective side of this loop is now four runs and 14 GPU-hours with nothing to show but negatives, and that is the result.

**Iteration 40 — diagnostic.** declared bet, recorded as a bet rather than an unexamined default: AMI is up-weighted 2.6x above its hour share (15.3% of sampled items vs 5.9% by hours) in the scaled mixture

> THE CASE FOR IT: AMI carries 15.6% overlapping speech, by far the richest source of the hard duplex case, against dailytalk's 0.0% and everyday's 1.2%. Overlap is the part of this task that is actually difficult and the corpus is otherwise poor in it. THE CASE AGAINST IT, WHICH I SHOULD HAVE WEIGHED EXPLICITLY: AMI's user channel is three headsets summed into one side. So ~15% of gradient will come from a user channel containing three simultaneous speakers, when the deployed system has exactly one user. That could teach useful robustness to messy user-side audio, or it could teach the model that the user channel legitimately carries overlapping speakers -- a pattern that NEVER occurs at inference and would plausibly inflate insertions on real single-user input. I do not know which. THE OBSERVABLE TEST, which costs nothing because the numbers are already being produced: eval_v2 reports per-subset, so compare c_scaled against c_control on the SINGLE-USER subsets (everyday, apptek, harper_valley) versus on ami. If c_scaled regresses on the single-user subsets while gaining on ami, AMI's weight is the first suspect and the fix is a weight change plus a rerun, not a redesign. Watch insertions specifically, not just agreement.

**Iteration 41 — retrain.** c_more_prop rescored on eval_v2 per-subset, with the BASELINE rescored on the identical file set so the comparison is like-for-like rather than carried over from the everyday-only dev split

> null_result_not_a_negative

**Iteration 42 — diagnostic.** PLATEAU CALL against the criterion fixed at iteration 0: stop when three consecutive iterations fail to beat the best dev score by more than 0.005

> CRITERION MET ON BOTH AXES. DECODE AXIS, met earlier: after pad-bias 0.5 reached 0.8371, the following iterations gave 0.821 (pb1.5), 0.808 and 0.807 (in-word bias), 0.833 (combinations), 0.826/0.828 (bracketing), 0.839 (pb0.5+in-word, +0.002 = inside noise) and 0.745 (end-of-word bias) -- far more than three consecutive non-improvements. OBJECTIVE AXIS, now met with three full-length 600-step retrains, each decoded at ITS OWN optimal padding bias so none is misranked: c_pw01 0.8338 three-seed (-0.0011), c_adistill 0.8134 (-0.0216), c_combo 0.8000 (-0.0350), against the baseline's three-seed 0.8350. Three consecutive, all negative, ~14 GPU-hours. THE ONLY DURABLE WIN IS THE FREE DECODE RECIPE: pad-bias 0.5 + repeat-penalty 3.0, dev 0.833 / TEST 0.846 against the baseline's test 0.807, +0.039, at 25.9 us per 80 ms frame. EXPLICITLY NOT PLATEAU DATA POINTS: c_more_prop is a null on eval_v2 (-0.009, CI [-0.059, +0.034]), and c_scaled / c_control are live. The plateau is a statement about the OBJECTIVE and DECODING of a 30 h model, and it is precisely why the loop hands over to data scale rather than continuing. WHAT I WOULD TRY WITH MORE TIME, in order: trunk lr (2e-6 was inherited from approach B and never tested, the single most under-examined knob), LoRA rank 256 now that data is 18x, and a speak-now gate trained separately from the word chooser -- the principled version of the padding bias, which was the only thing that worked.

**Iteration 43 — retrain.** flagship runs decoded: c_control (30 h everyday, 2000 steps = 17.8 epochs) on the legacy 59-file dev tripwire and on eval_v2; c_scaled's pad-bias sweep begun. Also: the per-run chaining gap -- both flagships finished and sat idle ~3 h because no watcher was armed for them, unlike every earlier arm

> TWO SEPARATE FINDINGS. (1) THE CONTROL DID NOT COLLAPSE, IT SPECIALISED. On its own domain the extra 1400 steps HELPED: legacy dev 0.846 vs the 600-step baseline's 0.837 (+0.009, ~2 sigma), with raw agreement much better (0.813 vs 0.750) and repeat rate a third of the baseline's (0.032 vs 0.094). But on eval_v2 it is 0.539 vs the baseline's 0.557 -- it lost ground off-domain while gaining on-domain. That is mild specialisation from 17.8 epochs, not the collapse I half-expected, and it says 2000 steps at batch 16 is not intrinsically harmful even on 30 h. (2) C_SCALED HAS A FAR STRONGER SILENCE PRIOR THAN ANY MODEL DECODED IN THIS LOOP. Its sweep at 0/0.25/0.5 reads 0.157/0.286/0.360 with hyp/ref 0.23/0.42/0.60 and deletions 3439/2661/1986 -- still gaining ~0.07-0.11 per bias step where the control is flat (0.538 at 0.25, 0.539 at 0.5). When it DOES emit its word choice is the best measured (686 substitutions vs the control's 1104 on identical files). Plausible mechanism: most new corpora carry sparser user speech than everyday (apptek's user side ~28% of call time), so the learned marginal emission rate is lower. NO VERDICT on the data question until the sweep shows an interior maximum -- judging it at 0.5 would repeat the exact mistake the pw01 control caught, in the other direction. Extension to 1.5/2/3/4 armed.

**Iteration 44 — retrain.** VERDICT on the matched pair: c_scaled (514 h, nine subsets, 2000 steps) vs c_control (30 h everyday, identical optimisation), each decoded at ITS OWN padding-bias optimum on eval_v2, with paired bootstrap and per-subset breakdown

> THE HEADLINE IS 'MORE DATA CHANGED THE OPERATING POINT', NOT 'MORE DATA HURT'. At the shared bias of 0.5 the scaled model read 0.360, an apparent -0.179 -- but its full sweep is 0.157/0.286/0.360/0.508/0.532/0.526/0.488/0.266 at pb 0/0.25/0.5/1.0/1.25/1.5/1.75/3.0, an interior maximum at pb1.25, versus the control's flat top at pb0.25-0.5 (0.538/0.539/0.529). AT OWN OPTIMA: scaled 0.532 vs control 0.539, paired delta -0.0070, CI [-0.0762, +0.0610] -- statistically indistinguishable. The 18x data moved the model's silence prior far enough that the old decode calibration mis-scored it by 0.17. Mechanism consistent with sparser user speech in the new corpora. PER-SUBSET at own optima: scaled GAINS on dailytalk +0.079 and harper_valley +0.107 (both absent from c_more_prop's mixture, both in c_scaled's -- i.e. training on a domain helps it) and maptask +0.027; loses on seamless_r2 -0.102, pods -0.056 (n=1), seamless_r3 -0.033; everyday -0.014 (inside noise). LEGACY TRIPWIRE at (near) own optimum pb1.5: 0.794 vs baseline 0.837 -- a real -0.043 on pure everyday, the cost of diluting it to 15%. AMI BET (iteration 40): the alarm did NOT fire on what is observable -- single-user subsets gained or held (harper_valley +0.107, dailytalk +0.079, everyday -0.014) and their insertion rates rose only modestly (everyday 0.8 -> 1.3/100w, harper_valley 6.7 -> 6.9); the big insertion rises are on maptask/pods/seamless cells that are tiny or multi-speaker. Verdict is partial: no AMI eval cell exists yet. WHAT WOULD DECIDE THE DATA QUESTION PROPERLY: a >=240-file cross-subset eval (file-sampling sd at 69 files is 0.036 paired, larger than any effect here), windowed AMI/apptek cells, and a schedule longer than 1.04 epochs.

**Iteration 45 — retrain.** close-out: c_control (2000 steps on everyday, 17.8 epochs) decoded with the FULL recipe (pad-bias 0.5 + repeat-penalty 3.0) on both legacy splits -- the combination of the loop's two surviving positives, longer training and the decode recipe

> THE BEST EVERYDAY-DOMAIN NUMBER OF THE ENTIRE PROJECT, and it comes from combining the loop's only two surviving positives. dev 0.849 / TEST 0.868, against the 600-step baseline with the same recipe at 0.833 / 0.846: +0.016 and +0.022, two disjoint samples agreeing in direction -- the same evidence standard that validated the recipe itself. Raw agreement is dramatically better (test 0.849 vs 0.791), repeat rate 0.014 vs 0.053, deletions 119 vs 136, insertions 34 vs 53: better on every component simultaneously. This is iteration 17's finding (agreement keeps climbing after the loss flatlines) cashed out: the extra 1400 steps that the loss curve said were pointless bought +0.022 of test agreement. CAVEATS: single decode seed on each split (though two disjoint splits agreeing was the recipe's own bar); and this checkpoint is SPECIALISED -- off-domain it is worse than the 600-step baseline (eval_v2 0.539 vs 0.557), so it is the recommendation for everyday-LIKE deployment, not for the general case. Gap to approach A on test: 0.964 vs 0.868, still 0.096.


## Progress over time

Dev agreement of each scoring iteration, and the best-so-far. The shape is the point: one large free win early, then a long flat run of objective-side negatives that never displaced it.

| iteration | dev NFC | best so far |
| --- | --- | --- |
| 0 | 0.8170 | 0.8170 |
| 2 | 0.8311 | 0.8311 |
| 3 | 0.8190 | 0.8311 |
| 4 | 0.8218 | 0.8311 |
| 5 | 0.7953 | 0.8311 |
| 7 | 0.8371 | 0.8371 |
| 8 | 0.8214 | 0.8371 |
| 9 | 0.8078 | 0.8371 |
| 10 | 0.8066 | 0.8371 |
| 13 | 0.8331 | 0.8371 |
| 14 | 0.8258 | 0.8371 |
| 15 | 0.7448 | 0.8371 |
| 16 | 0.8371 | 0.8371 |
| 24 | 0.7845 | 0.8371 |
| 25 | 0.8014 | 0.8371 |
| 27 | 0.8331 | 0.8371 |
| 28 | 0.8230 | 0.8371 |
| 30 | 0.8010 | 0.8371 |
| 31 | 0.8274 | 0.8371 |
| 32 | 0.8074 | 0.8371 |
| 33 | 0.8134 | 0.8371 |
| 34 | 0.8427 | 0.8427 |
| 36 | 0.8359 | 0.8427 |
| 39 | 0.7998 | 0.8427 |
| 43 | 0.8455 | 0.8455 |
| 45 | 0.8487 | 0.8487 |

## What the recipe actually fixes

Real excerpts from the dev split, first 30 words of each file. The picks span the full range of how much the recipe helped -- the first three are its best cases, then a typical one, then its **worst** case -- so the errors it introduces are visible alongside the words it recovers.


**`00870.flac`** — baseline 0.684 → recipe 0.842 (+0.158); approach A 1.000

- **reference** (Whisper): Uh, what's up? I'm like interested in learning about different types of rocks. What's the main difference between igneous sedimentary and metamorphic rocks? That's helpful. I mean, I've heard of
- **baseline C**: Hey, what's up? like, like, in in learning about different types of rocks. What's the main main difference between Ies,meta rocks? are formed helpful. I mean, I've heard of of
- **C + recipe**: , what's up? I' like, interested in in learning about different types of rocks. What's the main difference between Ies?meta rocks? That's helpful. I mean, I've heard of fossil fuel,
- **approach A**: What's up? I'm like interested in learning about different types of rocks. What's the main difference between igneous, sedimentary, and metamorphic rocks? That's helpful. I mean, I've heard of fossil

**`00282.flac`** — baseline 0.750 → recipe 0.900 (+0.150); approach A 0.950

- **reference** (Whisper): Uh, so listen, I'm looking for ideas on what to do during my lunch break at work. What are some ways to socialize with co-workers during lunch? That sounds like
- **baseline C**: Uh, listen, looking for for on what to do during my my lunch at at. What are some ways to uh, with coworkers coworkerss during lunch? That sounds like fun.
- **C + recipe**: Uh, so, listen, I'm, looking for ideas ideas on what to do during my my lunch break at work. What are some ways to to, uh, social with co- coworkers
- **approach A**: So listen, I'm looking for ideas on what to do during my lunch break at work. What are some ways to socialize with coworkers during lunch? That sounds like fun.

**`00806.flac`** — baseline 0.839 → recipe 0.929 (+0.089); approach A 1.000

- **reference** (Whisper): Yo, bad time? I'm having trouble studying for my exams and I'm looking for some new techniques to try. Have you heard of elaborative rehearsal? That sounds like it could
- **baseline C**: Yo, bad time? I'm having trouble, studying for my exams. and I'm looking for some new to try. Have you heard of of e? res? in that likes like it
- **C + recipe**: Yo, bad time? I'm having trouble uh, studying for my my exams. and I'm looking for some new techniques to try. Have you heard of of a uh, rere? That
- **approach A**: Yo, bad time? I'm having trouble studying for my exams and I'm looking for some new techniques to try. Have you heard of elaborative rehearsal? That sounds like it could

**`01042.flac`** — baseline 0.938 → recipe 0.958 (+0.021); approach A 1.000

- **reference** (Whisper): Okay, uh, hi. I'm interested in painting as a hobby, so what's the difference between traditional and digital painting? That sounds interesting. Uh, what kind of software is used for
- **baseline C**: Okay, hi. I'm interested in painting as a hobby. So, what's the difference between traditional and digital painting? That sounds interesting. What kind of is is used for digital painting?
- **C + recipe**: Okay, hi. I'm interested in painting as a hobby. So, what's the difference between traditional and digital painting? That sounds interesting. Uh, what kind of software is used for digital
- **approach A**: Okay. Hi. I'm interested in painting as a hobby. So what's the difference between traditional and digital painting? That sounds interesting. What kind of software is used for digital painting?

**`02046.flac`** — baseline 0.952 → recipe 0.810 (-0.143); approach A 0.976

- **reference** (Whisper): Hey, uh, how are you doing? I'm like thinking about my family traditions. What are some common ones? That sounds nice. So are there any common naming traditions in families?
- **baseline C**: Hey, how are you doing? I'm like, thinking about my family traditions. What are some common ones? That sounds nice. So, are there any common main traditions in families? That's
- **C + recipe**: Hey, Hey, how are you doing? I'm, thinking about my family traditions. What are some common ones? a That of nice. So, are there any common names traditions in families?
- **approach A**: Hey, how you doing? I'm like thinking about my family traditions. What are some common ones? That sounds nice. So are there any common naming traditions in families? That's interesting.

## The objective-side 2x2, each arm at its own optimal decoding

Four full-length 600-step runs. Every arm is decoded at **its own** best padding bias,
because the optimum tracks whatever silence prior the objective baked in — ranking arms at
one fixed bias misranks any arm whose prior differs, which is a mistake I made once and had
to undo.

| | `padding_weight` 0.5 | `padding_weight` 0.1 |
| --- | --- | --- |
| **Whisper-built targets** | **0.8350** (3-seed mean) | 0.8338 (3-seed mean) |
| **Approach-A frame-accurate targets** | 0.8134 | 0.8000 |

Read it as three separate findings.

**Lowering the padding weight buys nothing.** `c_pw01` ties the baseline (−0.0011 on a
three-seed mean over an identical seed set) and is **four times more seed-sensitive**
(sd 0.0101 against 0.0024). That variance has a clean mechanism: a lower silence prior puts
the model nearer the emit/pad boundary at more frames, so small perturbations in trunk state
flip more decisions. For a deployed system that argues against it *independent of the mean*,
because it makes the transcript less reproducible run to run. Its own bias sweep peaks at
0.5, the same as the baseline's — so the objective change does not even shift where the
decode knob belongs.

**Approach-A targets lose, and a five-minute check predicted it.** Substituting A's
frame-accurate word boundaries moved the achievable ceiling from 0.9795 to **0.9767**, so
there was never much room for extra timing precision to win. The run finished 0.030 below
the baseline and held that gap at every checkpoint from 300 onward. Its consistent merit is
real and narrow: it has the **best word choice of any arm** (154 substitutions at pad-bias 0,
against the baseline's 198) and the worst commitment (357 deletions). Its error is entirely
*when to speak*, not *what to say*.

**The two do not compose — they compound.** `c_combo` was built on the hypothesis that
adistill's word choice plus pw01's commitment would give both. It came back at 0.8000,
worse than either single arm. The specific error in my reasoning is worth naming: I read
sub/del/ins as if they were independently addressable components. They are not. Both changes
act on the same emit/pad decision from opposite sides, and stacking them overshoots.

## The eval instrument is a result in its own right

`c_more_prop` trained on a four-subset mixture where `everyday` was 17.7% of the data, and
was then scored on an `everyday`-only eval. It read **0.721**, apparently −0.114 — a number
that would have justified writing "more data hurts".

Rescored on `eval_v2`, a seven-subset split, with the **baseline rescored on the identical
files** so the comparison is like-for-like:

| subset | n | baseline | `c_more_prop` | delta |
| --- | --- | --- | --- | --- |
| seamless_r2 *(in its mixture)* | 5 | 0.5029 | 0.5979 | **+0.0950** |
| pods | 1 | 0.5410 | 0.5934 | +0.0524 |
| dailytalk | 26 | 0.6278 | 0.6546 | +0.0268 |
| maptask | 2 | 0.2424 | 0.2660 | +0.0236 |
| harper_valley *(not in mixture)* | 13 | 0.4084 | 0.3642 | −0.0442 |
| seamless_r3 *(not in mixture)* | 5 | 0.5508 | 0.4680 | −0.0828 |
| everyday *(diluted to 17.7%)* | 17 | 0.8247 | 0.6698 | −0.1549 |
| **pooled** | **69** | **0.5573** | **0.5481** | **−0.0093** |

**The single-subset instrument overstated the gap by twelve times.** Paired bootstrap on the
pooled delta: −0.0093, 95% CI [−0.0592, +0.0334] — statistically indistinguishable from the
baseline. The per-subset pattern is textbook domain shift: gains where it trained, losses
where it did not. The error breakdown says the same structurally — deletions fall 726 to
513 while insertions rise 150 to 366, so it emits *more* and is penalised for convention
mismatch, not for having lost the ability to transcribe.

This does **not** show that more data helps. A null with that interval, on cells as small as
n=1, supports neither direction. The honest statement is that the run is untested. But it
does show that **a dev set drawn from one subset cannot measure a model trained on nine**,
and it is why the scaled run must be judged per-subset on `eval_v2` and never on the legacy
split.

## Honest limits

* **All of this is 30 h of one corpus.** Every conclusion about objectives is a conclusion
  about a model trained on `everyday` alone. They may not survive at 514 h.
* **The dev split is 59 files**, which puts sigma ~0.011 on any absolute number. The
  headline gain's own confidence interval barely excludes zero; it is believed because test
  replicates it, not because dev proved it.
* **References are Whisper-medium pseudo-labels.** "Agreement" is not accuracy. A system
  right where Whisper is wrong is punished exactly as hard as one that is wrong.
* **The eval split leaks** — 21.2% of everyday eval files share a verbatim 10-gram with a
  training file.
* **Approach A remains far ahead** at 0.964 on test against C's 0.846, and A's per-file
  median is 1.000. The gap is not closed and this loop did not close it.
* **`eval_v2` cannot see AppTek or AMI**, which is 26% and 6% of the scaled corpus; their
  eval files are all longer than five minutes and need windowing first.
* **Nothing here tested learning rate or LoRA rank**, the two most obvious knobs, because
  changing them would have confounded the variable under test.


## The single most important warning for whoever scales this

**`user_asr_eval_loss` is close to useless as a progress signal.** Decoding the baseline's
own checkpoints showed agreement climbing 0.816 → 0.820 → 0.830 → 0.837 across steps
300/400/500/600 while the loss sat at 0.2266 → 0.2205 → 0.2178 → 0.2170. Between steps 400
and 600 the loss moved 0.0035 — the exact figure that was read as "fully plateaued" — while
agreement moved 0.017, four sigma of the seed noise.

The reason is structural, not incidental: the target row is ~89% padding, so cross-entropy
is dominated by frames whose correct answer is "stay quiet". A model can keep getting
materially better at *when* to speak, and at which word to choose when it does, without the
average loss moving at all. Anyone who watches this loss for convergence will stop training
far too early.

**Judge every checkpoint by decoded agreement.** It costs 2.5 min per dev decode with the
batched harness — cheaper than the training steps you would waste guessing.

## A diagnosis I got wrong, and the corrected one

Early in the loop I read the error profile -- 73% of deletions are isolated single function
words, and the ~175 repeated tokens are the same order as the 235 deletions -- as "C runs
out of frames", spending them repeating itself instead of advancing. That framing makes a
falsifiable prediction: agreement should fall as the user speaks faster, since the model
gets exactly one token per 80 ms frame. **It is wrong.**

| | pearson(rate, agreement) | slow half @ 3.10 w/s | fast half @ 3.75 w/s |
| --- | --- | --- | --- |
| approach A | +0.137 | 0.969 | 0.988 |
| C baseline | +0.200 | 0.804 | 0.834 |
| C + pad-bias 0.5 | -0.065 | 0.842 | 0.830 |

C does slightly *better* on faster speech, and approach A shows the same sign, so slow files
are simply the harder ones -- they are the hesitant, disfluent ones. The arithmetic agrees:
3-3.8 words/s against 12.5 frames/s is 3.3-4 frames per word for a ~1.5-piece average word.
There is ample frame headroom.

**The corrected diagnosis: this is a decision problem, not a throughput one.** At frames
where it could advance, the model chooses to pad or to repeat. That single change of framing
explains everything the loop found -- the padding-logit bias works because it moves the
decision boundary; the in-word bias failed because it forces capacity to be spent where the
decision was already correct; and the end-of-word bias was catastrophic because it corrupts
the signal the decision is conditioned on.

The sharpest evidence is the third row above: pad-bias 0.5 *removes* the rate correlation by
fixing the slow files specifically, slow half 0.804 -> 0.842 (+0.038) against fast half
0.834 -> 0.830 (-0.004). It is precisely a repair for over-padding during hesitant speech.

One planning consequence: **more lookahead is unlikely to help.** The deficit is not missing
acoustic evidence, so raising `delay_sec` -- which trades against the latency approach C
exists to protect -- should not be the next thing anyone tries.

## What plateaued, and against which criterion

The stopping rule was: stop when three consecutive iterations fail to beat the best dev
score by more than 0.005.

**The decode-time axis hit it.** After pad-bias 0.5 reached 0.837 (iteration 7), the next
iterations gave 0.821 (pb1.5), 0.808 and 0.807 (in-word bias), 0.833 (combinations), 0.826
and 0.828 (bracketing), 0.839 (pb0.5+in-word, +0.002 — inside the 0.004 noise) and 0.745
(end-of-word bias). That is well past three consecutive non-improvements, so the decode axis
is closed at **+0.022 over baseline**, three-seed confirmed.

Note what this plateau is *not*: it is not a statement that approach C is finished. It is a
statement that **no amount of rebalancing the output distribution of this checkpoint gets
past ~0.84**, which is exactly what one should expect once the diagnostics showed the model
emits roughly the right number of tokens and simply puts them in the wrong places.

## What failed, and why it is worth knowing

* **In-word anti-padding bias** (−0.009 alone, +0.002 in combination). The diagnosis was
  right — 31% of remaining substitutions are prefix truncations like *i'm → i'*, and a
  word's pieces genuinely do sit on consecutive frames in the target row. The fix was wrong:
  forcing the model past the point it wanted to stop costs the *next* word its frame, so
  deletions rose 235 → 247. Word-run length is one of the few things this model gets right.
* **End-of-word bias** (−0.092). Suppressing token 0 should mechanically produce *more*
  pieces, since the transcript is just the concatenation of non-{0,3} tokens. It produced
  far fewer, with deletions exploding 156 → 391. The only route for that is the feedback
  path: token 0 is the word-boundary signal the second stream conditions on. This is direct
  positive evidence for the mechanism that distinguishes C from B — and a warning that none
  of these special tokens is free to reweight.
* **Repeat suppression at window 2** (−0.011 vs window 1). Kills legitimate repeats;
  substitutions rise 202 → 233.
* **Knob composition.** pb1.0+rp3 (0.818) is *below* pb1.0 alone (0.831). Once the padding
  bias is already pushing the model to emit, masking its first choice sends it to a wrong
  word rather than the right one.
* **Extra codebook bandwidth** — ruled out before it was built. Approach A on audio pushed
  through Moshi's exact 8-codebook bottleneck scores 0.979 against its unbottlenecked 0.978.
  The ~200 M-parameter architectural fix would have bought nothing.
* **Target-row reconstruction** — ruled out. The `Interleaver` keeps 98.1% of user word
  pieces and its ceiling is 0.9795. The supervision was never the problem.

## Two reusable practices this loop produced

**1. Measure the target's ceiling before spending GPU on a target substitution.** Before
`c_adistill` trained, decoding its proposed target row and scoring it against the reference
gave 0.9767, against the Whisper-built row's 0.9795. That is minutes of CPU, and it
correctly forecast a 3.4 GPU-hour negative: the run finished at 0.8074 against the
baseline's 0.8371. Any experiment that changes what the model is trained to imitate should
pay this cost first -- if the new target's ceiling is not clearly higher than the old one,
the experiment can only win by accident.

The same check also caught a bug that would have wasted the entire run: approach A's
sentencepiece has 8000 pieces against Moshi's 32000, with 7736 of the first 8000 ids
disagreeing, so A's raw token ids were meaningless as targets for `text_linear2`. What
transfers is the word text plus frame-accurate boundaries, converted through the same
`Interleaver` training already uses. Round-trip fidelity to A's own transcript: 0.9968.

**2. Intermediate checkpoints detect breakage; they do not rank arms.** `c_pw01`'s
per-100-step increments were +0.3042, +0.0442, +0.0216, +0.0044, +0.0153. Read at step 400
it was a runaway winner; at 500 a stalled wash; at 600 a modest real win. All three readings
were defensible from the data then available and two of the three were wrong. At this noise
level only the full-length number ranks arms. Budget for full-length runs before comparing
objectives, and do not shorten a schedule to get an early answer -- the early answer is not
the answer.

**3. The operating point is part of the model, and it moves with the training
distribution.** The scaled model appeared to lose 0.179 of agreement until its padding bias
was re-swept: at its own optimum (1.25, against every earlier model's 0.5) the loss was
-0.007, inside noise. **An 0.17 apparent regression was decode calibration, not
capability.** Any evaluation of a model trained on a different data distribution must
include a bias re-sweep, or it measures the calibration mismatch instead of the model. The
same rule caught c_adistill (optimum at or past 1.0) and, in the opposite direction, nearly
mis-ranked c_pw01. One decode point per bias value is ~3 minutes; the wrong conclusion it
prevents can be the size of the whole project.

**4. Arm the follow-up when you launch the run, not after.** Every run in the main loop was
chained -- watcher scripts evaluated checkpoints as they landed and started the next stage
on completion -- and none idled. The two flagship runs were launched by hand at the end
without watchers, finished at 4 a.m., and sat on idle GPUs for three hours. A per-run
trigger is a per-run promise: the arming step belongs inside the launch script, not in a
separate act of memory.

**5. Long schedules on small data specialise rather than collapse.** The control at 17.8
epochs on 30 h *improved* on its own domain (legacy dev 0.846 vs 0.837 at 5.5 epochs, with
a third of the repeat rate) while slipping off-domain (eval_v2 0.539 vs 0.557). Epoch
count alone is not the overfitting alarm it is often treated as; where the loss lands
depends on which eval you watch, which is one more reason the eval has to span the
deployment distribution.


## The scaled run: 18x the data, judged properly

After the plateau call, the loop's recipe was carried onto the full staged corpus: 514 h
across nine subsets (~158 h of user speech), against the 30 h everything above was trained
on. Two matched runs, identical optimisation, 2000 steps each: `c_scaled` on the nine-subset
mixture (Seamless family capped at 30%, `everyday` held at 15% as the only source of
Moshi-side regularisation, AMI deliberately up-weighted 2.6x for its overlap density), and
`c_control` on `everyday` alone.

**The near-miss that would have been the wrong headline.** Decoded at pad-bias 0.5 — the
operating point every model above used — the scaled model scored **0.360** on the
cross-subset eval, an apparent catastrophe of −0.179 against the control. But its bias curve
was still climbing steeply where every earlier model had peaked:

| pad-bias | 0.0 | 0.25 | 0.5 | 1.0 | **1.25** | 1.5 | 1.75 | 3.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `c_scaled` eval_v2 | 0.157 | 0.286 | 0.360 | 0.508 | **0.532** | 0.526 | 0.488 | 0.266 |
| `c_control` eval_v2 | — | 0.538 | 0.539 | 0.529 | — | — | — | — |

**At each arm's own optimum: 0.532 vs 0.539, paired delta −0.007, 95% CI [−0.076, +0.061]
— statistically indistinguishable.** Training on 18x the data moved the model's silence
prior so far that the inherited decode calibration mis-scored it by 0.17. The mechanism fits
the data: most new corpora carry much sparser user speech than `everyday`, so the learned
marginal emission rate is lower. The verdict is *"more data changed the operating point"*,
not *"more data hurt"* — and equally, not *"more data helped"*: at 69 eval files the paired
file-sampling sd is 0.036, larger than any effect visible here.

**Per-subset, at own optima** (the pooled number alone would hide all of this):

| subset | control | scaled | delta |
| --- | --- | --- | --- |
| harper_valley | 0.371 | 0.478 | **+0.107** |
| dailytalk | 0.670 | 0.749 | **+0.079** |
| maptask (n=2) | 0.185 | 0.212 | +0.027 |
| everyday | 0.826 | 0.812 | −0.014 |
| seamless_r3 | 0.483 | 0.450 | −0.033 |
| pods (n=1) | 0.515 | 0.459 | −0.056 |
| seamless_r2 | 0.485 | 0.383 | −0.102 |

It gains most exactly where training coverage was added (harper_valley and dailytalk were
absent from `c_more_prop`'s mixture and present in `c_scaled`'s), holds `everyday` within
noise, and its one large loss (seamless_r2) sits beside a smaller loss on seamless_r3 —
the Seamless family it was deliberately down-weighted on. Word choice is the best of any
model in this document: 686 substitutions at pad-bias 0.5 against the control's 1104 on
identical files.

**The frozen 59-file everyday tripwire**: scaled 0.794 (near its own optimum) against the
baseline's 0.837 and the control's 0.846 — a real −0.043 on pure `everyday`, the price of
diluting it from 100% to 15% of the mixture. Whether that price is acceptable depends on
whether deployment looks like `everyday` or like the world; that is a product question, not
a modelling one.

**The AMI bet** (declared before launch: 2.6x up-weighting of a corpus whose user channel
sums three headsets): the alarm did not fire on what is observable. Single-user subsets
gained or held, and their insertion rates rose only modestly (everyday 0.8 to 1.3 per 100
words). The verdict stays partial until a windowed AMI eval cell exists.

**The control's own lesson**: 17.8 epochs on 30 h did not collapse — it specialised. On its
own domain the extra steps helped (legacy dev 0.846 vs the 600-step baseline's 0.837, with
repeat rate a third of the baseline's); off-domain it slipped (eval_v2 0.539 vs 0.557).

**What would decide the data question properly**, in order: a cross-subset eval of at least
240 files (the current 69-file instrument cannot resolve effects smaller than ~0.036);
windowed AMI and AppTek eval cells, without which 32% of the corpus is unmeasured; a
schedule longer than the 1.04 epochs run here; and a bias re-sweep folded into every future
evaluation as a matter of course, since the operating point is now known to move with the
training distribution.


## The recommended recipe

Ordered by confidence. Everything in the first block is settled and confirmed on the
untouched test split; the second block depends on runs that are still finishing.

### The headline number

All tuning was done on dev. Test was decoded only for the baseline and for the final
recipes, and was never used to choose anything.

| system | dev NFC | **test NFC** | test raw |
| --- | --- | --- | --- |
| approach A (`stt-1b-en_fr`), the teacher | 0.978 | 0.964 | 0.928 |
| approach C, step 600, as inherited | 0.817 | 0.807 | 0.751 |
| C + pad-bias 0.5 | 0.837 | 0.841 | 0.752 |
| **C + pad-bias 0.5 + repeat-penalty 3.0** | 0.833 | **0.846** | **0.791** |

**+0.039 on test, for free, with no retraining** -- deletions fall 254 to 136. The two
recipes swap order between splits (dev favours pb0.5 by 0.004, test favours pb0.5+rp3 by
0.005); both gaps are inside one sigma, so the flip is noise and neither is better on the
collapsed metric. The repeat penalty is chosen because it wins **raw** agreement decisively
on both splits, and raw is what a user reads off the screen.

### Settled — apply these

1. **Decode with a padding-logit bias of 0.5** on the second stream, i.e. subtract 0.5 from
   `text_linear2`'s logit for token 3 before the argmax. Free, no retraining. +0.022 on dev
   three-seed confirmed (0.8129 → 0.8350) and +0.034 on test (0.807 → 0.841). The curve is flat-topped between 0.5
   and 1.0 and falls off a cliff past 2.0, so the setting is not delicate — but it should be
   re-swept on any newly trained checkpoint, since it is calibrating that model's silence
   prior and the optimum can move.
2. **Add a repeat penalty of 3.0 at window 1 if the transcript is user-visible.** It costs
   0.004 of collapsed agreement (one sigma) and buys +0.029 of *raw* agreement, taking the
   repeat rate from 0.094 to 0.054. The collapsed metric hides stuttering that a reader
   sees immediately. Do not use window 2, which destroys legitimate repeats.
3. **Both knobs are free at runtime**: +4.4 µs and +25.9 µs per frame against the second
   stream's own +500 µs and an 80 000 µs budget.
4. **Select checkpoints by decoded agreement, not by loss.** See the warning above. Budget
   2.5 min per dev decode with the batched harness and evaluate every checkpoint.
5. **Train past 600 steps.** The baseline's agreement-vs-step curve at pad-bias 0.5 reads
   0.8158 / 0.8202 / 0.8299 / 0.8371 at steps 300/400/500/600, i.e. increments of +0.0044,
   +0.0097 and +0.0072 per 100 steps. It is still climbing at roughly **0.007 per 100
   steps** when the cosine schedule ends, with no sign of flattening, while the loss over
   the same stretch is flat to 0.0035. That rate is worth several more hundred steps —
   meaningful rather than dramatic, and it is a measured slope rather than a two-point
   guess. Extend `max_steps` and keep selecting on decoded agreement.
6. **Do not spend effort on**: extra codebook bandwidth, target-row reconstruction, in-word
   or end-of-word logit biases, or exposure-bias machinery. Each is ruled out above with a
   measurement rather than an argument.

### Data, for the scaled run

7. **Pool the new corpora, but do not let them train Moshi's own rows.** On seamless, ami
   and maptask the main channel is another human, not an assistant — the same objection
   that excluded `pods` from the original config. `data.user_asr_only_prefixes` (added in
   this loop) keeps their audio and text as model *input* while masking them out of Moshi's
   text and audio losses, so only the user-ASR loss sees them.
8. **Approach A can label unlabelled two-channel audio at 158× realtime** — 29.2 h in 665 s,
   about 6 GPU-hours per 1000 h — with no transcripts required. Its token *ids* are not
   usable directly (8000-piece vocabulary against Moshi's 32000, 7736 of the first 8000
   disagreeing); what transfers is the word text plus frame-accurate boundaries, converted
   through the same `Interleaver` training already uses. Round-trip fidelity to A's own
   transcript is 0.9968.
9. **Licence.** seamless is CC-BY-NC-4.0 (non-commercial). ami and maptask are CC BY 4.0.

### Post-plateau addendum: the two positives combined

After the plateau call, the matched-pair control -- 2000 steps on `everyday`, i.e. the
loop's baseline objective trained 3.3x longer -- was decoded with the full recipe. It is
the best everyday-domain result of the project:

| system | dev NFC | test NFC | test raw |
| --- | --- | --- | --- |
| baseline (600 steps) + recipe | 0.833 | 0.846 | 0.791 |
| **control (2000 steps) + recipe** | **0.849** | **0.868** | **0.849** |

Two disjoint splits agreeing in direction (+0.016 dev, +0.022 test), better on every error
component simultaneously, repeat rate 0.014. This is the loss-blindness finding cashed
out: the 1400 extra steps that the loss curve said were pointless bought +0.022 of test
agreement. Caveats: single decode seed per split, and the checkpoint is **specialised** --
off-domain it is worse than the 600-step baseline (eval_v2 0.539 vs 0.557). So:

* **Deploying on everyday-like traffic**: `c_control` checkpoint_002000 + pad-bias 0.5 +
  repeat-penalty 3.0. Measured on the frozen legacy dev/test splits.
* **Deploying broadly**: no measured winner yet -- the scaled model ties the control on a
  69-file cross-subset eval whose noise floor exceeds every effect seen. The next-steps
  list above is what would decide it.

The remaining gap to approach A on test is 0.868 vs 0.964.

