# The approach-C iteration loop

Everything used to evaluate and improve the second text stream, plus the full record of
what was tried. The narrative version, with playable examples, is the "Forty-Three
Attempts" report page; this directory is the reproducible half.

## The record

| file | what it is |
|---|---|
| `ledger.jsonl` | one entry per iteration (46), scores computed not transcribed |
| `proposals.md` | the improvement ideas, as proposed before any was run |
| `report.md` | the final report, generated from the ledger |

## The harness

| script | what it does |
|---|---|
| `ceval.py` | batched streaming decode of a manifest through Moshi + second stream, exactly as `moshi.server --user-asr-second-stream` steps it; carries the decode-recipe knobs (`--pad-bias`, `--repeat-penalty`) |
| `cscore.py` | agreement scorer: raw / no-fillers / no-fillers-collapsed vs Whisper references |
| `curves.py` | consolidates per-checkpoint decodes into agreement-vs-step curves |
| `make_eval_v2.py` | builds the cross-subset eval split (seeded from per-subset `eval.jsonl`, never `_all_`) |
| `check_contamination.py` | gate: no protected eval file may appear in any train manifest |
| `subset_score.py` | per-subset breakdown of an eval_v2 decode |
| `target_ceiling.py` | pre-flight for target-substitution experiments: measures the achievable ceiling before spending GPU-hours (predicted the A-distillation negative) |
| `paired_power.py`, `agree_power.py` | the two noise floors: decode-seed sigma (~0.004, for ranking arms on identical files) and file-sampling sigma (~0.011 at 59 files, for absolute numbers) |

## The two rules the loop kept re-learning

1. **Decode at each model's own operating point.** The padding-logit optimum moves with
   the training data (0.5 for the 30 h models, ~1.25 for the 514 h one); a shared bias
   mis-scored the scaled model by 0.17.
2. **Judge by decoding, not by loss.** ~89% of target frames are padding, so the CE is
   nearly blind to transcription quality; the last 1400 steps the loss called pointless
   bought +0.022 of test agreement.
