# Training Dragonfly

How the served models were trained, and how to train them again with more data. For specialists trained from the UI,
see [SWARM](SWARM.md#train-your-own-ui--specialist-in-minutes). For the metrics and results, see [MODEL](MODEL.md).

The optional [Gemma 12B coding and math experiment](../agent/README.md#gemma-12b-coding-and-math-trial)
trains a separate adapter on synthetic examples. It leaves the NA Dragonfly models and routing unchanged.
Use the [Vision Training Dashboard](../agent/README.md#vision-training-dashboard)
to label local images, train a separate Gemma adapter and review held-out answers.
[Dragonfly Unified 12B](#dragonfly-unified-12b) supports incremental training from approved adapters.

```mermaid
flowchart LR
    D["public data<br/>fetch · convert"] --> MX["build_mix.py<br/>dedupe · screen against<br/>every test split · per-source caps"]
    MX --> M["tier M<br/>Qwen3-4B + LoRA"]
    M --> DS["distill_targets.py<br/>M's calibrated probabilities<br/>50/50 with the labels"]
    DS --> S["tier S<br/>ModernBERT, all weights"]
    M & S --> C["tune_cascade.py<br/>threshold on calibration"]
    C --> E["evaluate once on test<br/>(compare_systemone)"]
    E -- "adopt only if better" --> SV["serve"]
    RV["Review page<br/>labelled production data"] --> MX
```

## The recipe

Every step is one command of `scripts/train_recipe.sh`. The GPU steps run in the Docker `trainer` service, so they
survive terminal restarts. Stop serving first (`docker stop dragonfly-model-service dragonfly-perception
dragonfly-trainer-worker`); training needs the GPU.

| Step | Command | Time (RTX 3090 Ti) | Output |
|---|---|---|---|
| 1. Data | `scripts/train_recipe.sh data` | minutes (downloads) | `data/mix-v2/{train,calibration}.jsonl`, `report.json` |
| 2. Tier M | `scripts/train_recipe.sh m` | ~2.4 h per epoch of mix-v1; ~3.5 h per epoch of mix-v2 | `runs/dragonfly-m4b-v2` |
| 3. Soft targets | `scripts/train_recipe.sh distill` | ~20 min | `data/mix-v2/train.distilled.jsonl` |
| 4. Tier S | `scripts/train_recipe.sh s` | ~35 min (base) / ~1.5 h (large) | `runs/dragonfly-s3` |
| 5. Cascade | `scripts/train_recipe.sh cascade` | ~10 min | the threshold, and one test measurement |
| 6. Evaluate | serve the new checkpoints, then `scripts/train_recipe.sh eval` | ~10 min | `runs/recipe-*.json` |

Settings are environment variables: `MIX`, `M_INIT`, `M_OUT`, `S_BACKBONE`, `S_OUT`, `EPOCHS_M`, `EPOCHS_S` (see
the script's header).

## Data

| Mix | Questions | Sources |
|---|---|---|
| mix-v1 | 32,931 | decision-v2, Kev decision-v8, public-pool-v6, devtools-v1, longstate-v2, typed-decisions train |
| mix-v2 | 47,420 | mix-v1 + CLINC150 (CC-BY-3.0), HellaSwag (MIT), SNLI (CC-BY-SA-4.0), Civil Comments (CC0), GoEmotions (Apache-2.0), 2,900 each |

- **No test leakage:** `build_mix.py` drops every training record whose document appears in the decision-v2 test or
  calibration split or the typed-decisions test split (by normalised text and by Kev's text hash).
- **No source dominates:** new public sources are capped (`convert_public.py --cap`), sampled with a fixed seed from
  their *train* splits only.
- **Calibration covers every source:** 100 records of typed-decisions and of each public source are held out for
  fitting the temperature.
- **Licences:** only permissive sets, so checkpoints stay publishable. Non-commercial sets (ANLI, Financial
  PhraseBank) are deliberately left out.
- **Your own data:** export reviewed production decisions from the Review page (training JSONL) and add the file to
  `SOURCES` in `build_mix.py`, or train a specialist on it directly.

## Settings that matter

- **Tier M:** LoRA r=16 on all 7 projections, frozen bf16 base, gradient checkpointing, batch 8. The pointer head has
  a LayerNorm (`head_norm`, the default): without it, Qwen3-4B training diverged (loss 17 at step 1,000).
  Learning rates: LoRA 1e-4 and head 3e-4 from scratch; 5e-5 / 1.5e-4 when continuing with `--init`.
- **Tier S:** all weights trained, lr 3e-5 (head 1e-3), 3 epochs, on soft targets: 50% one-hot label + 50% tier M's
  calibrated probabilities. Distillation moved tier S from 68.2% to 80.1% on decision-v2 (with mix-v1).
- **Option order:** every training step shuffles the options, so neither tier learns a position bias (tier M is
  order-invariant by construction anyway).
- **Warm start:** `dragonfly-train --init <checkpoint>` continues from a trained model (same tier and backbone). This
  is how more data is added without starting over, and how specialists start from the general model.

## Adopting a new model

A new checkpoint replaces the served one only when it is better on held-out data, measured the same way as before:

1. `dragonfly-train` reports test metrics in `metrics.json` (accuracy, ECE, auto-rate at 5% error, order flips).
2. `tune_cascade.py` picks the threshold on the calibration split and measures the cascade once on test.
3. Serve it and run `scripts/train_recipe.sh eval` (both suites, identical requests, answer cache bypassed).
4. Record the numbers in `docs/MODEL.md` with the hardware; then update `docker/.env` (`DRAGONFLY_CHECKPOINT`,
   `DRAGONFLY_CHECKPOINT_M`, `DRAGONFLY_CASCADE_THRESHOLD`).

## Results of the v0.2/v0.3 training runs

All measured on an RTX 3090 Ti. The decision-v2 test is 1,440 questions, typed-decisions test is 2,000 decisions.
The cascades were tuned on mix-v1 calibration (see the note below) and measured once on the decision-v2 test.

| Run | decision-v2 | typed-decisions | Notes | Adopted? |
|---|---|---|---|---|
| M-4B: Qwen3-4B, mix-v1, 1 epoch | 86.2% (ECE 0.047) | 79.3% (ECE 0.131) | | **yes, served** |
| M-4B v2: + 1 epoch on mix-v2 (`--init`) | 86.2% (ECE 0.058) | 79.3% (ECE 0.186) | worse calibration; score questions 61.3% → 58.3% | no |
| S2: ModernBERT-base, mix-v1, distilled from M-4B | 80.1% (ECE 0.063) | | order flips 4.5% | replaced |
| S-large: ModernBERT-large, mix-v1 | 81.5% (ECE 0.057) | | cascade: 23% fewer escalations than S2 (the bar was 25%), 2.6× the parameters | no |
| S3: ModernBERT-base, mix-v2, distilled from M-4B v2 | 80.4% (ECE 0.053) | | order flips 4.9% | no |
| **S3p: packed ModernBERT-base, same data as S3** | **81.7%** (ECE 0.053) | | **0 order flips**; 2.8× faster per typed-decisions request (8.2 vs 22.7 ms, 369 vs 802 tokens) | **yes, served** |

| Served cascade | decision-v2 test | Escalated to M |
|---|---|---|
| S2 + M-4B, threshold 0.70 (before) | 84.4% | 26.2% |
| **S3p + M-4B, per type `choice=0.65,noul=0.85,score=0.4`** | **84.7%** | **16.3%** |

**What we learned:**
- **Packing helps accuracy too, not only speed.** The same data and backbone scored +1.3 points when the document
  is read once and the options are isolated (no position bias to learn).
- **More public data didn't improve the 4B model.** The five added sources (CLINC150, HellaSwag, SNLI, Civil
  Comments, GoEmotions) left accuracy unchanged and hurt calibration on both test suites. They stay in mix-v2 for
  tier S, where the packed model trained on them is the best measured.
- **Tune the cascade on the tier M model's own calibration distribution.** With M-4B v1, tuning on mix-v2
  calibration (sources M never saw) picked thresholds that escalated almost nothing. Tuning on mix-v1 calibration
  gave the result above.

## Gemma as a teacher for NA Dragonfly

Develop the two models independently. After improving Gemma, compare the
candidate with the previous teacher on a separate labelled decision set.
Check accuracy by task and invalid answer rates. Choose a better approved
adapter in **Models & rollback** for the tasks where it improves. A coding
benchmark alone does not establish decision quality.

1. In Unified Chat choose **NA Dragonfly**. Run a decision using a training
   example that you are allowed to retain. Keep validation, benchmark and test
   examples out of the workflow.
2. Open **Prepare a training example with Dragonfly Core** and click **Ask Dragonfly Core**.
   This separate call uses the active approved adapter to propose one index.
   It receives the document, question and ordered options without the NA Dragonfly
   prediction. The reviewer can correct the answer before saving.
3. Confirm the verified answer and choose **Save reviewed example**. The
   latest suggestion across tabs can be approved once. The private file
   `unified/core-reviewed.jsonl` under the pilot directory records the
   original input, typed label, suggested index, adapter identity and SHA-256.
   Corrections supply hard labels. No Gemma probabilities are inferred.
4. Screen for duplicates and overlap with evaluation data. Mix the approved
   records with representative NA Dragonfly training data. Use the existing
   `dragonfly-train` workflow with `--init` pointing to the matching Tier S
   checkpoint, the mixed `--train` file, separate `--calibration` and `--test`
   splits, and a fresh `--out` directory. Release Gemma GPU memory first.
5. Compare accuracy, calibration, regressions and latency against the prior
   encoder. Set DF_NA_CANDIDATE for a [manual checkpoint comparison](../agent/README.md#manual-inference-paths).
   Check individual task families as well as aggregate results. Include new
   wording and task formats alongside examples generated from training templates.
   Only promote a reviewed candidate by setting DF_CORE_CHECKPOINT
   before restarting Unified Chat. Retain the prior directory for rollback.
   Saving labels never retrains or replaces either running model.

## Software development trials

Keep the two training tasks separate. For Dragonfly Core, continue the
active approved LoRA adapter with original explanations, troubleshooting
examples and small implementation tasks. Keep the base frozen and retain
the mixed chat and vision fixtures. For NA Dragonfly, use a separate Tier S
checkpoint and labelled decisions about source code, API selection, program
output and engineering tradeoffs. Replay representative earlier examples
and calibrate on a separate split. Keep data and outputs under the private
pilot directory. No manual chat selection is a training label.

Before training, reserve distinct questions for web development, Three.js,
x86-64 assembly, C++, C#, Java and engineering reasoning. Check the reference
implementations with the same compiler and runtime as the generated code.
Run code only in isolated, resource-limited containers with networking off.
Distinguish fixed-choice accuracy, executable tests and template-generated
traces. Report individual subject results and general benchmarks separately.

For a Core software trial, save the verified counts in candidate metadata
under `softwareEvaluation`. Each of `questions`, `programs` and `traces` contains integer
`before`, `after` and `total` counts from the same tasks. Each result can
also include a `topics` list with a display `name` and the same three
counts per subject. Check that these add up to the aggregate counts.
An invalid aggregate count or a drop in any total blocks approval.
The original six checks still apply. In **Models & rollback**, expand a
score to compare subjects. A lower subject score is flagged even if the
total is unchanged. Review these tradeoffs before activating a candidate.
For NA trials, compare against the default and the actual starting checkpoint.
Use [manual selection](../agent/README.md#manual-inference-paths) before
considering a change to the default.

## Engineering trials

Open [Latest results](http://127.0.0.1:3213/#models) and expand Core or NA
engineering scores. The left score is the starting checkpoint for that path.
Compare Core with its active parent and protected Adapter 2. NA uses a separate
experimental checkpoint, with the original decision model as its reference.
NA scores in this panel are offline measurements. Approving a Core adapter
does not change the NA worker.

1. Keep synthetic lessons, calibration records, held-out problems, output
   logs and weights outside the checkout. Split before training and check
   that neither test questions nor the same problem inputs enter the lessons.
   Include units, assumptions, the method and worked examples. Reserve
   normalized numerical answers and quantity identification separately.
2. Cover petroleum volume and saturation, chemical material balances, DC
   circuits and software performance. Vary values and phrasing. Compare
   the same held-out problems across versions. Core computes numerical
   answers without choices. NA always receives choices. Compare within each
   path. These exercises measure a narrow set of classroom tasks. They
   cannot certify engineering designs or industrial operating decisions.
3. Run the original mixed checks and [software trials](#software-development-trials).
   Record Core scores in engineeringEvaluation using keys
   petroleum, chemical, electrical and software. For each, store integer
   counts for recovery, before, after and total. Check all counts against
   the raw evaluation. The approval gate rejects invalid counts or an
   aggregate decline against either reference. Inspect any weaker subject.
   Optional naEvaluation uses the same fields for display only. Keep the
   previous checkpoint and require explicit approval to change serving.

## Petroleum and adapter comparisons

Keep drilling, petroleum production and reservoir engineering as separate
subjects. Use synthetic instructional problems with explicit units and
assumptions. Reserve different problems and conceptual questions before
training. Do not train on exam prompts, answer keys, chat history or tool
outputs. Keep the private report and datasets outside this checkout.

1. Continue Core from the saved approved parent. Save a new directory and
   record the base, recovery and parent hashes, training mix and optimizer
   steps. For NA, initialize a separate Tier S checkpoint and evaluate the
   full option probabilities. Keep NA results offline until separately
   validated. Never transfer Gemma weights into Tier S.
2. Compare the same 12 held-out problems per discipline against both
   references. Record `petroleumEvaluation` with keys `drilling`,
   `production` and `reservoir`. Each has integer `recovery`, `before`,
   `after` and `total` counts. Use `naPetroleumEvaluation` for the separate
   decision comparison. The answer formats differ between paths.
3. Require complete Core software and engineering comparisons alongside
   petroleum results. A drop in the petroleum aggregate against either
   reference blocks promotion. All existing mixed, software and engineering
   checks still apply. Inspect losses in individual subjects even when
   totals improve. These small tests cannot validate field decisions.
4. To compare a proposed LoRA pair, use the exact ordered adapters and
   percentages with PEFT weighted concatenation on the unchanged base.
   Require all six mixed checks and at least the better parent's result in
   **each** suite of 42 software questions, 12 sandboxed programs, 42 traces,
   96 engineering questions and 36 petroleum questions. Repeat for every
   ratio. Keep weaker results visible in the
   [adapter guide](../agent/README.md#adapter-routing) without enabling them.

An operator can authorize a [specialist](../agent/README.md#specialist-routing)
for specific subjects without promoting it. This allows a subject that
passes its own comparisons to be used when an unrelated software score
declined. Promotion, training, teacher and hybrid checks remain unchanged.

## Screenshot trials

[Saved skills](../agent/README.md#saved-skills) affect prompts. Training a
visual adapter requires a separate set of approved image and answer pairs.
Keep chat history, OCR annotations and test images out of the training set.
For an offline experiment, render synthetic training interfaces with known
labels, control states and positions. Reserve other screenshots, labels and
questions for scoring. Include small text, dark and light layouts, numbers,
disabled or unchecked controls, and spatial relationships.

Continue from the approved Core parent and preserve the recovery adapter.
Run the [mixed checks](#dragonfly-unified-12b) and
[software, engineering and petroleum comparisons](#petroleum-and-adapter-comparisons).
Measure image-only answers on the same screenshots for both references and
the trial. Store `screenEvaluation` with `text` and `component` rows using
the same four counts as the petroleum evaluation. Neither row may fall
below either reference. Recheck the parent and trial with the same
[OCR and detail](../agent/README.md#screenshot-reading) settings. Store
the optional paired counts under `detailedScreenEvaluation`. Report them
separately to distinguish input processing from weight changes. Inspect
the actual errors and representative real images before approving a model.
Synthetic scores do not measure arbitrary object recognition.

## Dragonfly Unified 12B

**Unified Chat.** One local Gemma 4 12B model handles text, images, coding,
math and conversation in a single chat. A user can attach a screenshot of a
Python error, ask for a fix, then ask why the fix works. The same model should
use the screenshot and conversation history across turns without requiring
the user to select an adapter.

**Current state.** The standalone coding and vision trainers save separate
adapters. [Unified Chat](../agent/README.md#unified-chat) starts with coding
Adapter 2. Each later round copies the active approved adapter's LoRA weights,
starts a fresh optimizer and saves a separate candidate. Every round includes
24 synthetic examples alongside selected images and text corrections. Up to
16 prior examples are suggested for replay from the active branch using
fingerprints of the original records. Selection and consent are checked again
for each run. No background job trains on conversations.

The worker compares each saved candidate with both its parent and the
protected Adapter 2 recovery copy on six small checks.
Approval requires passing screenshot reading, a follow-up and a Docker-checked
repair while preserving every pass from either comparator. A tie on this suite is limited
evidence. Review representative tasks before switching. Approving or restoring a default
persists the choice and its weight hash only after the model loads. Invalid
active weights or a broken parent chain at startup trigger fallback to Adapter 2.
Review version statistics and held-out performance before approving an update.

### Training and evaluation checklist

1. Build a versioned mixture of approved text conversations, coding problems,
   math problems, labeled images and tasks that require both vision and code.
   Keep test images, related screenshots and held-out prompts out of training.
2. Train one new QLoRA adapter on the mixed dataset. Use the multimodal
   processor for image turns and compute loss only on assistant responses.
   Record the base revision, dataset composition and adapter hash.
3. Reload the saved candidate. Compare it with the original model and the
   relevant specialist adapters on identical held-out tasks. Report each
   capability separately so a gain in one area cannot hide a regression elsewhere.
4. Test the screenshot workflow end to end. Check that the assistant identifies
   the visible error, produces a fix that passes isolated Docker tests and
   answers a follow-up without asking for the screenshot again. Also check
   text-only chat, exact math answers and image interpretation.
5. Review regressions and GPU use before changing the default. Keep prior
   adapters and serving settings available for rollback.
