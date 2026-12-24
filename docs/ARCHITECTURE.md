# Architecture

For a visual, step-by-step explanation of the algorithm, see [ALGORITHM.md](ALGORITHM.md). For diagrams of the
services, shared state and delivery, see [OVERVIEW.md](OVERVIEW.md).

```
                    ┌──────────── nginx (edge, TLS) ─────────────┐
 clients / SDKs ──► │ /v1/*  → model-service   (hot path, direct)│
                    │ /api/* → backend                           │
                    │ /      → ui                                │
                    └────────────────────────────────────────────┘
 model-service (Python, GPU)
   ├─ API (FastAPI): /v1/systemone, /v1/decide, /v1/models, /health, /metrics
   ├─ auth: static keys + backend-issued keys from Redis (cached in-process); usage counters to Redis
   ├─ plugin host: in-process plugins (entry points) and gRPC sidecars
   ├─ answer cache: repeated requests skip the GPU
   ├─ worker thread: dynamic batching, one forward pass per batch
   └─ engine: Dragonfly-S (encoder), Dragonfly-M (decoder + LoRA), or the S -> M cascade
   └─ media: images/audio in the state -> perception-service (one batched call) -> text, before plugins
 perception-service (Python, GPU, internal): CTC speech->text, PP-OCR, SigLIP-2 tags; all one forward pass
 backend (NestJS, Postgres): accounts, API keys (-> Redis), usage (<- Redis), model info, playground, media proxy
 ui (React): playground, keys, usage, model & plugins
 trainer (same image, profile: train) → checkpoints in ./runs
```

**The hot path is only nginx → model-service.** The backend manages API keys and reads usage. The two share
state only through Redis, and a key check costs no network round trip after the first request. The backend is never
in the request path, so it adds no latency.

## Optional local assistant

The [local dashboards](LOCAL_DEVELOPMENT.md#local-coding-model-demo) run outside
the NA Dragonfly decision path. The coding demo uses a temporary project, LM Studio
and isolated Docker tests. Its benchmark view reads a published snapshot.
The vision dashboard runs a separate loopback server that stores labeled
images in SQLite and starts a local GPU worker on request.

Both training workflows use the shared GPU lock and save independent adapters
against the frozen Gemma checkpoint. Neither changes the default serving model.
The [unified assistant](TRAINING.md#dragonfly-unified-12b) runs on a separate
loopback server. One serialized subprocess keeps Gemma resident and
[switches approved LoRAs](../agent/README.md#adapter-routing) per turn.
The subject classifier can return a letter. Only the controller resolves
approved IDs and scores. The worker checks adapter hashes, applies the
chosen weights and restores the saved version after generation. Its private chat database is separate from
vision labels. The assistant reads selected training images and corrections
for incremental training. Each candidate records its approved parent and
example fingerprints. Promotion checks both parent and recovery performance.
The active pointer changes only after a successful load.

The [MVC API](../api/README.md) on loopback port 3214 serves Core chat,
typed NA decisions and stateless file preview. Its controller validates
inline inputs and maps worker events to JSON or server-sent events.
A separate service key connects to agent/core_service.py on port 3213.
The bridge passes attachments through agent/service_inputs.py and the
existing local reader. Only normalized pixels and bounded extracted
text reach Core. Atlas uses the chat planner in Auto and Forge always
runs steps. The same worker and adapter cache serve both, with a shared
busy flag and GPU lock. Only final generation is streamed to clients.

Swift, Prism and Circuit use the three existing CPU checkpoint aliases.
These requests bypass the Core busy flag. NA file inputs use extracted
text and image labels. The native endpoint and Chat Completions preserve
option order and full probabilities. Streaming NA sends the decision as
one content event. API calls never save conversations or invoke tools.

[Scoped specialists](../agent/README.md#specialist-routing) are available
to Auto and matching per-step overrides. A subject grant binds weights,
configuration and allowed topics. The controller verifies the grant at
generation. Global activation and teacher selection retain the original
approval policy.

The Core controller resolves a [saved skill](../agent/README.md#saved-skills)
by local ID and revision. Only the latest generation prompt receives its
instructions. Stored turns record the name. Tool and teacher calls do not
interpret skill files. [Detailed reading](../agent/README.md#screenshot-reading)
adds positional OCR as untrusted evidence alongside image pixels. A CPU
subprocess extracts text regions and possible control outlines. The latter
are shown for inspection. These annotations stay in the chat database.

The [manual selector](../agent/README.md#manual-inference-paths) also exposes
an independent CPU path. The local controller sends typed text to a separate
Tier S worker using the model-service Engine and schema. This worker keeps
its own checkpoint and never calls a generator. The optional teacher action
uses the approved Gemma adapter separately. Reviewed labels cross the
boundary through a private offline training file. Serving APIs are unchanged.

The [attachment reader](../agent/README.md#local-attachments) processes one
upload at a time in a separate local CPU process with a timeout. A user
reviews extracted page or sheet text before it enters either model.
A batch queues these previews in the browser. Core stores approved excerpts
and up to two normalized images per turn. Its worker keeps the two-image
budget across recent turns. NA image uploads use PP-OCR and SigLIP 2.
The browser joins the reviewed excerpts and optional notes into a single
document for the existing decision schema. Vision training queues files
separately and only saves individually labeled examples.

[Step-by-step workflows](../agent/README.md#step-by-step-workflows)
use a bounded task plan in agent/step_workflow.py. The Core controller
executes one step at a time and passes selected artifacts to dependent
steps. Reviews record whether a different approved adapter was used.
A missing or repeated assessment gets one retry. An inconclusive review
is marked for manual follow-up and passed to the final step as a warning.
Only the final reply joins follow-up context. SQLite stores step outcomes
with the original turn. The optional user-entered search passes through
the existing ToolBox permission check. Session tokens stay in memory.

[Agent mode](../agent/README.md#agent-mode) shares that resident model.
One in-memory batch can overlap isolated Python checks with serialized
generation. Explicit project jobs use the operator's registered project
and authenticated backend. Chat has no patch approval action. Local job
results are excluded from chat history and training.

[Chat tools](../agent/README.md#chat-tools) run under separate session
permissions. NA Dragonfly can score tool choices. Only an explicit request
can start a tool. The local controller checks manual tickets or Auto settings
before dispatch. Search and page reads use public HTTPS. Python and shell
run in offline Docker containers. Trusted MCP servers run as local processes.
Project inspection goes through the authenticated agent controller. Results
enter Gemma context only when the user attaches them or asks for an answer.

## Model

Every question type reduces to **one primitive: a pointer over options**.
- `noul` is a choice between "no" and "yes".
- `score` is a choice over ordered levels; the answer is the expected level.

### Dragonfly-S (`model-service/src/dragonfly/models/encoder.py`)

Each question is one row:

```
[CLS] instructions  - option 1  - option 2 ...  [SEP] state [SEP]
```

- A bidirectional encoder (ModernBERT-base by default) reads the row.
- The pointer head compares the `[CLS]` query with each option's mean-pooled tokens, using a scaled dot product, then
  a softmax over the options.
- Options come before the state, so truncation only ever cuts the state.
- The questions in a request, and the requests in a batch, run as rows of one forward pass.

### Dragonfly-M (`model-service/src/dragonfly/models/decoder.py`)

- Qwen3 (4B served; 1.7B also supported), frozen, plus LoRA adapters (r=16) and the same pointer head.
- A whole request is **one packed sequence**: `[state][question 1][options 1...][question 2][options 2...]`.
- A custom attention mask means:
  - the state is read once and shared by every question;
  - questions never see each other;
  - options never see each other.
- Every option of a question starts at the **same position ID**. Reordering options therefore cannot change their
  scores. This is order invariance by construction, verified in `tests/test_decoder.py` to within 1e-5.
- A checkpoint stores only the LoRA adapters and the head. The base model comes from the Hub.

Train it with `dragonfly-train --tier M` or the `trainer-m` compose profile.

### Cascade (`engine.Cascade`)

S answers first. Questions whose calibrated confidence is below `DRAGONFLY_CASCADE_THRESHOLD` go to M, packed per
request so M reads each state once. Each answer reports the `tier` that produced it. Questions M is still unsure about
can go to `on_low_confidence` plugins.

### Images and audio

Dragonfly decides on text, so media is converted first by the **perception-service**. It uses only
non-autoregressive models: CTC speech recognition, PP-OCR (detection + CTC recognition) and SigLIP-2 tags. Media
objects in the `state` are replaced by their text before plugins and the model run. See [PERCEPTION.md](PERCEPTION.md).

## Calibration

1. Train with cross-entropy (a proper scoring rule), against soft targets when available.
2. Fit a temperature on a held-out calibration split.

`dragonfly-eval` reports:
- accuracy, ECE, Brier and NLL;
- the share of decisions automatable at a 5% error budget;
- the option-order flip rate.

## Why not C++, Fortran or assembly?

The heavy math already runs in NVIDIA's tuned C++/CUDA kernels. Python only orchestrates it. Speed comes from:
- the design: one pass, no generation, batching, caching;
- the model size;
- the inference runtime: `torch.compile` today; TensorRT/ONNX export is on the roadmap.

A native rewrite pays off only for the last few hundred microseconds of HTTP overhead, if profiling ever shows that
matters.
