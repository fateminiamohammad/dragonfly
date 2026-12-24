# Working on Dragonfly

## Keep this guide current

Before finishing each task, check whether the work changed the project layout,
development commands, testing workflow, or architectural constraints below.
Update AGENTS.md in the same change whenever that happens. Verify commands
against package scripts or CI workflows. Remove stale guidance and keep
temporary task notes and benchmark results out of this file.

For every feature, fix or workflow change, review and update the affected
existing docs in the same change. Start with README.md and the relevant
guides under docs/ and agent/README.md. Correct older instructions, examples
and links wherever they appear. Keep one detailed procedure and link to it
from overview pages. Record user-visible changes under Unreleased in
CHANGELOG.md. When a planned feature ships, update its status here and
in the guides. From ui/, run `npm test` to check bundled documentation
links and verify links to files outside docs/ separately.

## Project map

Dragonfly answers typed questions about a document through POST /v1/systemone.
Preserve its probability outputs and non-autoregressive inference path.

- api/ serves the optional [ASP.NET Core 10 MVC API](api/README.md).
  Use `dotnet build api -c Release` and `python api/check.py <unified-dir>`
  against that service. Add `--live` with the three NA checkpoints, an
  idle GPU and the reader installed. Keep the five names and compatibility
  aliases in api/Models/ModelCatalog.cs aligned with the dashboard guide.
  Atlas follows chat Auto. Forge forces steps. Swift, Prism and Circuit
  use the default, candidate and software CPU checkpoints respectively.
  [SoftControl](api/README.md#softcontrol) is a separate desktop client.
  Keep Atlas direct image turns and the Core/NA discovery distinction
  compatible. Screen actions and approvals belong to the client.
  Preserve every NA probability, including for Chat Completions.
  Keep inputs inline. Use agent/service_inputs.py for reader integration
  and validate file types and limits before extraction. Avoid any URL fetch.
  Keep api.key and core-service.key separate and outside the repository.
  The private bridge in agent/core_service.py shares the serialized Core
  worker. Drain disconnected streams. Never persist client history or
  expose dashboard controls, local paths, tools or training through this API.
- backend/ handles API requests. model-service/ runs decision models.
- perception-service/ processes images and audio. ui/ contains the React app.
- agent/ contains the optional local coding worker, CLI, editor extension and
  offline learning utilities. See agent/README.md for setup. Keep generation
  and Docker verification outside the NA Dragonfly decision path. Use the authenticated
  backend controller and operator-registered projects for repository access.
- Check proto/, plugins/, and sdk/ for affected consumers when changing interfaces.
- See docs/ARCHITECTURE.md for service boundaries, docs/LOCAL_DEVELOPMENT.md
  for local setup, and docs/TRAINING.md for training workflows.

## Develop both inference paths

Maintain both tracks as first-class features. Keep the per-tab manual
selector in Unified Chat. Dragonfly Core (Gemma) remains the initial chat and agent
path. NA Dragonfly runs non-autoregressive typed decisions independently,
including while Gemma is busy. Never silently fall back between them.
Keep agent/decision_path.py and agent/core_worker.py compatible with the
model-service decision schema and preserve every option probability.
The isolated CPU worker uses the installed model-service environment and
a trained Tier S checkpoint selected by the operator via DF_CORE_CHECKPOINT.
Use DF_NA_CANDIDATE for the general trial and DF_NA_SOFTWARE for a
separate experimental coding checkpoint in the NA decision form. Keep
the current model selected initially. Allow only the default, candidate
and software aliases, never a client path. Keep checkpoint comparisons
separate from teacher generation, tool recommendations and production routing.

For [software development trials](docs/TRAINING.md#software-development-trials)
maintain separate web, Three.js, x86-64, C++, C#, Java and engineering
evaluations. Test proposed programs in disposable offline containers.
Keep the development questions and executable checks out of training.
For a Core candidate with softwareEvaluation metadata, block promotion if
any aggregate falls below its parent. Report individual regressions too.
For [engineering trials](docs/TRAINING.md#engineering-trials), preserve
all four subject counts. Check the Core aggregate against both its approved
parent and recovery. NA comparison scores never activate checkpoints.

When a newer approved Gemma adapter performs better on relevant held-out
decisions, use it as a teacher for the NA Dragonfly track. Record its identity and
hash, require reviewed labels and keep unified/core-reviewed.jsonl private.
Never copy adapter weights into the encoder. Evaluate a separate NA Dragonfly
candidate before changing checkpoints. See [the two paths](agent/README.md#manual-inference-paths)
and [teacher workflow](docs/TRAINING.md#gemma-as-a-teacher-for-na-dragonfly).
Run `python -m unittest discover -s agent -p test_decision_path.py` and the
chat tests. Smoke-test all three decision types and switch back to chat.

## Dragonfly Unified 12B

Design the optional assistant around one local Gemma 4 12B model and one
chat for images, coding, math and conversation. Users should be able to
attach a screenshot, ask for a code fix and follow up in the same thread
without switching models or adapters. Keep NA Dragonfly's decision path separate.

Keep [saved skills](agent/README.md#saved-skills) as opt-in local
instructions in agent/chat_skills.py. The import example lives in
agent/examples/screenshot-review/SKILL.md. Resolve IDs and revisions for each
request. Never run imported scripts, grant tool permissions or train on the
instructions automatically. Keep [screenshot reading](agent/README.md#screenshot-reading)
in agent/file_reader.py and agent/screen_context.py. Isolate CPU OCR, treat
extracted text as untrusted, preserve direct vision and keep skills and OCR
out of teacher labels and NA routing. Use separate held-out text and control
checks for screenEvaluation alongside the existing regression checks.
Run `python -m unittest discover -s agent -p test_chat_guidance.py` and
exercise a real image with and without detailed reading.

Maintain [local attachments](agent/README.md#local-attachments) on both paths.
Test multi-select, drop, clipboard paste, preview cancellation and individual
removal. Limit a batch to six files. Keep Core's two-image budget across
turns and preserve old single-image histories. Keep agent jobs text-only.
Verify dashboard links in both directions including #chat, #na and #models
on the chat server. Rebuild the demo after changing the navigation.
Use agent/file_reader.py with the perception-service environment and
agent/requirements-documents.txt. Keep PDF and Office parsing outside
the chat server process, preview extracted text and preserve direct image
chat. NA images use local PP-OCR and SigLIP 2. Never run embedded macros.
Set DF_READER_PYTHON to that environment's Python for live file tests with
`python -m unittest discover -s agent -p test_file_reader.py`.

Use coding Adapter 2 (gemma-round2/adapter) as the preferred initial model
and permanent recovery baseline. Preserve the verified copy in
unified/recovery/adapter-2 outside the checkout. Never overwrite either.
Continue joint training from the active approved adapter. Save a new version
each time, track its parent and compare it against both that parent and
Adapter 2. Block regressions, retain the last working model on load failure
and require explicit approval before switching. Check lineage, checksums
and consent for replay using agent/incremental.py. Keep vision runs separate.
Never train on history automatically. Joint training accepts selected
corrections and approved training images only. Keep test images out of
retrieval and training. See [training](docs/TRAINING.md#dragonfly-unified-12b)
and [setup](agent/README.md#unified-chat). Test mixed image and code requests,
follow-ups, math, conversation and rollback. Run node --check agent/unified_ui/app.js
and the agent tests when changing the chat.

Maintain [adapter routing](agent/README.md#adapter-routing) in
agent/adapter_routes.py and agent/resident_adapters.py. Auto is per tab.
Keep classification limited to subject labels. Auto needs a measured lead.
[Specialist grants](agent/README.md#specialist-routing) require operator
approval pinned to both hashes and the permitted subject. A specialist
may serve a matching step despite unrelated software regressions. Never
treat the grant as approval for unrestricted Force, default activation,
training, teacher use or blends. Validate both hashes and all blend suites.
Keep adapter-profiles.json private. Restore the saved adapter after each
request on the single serialized worker. Chat and local agent routing must
never change the training parent, teacher or NA path. Keep
[petroleum comparisons](docs/TRAINING.md#petroleum-and-adapter-comparisons)
separate by specialty and require all software and engineering gates for promotion.
Run `python -m unittest discover -s agent -p test_adapter_routes.py` and
verify Auto, Force, failed switches and worker reuse.

Maintain [dependent workflows](agent/README.md#step-by-step-workflows)
in agent/step_workflow.py and agent/unified_ui/steps.js. Keep them separate
from parallel batches. Validate planned versions again at generation time.
Pass bounded work products between steps. Keep tool permissions, credentials
and generated text separate. Only an explicit user search can use ToolBox.
Retry empty or copied reviews once and flag inconclusive results.
Preserve cancellation, trace history and direct API compatibility. Run
`python -m unittest discover -s agent -p test_step_workflow.py` and
`node --check agent/unified_ui/steps.js`. Verify timeline expansion, queued
changes, tool approvals and Stop on desktop and mobile.

Keep [Agent mode](agent/README.md#agent-mode) in agent/agent_mode.py.
Serialize resident inference and exclude training while a batch runs.
Use runtime.sandbox for explicit Python checks and the authenticated
controller for the operator-selected DF_AGENT_REPO. Never execute generated
commands or apply diffs from chat. Test cancellation and tool overlap with
`python -m unittest discover -s agent -p test_agent_mode.py`.

## Chat tools

Keep [tool permissions](agent/README.md#chat-tools) off initially. Support
Manual and Auto per tool, with review for NA Dragonfly recommendations.
Never turn model output into executable commands. Preserve the distinct
repository approval step. Use agent/chat_tools.py for session checks and
isolated execution, agent/tool_web.py for pinned public HTTPS destinations
and agent/local_mcp.py for the bundled stdio clock. Keep mcp.json, board
handoffs and tool credentials outside the checkout. Files and Git use the
authenticated inspect action on enabled operator-registered projects.
Run `python -m unittest discover -s agent -p test_chat_tools.py`, the
full agent suite and `npm --prefix backend test -- --runInBand` with the
model-service Python on PATH. Check both approval modes in Unified Chat.

## Making changes

- Check `git status --short` first and preserve unrelated edits.
- Follow CONTRIBUTING.md and the conventions of the affected service.
- Add or update tests for changed behavior. Run relevant checks from
  .github/workflows/ and report any checks you could not run.
- From ui/, run `npm test` and `npm run typecheck`. Use `npm run build`
  to verify production builds.
- From the root, run `python -m unittest discover -s agent` and `ruff check agent`.
  Use disposable repositories for live agent tests. Never check in private
  agent configuration, SQLite databases, exports or model artifacts.
  DF_IMAGE enables live isolation tests. DF_MODEL is only for the focused
  live flow and modules tests described in agent/README.md. Keep downloads
  outside the checkout. From sdk/typescript run npm run typecheck, npm test
  and npm run build after changing client contracts. Regenerate agent API
  types with `python agent/contract.py` and check them with `python agent/contract.py --check`.
  Keep heldout.json cases independent of training and retrieval.
  For offline Gemma 12B experiments see agent/README.md. Use
  agent/fetch_gemma.py for the pinned training checkpoint and
  agent/gemma_trial.py for synthetic QLoRA training and comparison.
  Keep adapter outputs outside the checkout and the LM Studio library.
  Never include evaluation prompts in training or change serving aliases
  during a trial. Use the shared training lock for GPU experiments.
  Use agent/gemma_round.py with --publish to compare the frozen base
  and two adapters on the synthetic question suite. Only the validated
  snapshot from agent/publish_benchmark.py belongs in ui/benchmark-public/.
  Run npm run build:demo in ui/ after changing the benchmark view.
  The separate Vision Training Dashboard uses agent/vision_dashboard.py
  and static assets in agent/vision_ui/. Run node --check agent/vision_ui/app.js
  and the agent tests. Keep the vision queue local until each image and label
  are explicitly saved. Keep images, examples.db, worker logs and adapters
  outside the checkout. Use agent/vision_train.py only via the local
  controller, with the shared training lock and separate test images.
  For hardware comparisons use agent/inference_profile.py with the model-service
  environment and psutil. See agent/README.md for cold and warm prerequisites.
  Run agent/download_teacher.py with --preflight before a new transfer.
  Use agent/install_teacher.py to move the verified set into an LM Studio
  library on the same volume. Keep partial downloads outside model libraries.
  Keep Dragonfly transfer metadata in dragonfly-transfer.json. LM Studio
  interprets manifest.json in a model folder as its own configuration.
  Use `python agent/local_check.py --pick` for a synthetic LM Studio and
  Docker test without a registered checkout. Model aliases come from the
  server configuration. Keep per-run choices scoped to the authorized
  project and recheck resource limits before inference. DF_SMALL_MODEL
  enables a separate model for the live backend selector test.
  Use `npm --prefix backend run agent:demo` for the loopback web demo.
  It builds the standalone UI via `npm run build:demo` in ui/ and uses
  the existing model-service virtual environment when available. Keep
  its temporary project, JWT and demo module isolated from the main app.
  Model loading requires project allowModelLoad and a configured LM Studio
  load budget. Check the exact instance in the live inventory before
  reporting a model as loaded. Never accept model paths from clients.
- Update affected documentation and examples when changing public behavior.
