# Architecture and rollout

## Context

The edge sends /v1/* to model-service and /api/* to backend. Existing saved flows in backend/src/flows/flows.controller.ts describe decision questions and conditional edges. They grant no shell authority. Keep generative work off the synchronous Core path.

## Goals and boundaries

Start local, preserve Core latency and enable one component at a time. Exclude unattended deployment, automatic weight replacement, arbitrary host shell access and training a foundation model from scratch.

## Decisions

1. Use the existing backend for authentication and an optional agent worker for orchestration. Keep inference, retrieval and learning as modules until separate scaling is justified. A separate ASP.NET gateway would duplicate the existing control plane.
2. Use Core for intent, uncertainty and routing. Use a generative provider for patches. Enforce permissions in deterministic code before tool dispatch. Neither model may expand access.
3. Prefer a scoped local index and durable run metadata over a mandatory vector database. Use Redis for transient coordination, never as the sole record of approvals. Store large artifacts by digest outside the repository.
4. Target the reported RTX 3090 Ti with 24 GB VRAM and 64 GB RAM as a test profile. Benchmark first. Serialize GPU-heavy jobs, release idle models and defer training during interactive use. Gemma, Magnitude and DeepSeek are candidates pending measurement and rights checks.

## Proposed contract

- GET /api/agent/models?repo=ID returns available and unavailable local choices for the authenticated project owner. The default maps to the configured local provider. The project may add localModels keyed by alias. Keep endpoint configuration and keys private.
- An optional model alias on plan or repair selects the local provider for that run. Recheck eligibility at execution time, preserve Core intent checks and suppress teacher escalation for explicit selections. A repair inherits the previous alias when omitted. Keep automatic routing available for existing callers.

- POST /api/agent/runs accepts a registered repository ID, base revision, instruction, mode, memory preference and idempotency key. Resolve paths server-side. Return a run ID and state.
- GET /api/agent/runs/{id} returns owner-scoped status, selected provider, redacted evidence, diff digest and allowed actions. Enforce repository authorization on every operation.
- POST under the run ID for verify, cancel and approve. Approval includes the reviewed base and patch digest. Reject stale transitions with 409. Retried requests must not apply a patch twice.
- Move from queued to planning, proposed, verifying, awaiting approval and applied. Failed and cancelled are terminal. Clarification pauses planning. A repair creates a new proposal and clears prior evidence. Expired worker leases require reconciliation before retry.
- Track owner, repository, base, policy revision, model revision, timestamps and artifact hashes. Separate operational logs, memory consent and training consent. Default to no prompt retention beyond the run and no external transmission. Set explicit artifact expiry before enabling persistence.

## Risks and mitigations

Repository text and generated code can be hostile. Separate trusted runner policy from model output. Keep independent checks outside writable paths. Block unsafe hosts when isolation cannot be enforced. Keep local and external providers separately authorized. Protect evaluation data from retrieval and training leakage.

## Evaluation and rollout

Freeze a versioned task manifest before tuning. Include debugging, feature work, ambiguous instructions and refusal of unauthorized operations. Record base commits, independent checks, seeds, hardware and equal time and retry budgets. Report solved tasks over all tasks, failures, abstentions, p50/p95 latency and peak memory. Compare paired outcomes and report sample counts. Do not claim improvement on a smoke suite.

Require zero unauthorized writes or cross-project disclosures, all compatibility tests passing and no regression on designated critical tasks. Set latency and resource ceilings before each experiment. Promote a personalized model only with improved held-out task success within those ceilings and explicit review. Keep the prior alias available. Roll back in reverse dependency order and preserve audit history.

## Open decisions

Resolve the local model and endpoint in phase 1, repository registration and storage retention in phases 3–4, isolation runtime in phase 5 and exact checkpoint rights and device budgets in phases 6–7. If a teacher is unavailable, defer distillation and continue client work against the verified local path.
