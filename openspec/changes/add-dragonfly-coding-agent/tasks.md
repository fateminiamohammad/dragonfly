# Implementation plan

See [implementation evidence](evidence.md) for pilot scope and remaining gates. Partially implemented tasks stay open.

## Local model selection follow-up

- [x] Inventory available models, estimate memory at an 8,192-token context and test the smaller default locally.
- [x] Resolve approved model aliases per project. Reject unknown, disabled or over-budget choices before sending code. Preserve existing routing when the choice is omitted.
- [x] Connect the selector to the authenticated API, CLI, web client, VS Code and TypeScript SDK. Retain the chosen model on repair unless explicitly changed.
- [x] Verify the two-model switch on disposable data and test policy, isolation and fallback behavior. Document the local setup and rollback.

- [x] Offer a loopback demo using the authenticated agent, a temporary repository and the model selector. Exercise both choices through the live API and verify the demo blocks application and export.

## 1. Connect LM Studio

[Capability and acceptance scenarios](specs/agent-local-inference/spec.md)

- [x] 1.1 Plan phase 1. Confirm prerequisites, affected files, test fixtures and pass criteria for local-inference.
- [x] 1.2 Inventory the configured LM Studio endpoint, model IDs and context limits. Record the current local model as the baseline without downloading weights.
- [x] 1.3 Define a provider interface for health, capabilities, completion, cancellation and usage. Keep credentials in server configuration.
- [x] 1.4 Build a deterministic fake provider first. Cover malformed data, oversized replies, streaming interruption and timeout.
- [x] 1.5 Implement an allowlisted LM Studio adapter. Add a disabled-by-default agent configuration and a read-only CLI smoke command.
- [x] 1.6 Measure cold and warm latency and peak VRAM with Core loaded. Save model revision, settings and redacted results.
- [x] 1.7 Run both linked scenarios and Core compatibility checks. Attach results and rehearse rollback. Disable the adapter and use fixtures.

## 2. Route tasks with Dragonfly Core

[Capability and acceptance scenarios](specs/agent-decision-routing/spec.md)

- [x] 2.1 Plan phase 2. Confirm prerequisites, affected files, test fixtures and pass criteria for decision-routing.
- [x] 2.2 Label a fixture set of explanations, edits, debugging and ambiguous requests in the user's usual phrasing. Reserve unseen cases.
- [x] 2.3 Map intent and task difficulty to typed questions on /v1/systemone. Capture confidence and selected model revision.
- [x] 2.4 Filter candidates by data policy, capabilities, health and resource budget before ranking. Treat model output as advice only.
- [x] 2.5 Tune abstention on development examples. Return a clarification request for uncertain intent and a reason when no provider qualifies.
- [x] 2.6 Compare route accuracy, abstentions and latency against fixed local routing on the reserved set. Record misroutes for review.
- [x] 2.7 Run both linked scenarios and Core compatibility checks. Attach results and rehearse rollback. Pin an eligible local provider and retain policy checks.

## 3. Plan and propose repository edits

[Capability and acceptance scenarios](specs/agent-coding-runs/spec.md)

- [x] 3.1 Plan phase 3. Confirm prerequisites, affected files, test fixtures and pass criteria for coding-runs.
- [x] 3.2 Add authenticated create, inspect and cancel operations with ownership checks, idempotency keys and bounded retries.
- [x] 3.3 Snapshot tracked files at a chosen commit. Exclude secrets and binaries, reject path escapes and symlinks, and report omitted working-tree changes.
- [x] 3.4 Build read, search and patch proposal tools over the snapshot. Treat repository instructions as untrusted input to the permission layer.
- [x] 3.5 Implement a bounded plan, retrieve, generate and diff loop. Validate patch paths and applicability in scratch storage. Stub test execution until phase 5.
- [x] 3.6 Show a CLI diff and a proposed test command. Exercise cancellation, stale bases, malicious paths and interrupted runs against a fixture repository.
- [x] 3.7 Run both linked scenarios and Core compatibility checks. Attach results and rehearse rollback. Disable run creation and retain existing diffs for review.

## 4. Personalize context

[Capability and acceptance scenarios](specs/agent-project-memory/spec.md)

- [x] 4.1 Plan phase 4. Confirm prerequisites, affected files, test fixtures and pass criteria for project-memory.
- [x] 4.2 Define preference, correction and project-fact records with source, scope, expiry and approval state. Keep training consent separate.
- [x] 4.3 Add preview, approve, list and delete operations. Reject secrets before persistence and keep raw transcripts out of logs.
- [x] 4.4 Start with scoped lexical retrieval. Rank approved matches by relevance and freshness within a token budget.
- [x] 4.5 Expose retrieved sources and allow a memory-free run. Ensure current instructions take precedence over recalled preferences.
- [x] 4.6 Test two owners and two repositories with conflicting conventions. Confirm deletion clears cached retrieval and compare output with memory disabled.
- [x] 4.7 Run both linked scenarios and Core compatibility checks. Attach results and rehearse rollback. Disable retrieval and invalidate caches.

## 5. Run tests and review changes

[Capability and acceptance scenarios](specs/agent-sandbox-verification/spec.md)

- [x] 5.1 Plan phase 5. Confirm prerequisites, affected files, test fixtures and pass criteria for sandbox-verification.
- [x] 5.2 Define trusted test profiles per language with pinned images, allowed arguments and immutable independent tests. Keep dependency preparation separate.
- [x] 5.3 Create disposable workspaces with no host checkout mount, credentials, Docker socket or default network. Enforce non-root execution, CPU, memory, process, output and time caps.
- [x] 5.4 Run the same suite on base and patched snapshots. Record failures separately, including missing prerequisites and baseline failures.
- [x] 5.5 Allow bounded repairs using redacted diagnostics. Invalidate previous results after any diff change and destroy workers on cancellation or timeout.
- [x] 5.6 Show verification evidence. Bind approval to owner, base and patch digest. Recheck affected files, reject conflicts and provide an inverse patch.
- [x] 5.7 Exercise timeout, denied network, stale approval, test tampering and cleanup. Compare checkout hashes before approval.
- [x] 5.8 Run both linked scenarios and Core compatibility checks. Attach results and rehearse rollback. Stop workers, disable apply and offer reviewed inverse patches.

## 6. Train a personalized coding adapter

[Capability and acceptance scenarios](specs/agent-adapter-training/spec.md)

- [x] 6.1 Plan phase 6. Confirm prerequisites, affected files, test fixtures and pass criteria for adapter-training.
- [x] 6.2 Confirm trainable checkpoint, tokenizer, license and tooling compatibility. Evaluate Gemma 4 12B as a candidate independently of the LM Studio serving artifact.
- [x] 6.3 Export consented, verified examples with provenance and redaction. Deduplicate and split by task family and repository before training.
- [x] 6.4 Capture base performance on locked evaluation tasks. Exclude held-out prompts and solutions from training and retrieval.
- [x] 6.5 Run a small QLoRA smoke job with a single GPU lease. Start at rank 16 and short sequences, measure memory, then tune batch size and accumulation.
- [x] 6.6 Register adapter hash, parent revision, dataset manifest, seed, configuration and metrics. Test interrupted jobs and incompatible base rejection.
- [x] 6.7 Compare against the base using identical sandbox tasks. Rehearse explicit promotion and rollback before enabling the adapter.
- [x] 6.8 Run both linked scenarios and Core compatibility checks. Attach results and rehearse rollback. Restore the previous alias and release training resources.

## 7. Evaluate Magnitude and DeepSeek

[Capability and acceptance scenarios](specs/agent-teacher-inference/spec.md)

- [x] 7.1 Plan phase 7. Confirm prerequisites, affected files, test fixtures and pass criteria for teacher-inference.
- [x] 7.2 Verify exact engine and model identifiers, trusted distribution, licensing, allowed training use and supported Windows or Linux runtime. Document unsupported combinations.
- [ ] 7.3 Inventory free NVMe, RAM, GPU memory and available device sharing. Set disk, startup and latency budgets before downloading any model.
- [ ] 7.4 Implement the provider contract against fixtures. Probe real context limits, cancellation, structured output and tool support only after preflight passes.
- [ ] 7.5 Benchmark one model at a time on the target machine. Compare cold load, sustained throughput, memory, disk traffic and task success with phase 1.
- [x] 7.6 Add a policy-controlled escalation route for difficult tasks. Keep local-only mode and test teacher loss mid-request.
- [ ] 7.7 Run both linked scenarios and Core compatibility checks. Attach results and rehearse rollback. Remove the teacher from eligible routes.

## 8. Learn from verified solutions

[Capability and acceptance scenarios](specs/agent-verified-distillation/spec.md)

- [x] 8.1 Plan phase 8. Confirm prerequisites, affected files, test fixtures and pass criteria for verified-distillation.
- [x] 8.2 Select failed or corrected training tasks with explicit reuse rights. Exclude evaluation tasks, private credentials and restricted repositories.
- [x] 8.3 Generate bounded candidate patches from an eligible teacher. Record input provenance, tool actions, outputs and model versions without private reasoning traces.
- [x] 8.4 Replay candidates against independent tests in fresh workers. Reject flaky results, test weakening and duplicates. Queue survivors for human review.
- [x] 8.5 Export approved patches for the coding adapter and separately reviewed intent labels for Core specialists. Version both datasets independently.
- [x] 8.6 Trigger offline candidate jobs only when configured sample and resource thresholds are met. Evaluate routing and coding separately against frozen baselines.
- [x] 8.7 Audit a removed example through dataset lineage, block future reuse and identify affected adapters for retraining or withdrawal.
- [x] 8.8 Run both linked scenarios and Core compatibility checks. Attach results and rehearse rollback. Pause exports and restore previous model aliases.
- [x] 8.9 Run an offline 12B coding and math trial on synthetic examples. Verify adapter updates, reload the saved artifact and compare against the frozen base without changing serving aliases.

## 9. Deliver IDE integration and benchmarks

[Capability and acceptance scenarios](specs/agent-developer-clients/spec.md)

- [x] 9.1 Plan phase 9. Confirm prerequisites, affected files, test fixtures and pass criteria for developer-clients.
- [x] 9.2 Stabilize the API contract and generate typed client bindings. Test authentication, owner isolation, reconnect and cancellation.
- [x] 9.3 Complete CLI commands for plan, diff, verify, approve and cancel with machine-readable output and documented exit codes.
- [x] 9.4 Build a VS Code extension with workspace trust checks, secure credential storage, inline diff review and explicit apply controls.
- [x] 9.5 Add a dashboard view of model routes, test results, memory sources and version history. Hide sensitive prompts by default.
- [x] 9.6 Run the same held-out tasks with fixed local, routed and personalized configurations. Publish reproducible results, limitations and resource use.
- [x] 9.7 Document setup, failure recovery, opt-out and rollback. Pilot in one repository before wider enablement.
- [x] 9.8 Run both linked scenarios and Core compatibility checks. Attach results and rehearse rollback. Disable the extension and agent routes while leaving Core available.
- [x] 9.9 Compare two adapters with their frozen base on 500 synthetic questions. Publish timings, accuracy and per-question changes in the local demo.
