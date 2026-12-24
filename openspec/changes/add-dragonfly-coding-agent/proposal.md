# Dragonfly coding agent

## Why

Dragonfly can classify requests and route structured decisions. A developer also needs a way to turn an informal request into a reviewable code change, test it and reuse approved corrections. The first useful milestone is a local patch preview with no write access to the developer's checkout.

## What Changes

- Add an optional coding agent alongside Core, starting with LM Studio and policy-constrained routing.
- Add project memory, disposable test workers, explicit patch approval and versioned offline learning.
- Evaluate optional teacher inference before distillation. Deliver CLI and IDE clients against one API.
- Follow the [nine phase plans](tasks.md) in order. Each phase starts with a planning review and ends with evidence and a rollback check.

## Impact

New agent endpoints, optional workers, model artifacts and scoped storage. Changes may touch backend, SDK, UI, Compose and documentation. Existing decision endpoints, saved flows and default deployments remain compatible. No model download, training, production rollout or application code is part of this proposal.

## Success

A developer can request a fix, inspect the route and diff, verify it independently, approve exactly that change and decline any data reuse. Measure improvement on unseen tasks against the original local model. No performance parity claim is assumed.
