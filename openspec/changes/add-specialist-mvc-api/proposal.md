## Why

Local applications need a stable API for Dragonfly Core. Some adapters improve narrow tasks but regress on unrelated work, which has kept them out of automatic routing.

## What Changes

Allow operator-approved, identity-bound specialist routing independently of default promotion. Add a loopback MVC API for model discovery and OpenAI-compatible Chat Completions with real incremental streaming. Keep one serialized worker and show the actual adapter used.

## Impact

The local client can use Core without writing dashboard history or receiving permissions for tools, files or model changes. No change to NA inference, training or default promotion.
