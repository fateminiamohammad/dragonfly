## Why

Choosing a specialist for one question should preserve the saved training parent, chat history and the resident Gemma base. The results page should tell users what a version did well and what regressed.

## What Changes

Add a per-tab Core selector, a bounded resident LoRA cache, topic classification, exact version selection and a measured two-adapter Hybrid mode. Record the actual choice on every message. Add a separate petroleum trial and evaluate drilling, production and reservoir tasks without training on the tests.

## Impact

The loopback UI, worker protocol and local experiment metadata change. NA remains a separate explicit inference path. There are no changes to public service contracts or automatic promotions.
