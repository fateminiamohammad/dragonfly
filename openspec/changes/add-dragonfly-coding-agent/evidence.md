# Local pilot evidence

The change remains open. The [setup and operations guide](../../../agent/README.md) covers the host backend, clients, opt-in flags and recovery. Unchecked tasks include partial implementations. This is a bounded multi-file Python pilot, with no deployment or account changes.

| Phase | Implementation and checks | Remaining gate |
| --- | --- | --- |
| 1 | agent/runtime.py and probe.py use loopback structured completions. LM Studio listed seven entries. Its loaded Gemma 4 26B A4B variant reported context 99,328. Tested without unloading it. Provider fixtures check timeouts, incomplete responses and oversized data. | The current 12B baseline has cold and warm measurements below. Server-side compute release after cancellation is unconfirmed. |
| 2 | CPU benchmark on dragonfly-s2 evaluated five thresholds. Development accuracy at 0.65 was 5/8. On eight reserved cases, 4/8 matched versus 2/8 for fixed edit. There were six abstentions, including both explanations and both edits. Median Core call took 112.845 ms. | Larger independent evaluation before changing the fixed local default |
| 3 | Live LM Studio generated coordinated edits to solution.py and helper.py. Scratch Git application, Docker checks, a dirty helper rejection and both approved file changes passed. Only registered modules are read. | General repository indexing, durable recovery after a crash |
| 4 | Preview and consent, provenance, owner and project isolation, deletion, memory-free runs and lexical retrieval. Memory context is capped at three entries and 512 serialized bytes. | User-facing memory editor and broader retrieval evaluation |
| 5 | Docker profiles tested baseline and two candidate runs with expected values outside containers. Tests cover stale approvals, non-root, no network, read-only root, no socket, false success, timeout, worker failure and cleanup. | Non-Python profiles and longer-running workloads |
| 6 | A GPU NF4 trial with a synthetic two-layer Llama checkpoint produced nonzero rank-16 LoRA updates. Two synthetic rows exercised accumulation settings one and two at batch size one. Peak tensor memory for the latter was 17,861,632 bytes. Incompatible configuration, interrupted staging, promotion and rollback were exercised. | No personal examples or production adapter were used |
| 7 | All six DeepSeek files passed SHA-256 verification. LM Studio and Magnitude CLI 0.3.51 both indexed the same installed copy on D: RAID. | Live inference and storage measurements are pending available memory |
| 8 | The local 26B Gemma model generated a synthetic parity repair. Independent tests failed before the patch and passed twice in fresh containers afterwards. It entered temporary unapproved review storage. Tests cover flakiness, duplicates, blocked input, pause, label review, revocation and alias rollback. | No automatic approval or deployment |
| 9 | The signed temporary VS Code test host registered commands and displayed verification evidence and a cancelled state on reconnect using fixtures. The CLI used a real JWT, backend, LM Studio and Docker on a temporary project. UI and SDK use generated types. | No user workspace or credentials used |

## Held-out comparison

See the [raw measurements](evaluation.json). The three original cases are pinned by the same suite hash for both trials. Their task families and normalized prompts and input sources are excluded from the learning pipeline. The benchmark bypasses project memory. Results are descriptive and far too small to establish comparative coding quality.

| Configuration | Stable unique | Elapsed time | Handle | Solved |
| --- | --- | --- | --- | --- |
| LM Studio Gemma 26B, fixed | Pass | Pass | Pass | 3/3 |
| Gemma 26B with S2 routing | Clarification | Pass | Clarification | 1/3 |
| Gemma 26B with sample preference | Pass | Pass | Pass | 3/3 |
| Qwen coder 0.5B base on CPU | Invalid edit | Invalid edit | Invalid edit | 0/3 |
| Same Qwen with LoRA on CPU | Invalid edit | Invalid edit | Pass | 1/3 |

Core was loaded on CPU during the Gemma trial. Total GPU memory sampled across the device peaked at 23,029 MiB. The Gemma model was already resident, so no cold-load measurement is claimed. The sample preference was synthetic and is distinct from weight personalization. The Qwen trial used greedy decoding and strict JSON parsing without the constrained decoding offered by LM Studio. Only valid patches were eligible for sandbox execution. The CPU adapter failed critical cases and was never promoted.

The [repeat profile](warm-profile.json) records the SHA-256 of the resident Q4_K_M GGUF. All three fixed cases passed with CPU Core loaded. Response times were 7.766, 9.569 and 8.681 seconds. The last two calls yielded 116.932 reported output tokens per second including prompt processing. GPU usage peaked at 22,511 MiB in this sample. Host disk counters include the concurrent download and Docker. Repeat on an idle machine for storage comparisons. The runtime inspection confirmed the model was resident, so the cold measurement remains open.

## Current default with Core loaded

The [Gemma 12B profiles](gemma12-profiles.json) include the SHA-256 of the text GGUF, Docker image ID, suite digest and per-case timing. On 2026-12-24 LM Studio was started with no loaded models. Dragonfly S2 ran on CPU. The selected model was Gemma 4 12B Q4 on the RTX 3090 Ti. LM Studio reported an 8,192-token context and parallelism of four. The operating system cache was left intact and the file had been read to compute its hash. GPU figures sample the entire device.

| Run | Output limit | First edit response | Peak GPU memory | Outcome |
| --- | ---: | ---: | ---: | --- |
| Unloaded | 2,048 | 16.024 s | 11,453 MiB | First case passed, second response incomplete |
| Resident | 2,048 | 6.228 s | 11,435 MiB | First case passed, second response incomplete |
| Resident | 4,096 | 5.934 s | 11,436 MiB | All three cases verified |

The first two profiles ended early and did not measure the third case. Increasing the output limit allowed the second case to finish in 39.766 seconds with 2,812 reported completion tokens. The example now reserves 4,096 tokens for 12B output. This leaves less input space. The change was tuned against the observed failures, so this is a regression check and cannot establish independent improvement. The smaller E2B example and existing configurations retain the previous 2,048-token limit.

## Switching local coding models

On 2026-12-24 LM Studio loaded the existing Gemma 4 12B Q4 and Gemma 4 E2B files on the RTX 3090 Ti with 8,192 tokens, one parallel prediction and full GPU offload requested. The original 26B instance remained registered. The following single synthetic addition runs used agent/local_check.py and the locally pinned Python Docker image. Both changed subtraction to addition and passed independent checks on positive and negative operands. These samples demonstrate switching and execution only.

| Alias | LM Studio model | Load time | Estimated GPU memory | Response time |
| --- | --- | --- | --- | --- |
| default | gemma-4-12b-uncensored@q4_k_m | 51.44 s | 8.53 GiB | 2.860 s |
| small | gemma-4-e2b-uncensored-hauhaucs-aggressive | 42.85 s | 5.94 GiB | 1.529 s |

The interactive picker repeated the smaller run in 1.505 seconds of inference. With the 12B model configured as the default, the authenticated CLI and backend selected E2B, recorded its model ID, verified the patch in Docker and read the cancelled run back. Tests covered alias isolation, model availability changes, opt-out from escalation and repair inheritance. No private deployment settings changed. DeepSeek remains installed and excluded from the example's active routes. Its earlier live validation gates remain open.

## Standalone web demo

The loopback demo served its HTML and both configured model aliases on 2026-12-24. Session issuance, authentication and rejected cross-origin or unauthorized actions were tested. The running API returned the 12B and E2B IDs in separate runs. Both failed the original addition fixture and passed the candidate twice in Docker. The demo recorded 11.406 and 46.431 seconds respectively. These include runtime setup and are unsuitable for comparing steady-state speed. The history endpoint returned both verified runs. Direct browser inspection was unavailable.

## Explicit local model loading

With the LM Studio API running and both model files initially unloaded, the original selector reported both as available. After adding explicit residency checks, the demo reused a loaded 12B instance and loaded E2B through the new endpoint in 42.96 seconds. The LM Studio inventory confirmed both exact IDs with 8,192-token contexts. Using the authenticated demo API, both proposed patches passed both verification runs. The respective inference times were 4.234 and 1.791 seconds. No teacher routing was enabled.

## Regression checks

The model selection change passed 80 tests across the agent (49, including Docker), backend (12, including the live client flow), UI (14) and TypeScript SDK (5). The previous model-service run passed 132 tests. The Core code was unchanged and its tests were not repeated for the selector. Lint, type checks, builds, generated contract validation and strict OpenSpec validation passed. The UI build emitted a chunk size warning.

The agent suite now covers same-volume installation, refusal to overwrite existing models, partial and corrupt downloads, malformed teacher discovery, synthetic rollback, context reporting and tool response validation. Loopback HTTP tests exercise cancellation before headers and during a partial response. Both conclude before the two-second transport timeout on Windows. The live Gemma single-file and two-file tests passed again after changing the HTTP reader.

## Training compatibility

The [Gemma 4 12B checkpoint](https://huggingface.co/google/gemma-4-12B-it) at revision 43c9d014b231474fa7212dbb48a762566c2b255d lists Apache 2.0 and a 23,919,549,408-byte safetensors file. Transformers 5.17.0 loaded the tokenizer and applied its template. Building the conditional-generation class with meta tensors yielded 11,959,730,176 parameters. This checked compatibility without allocating the weights. Fitting this checkpoint alongside the resident model was not attempted.

The separate [Qwen2.5-Coder-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct) trial used revision ea3f2471cf1b1f0db85067f1ef93848e38e88c25 and verified the safetensors hash. The trial used four independently verified arithmetic fixtures, CPU float32, rank 16, seed 42, one example per batch and two accumulation steps. No private repository was used. The training packages were isolated in a temporary dependency directory.

## Offline Gemma 12B coding and math trial

On 2026-12-24 the trial verified [the AbacusAI checkpoint](https://huggingface.co/abacusai/Gemma-4-12B-Uncensored/tree/dc434e274d608a8bf0e6904a2c8bf155b4afec70)
with weight SHA-256 `c5d01a8e9e94f39dc522458850e67fb2720979c9953cb8783eeac3c8af1926c2`.
The 160 synthetic examples comprised 30 Python repairs, 30 function implementations and 100 math problems.
Docker verified the reference functions twice. Independent arithmetic checks covered every numeric label.
No repository content, conversations or external teacher outputs were used.

One epoch on an RTX 3090 Ti used double-quantized NF4, BF16 computation, seed 42, LoRA rank 16,
alpha 32, dropout 0.05, AdamW with peak learning rate 0.00008 and 40 optimizer steps.
Two batches of two examples contributed to each step. The training loop took 50.13 seconds
excluding loading and evaluation. Peak allocated device memory was 13,782,265,344 bytes.
The 10,387,456 trainable parameters targeted attention query and value projections.
All 88 initially zero LoRA B matrices had nonzero norms after optimization.
The serialized adapter measured 41,576,136 bytes with SHA-256
`522637b28f4516a385eae5aeeb59cd439798d26ed981be66df2474d140920f26`.

The trainer reloaded the saved adapter and used greedy decoding with up to 160 new tokens
and thinking disabled for both runs. The same NF4 model was used throughout.

| Generated output | Base | With adapter |
| --- | ---: | ---: |
| JSON edits passing Python tests | 0/3 | 1/3 |
| Standalone Python functions passing tests | 5/5 | 5/5 |
| Exact math answers in the requested format | 0/10 | 8/10 |
| Total | 5/18 | 14/18 |

The base produced three invalid edits and ten unparseable math answers. The adapter passed the
handle repair. Its stable-unique edit was invalid and its time-display edit failed the tests.
One math answer was incorrect and one failed the format check. The base model's math score
does not establish that it calculated all ten answers incorrectly. Both critical repair tasks
remain unsolved. The trial cannot justify automatic promotion or equivalence to Astra GPT.

After observing the format failures, a separate diagnostic ranked four answer choices by
mean next-token logit across all four cyclic orderings. It used ten new Python tracing
problems checked in Docker and reused the same ten math questions. Python tracing went
from 2/10 to 3/10, with one new correct answer on recursion. Math stayed at 5/10 with the
same five correct answers. This diagnostic measures answer recognition and does not establish
an improvement in mathematical reasoning. It is separate from the generation scores above.

## Second Gemma adapter and benchmark dashboard

The second trial used a fresh rank-16 adapter over the same frozen NF4 base, 400 synthetic examples
and 100 optimizer steps. All 88 LoRA B matrices changed. Training took 122.76 seconds.
The adapter SHA-256 was `828ec1b0931e37e5666a7b773ef0226962880351bd16d92cec4b9ae5c9577ce7`.

| Model | Python | Math | Reasoning | Total | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen base | 90/200 | 115/150 | 70/150 | 275/500 | 20.856 |
| First adapter | 77/200 | 108/150 | 61/150 | 246/500 | 21.332 |
| Second adapter | 114/200 | 121/150 | 90/150 | 325/500 | 21.322 |

The second trial includes answer-letter training. All models were scored using the highest
next-token logit among four letters, with 125 correct answers in each position.
The 500 questions vary parameters across 20 templates. Docker verified the Python answer keys.
This measures recognition and format familiarity. It does not assess open-ended coding, compare
external providers, or authorize promotion. No serving alias changed.

On the separate generation suite, the repeated frozen baseline scored 5/18, the original
adapter scored 14/18 and the second adapter scored 16/18. The second adapter passed all five
function tasks and two of three repairs in Docker. It returned an invalid stable-unique edit.
Nine of ten math answers were correct. The last fraction problem was incorrect. Format
errors accounted for ten base math misses, one first-adapter miss and zero second-adapter
misses. These are small, previously inspected tasks. The remaining critical repair failure
blocks promotion.

## Unified chat trial

The first joint candidate started from coding Adapter 2 with SHA-256
`828ec1b0931e37e5666a7b773ef0226962880351bd16d92cec4b9ae5c9577ce7`.
It used 24 synthetic examples and no personal images or chat history.
All 176 LoRA tensors changed. Both versions passed six checks covering
math, visual recognition, conversation, screenshot reading, follow-up
context and repair of a screenshot function verified in Docker. The tie
does not demonstrate a gain over Adapter 2. Adapter 2 remains the default.
The local API also answered a separate image question, recalled a variable
from that screenshot and interpreted an attached Python file.

## Incremental training verification

Two disposable full-model rounds on the RTX 3090 Ti used the synthetic joint-001
candidate as a test parent. The first trained on 24 shared fixtures and one new
example. The next loaded the saved child, replayed the earlier example and
added another. Each round changed all 176 LoRA tensors and passed the six
checks, including the Docker repair. The training loops took 25.24 and
25.97 seconds respectively, excluding checkpoint loading and evaluation.
These checks verify continuity and do not establish an accuracy gain.
The temporary candidates were discarded. Live Adapter 2 and its recovery
copy had matching SHA-256 digests. Separate tests cover consent, replay
selection, failed activation, lineage validation and recovery.

## Magnitude preflight

The host inventory found approximately 166 GB free on C: NVMe and 3.39 TB on D: RAID HDD. The 24 GB GPU was shared with the active LM Studio model. A repeat preflight during the download recorded insufficient free VRAM and RAM for a simultaneous cold teacher load. The downloader now checks the pinned manifest, disk requirement including a 10 GB reserve, and both memory budgets before every new or resumed transfer. The timing of this change cannot satisfy the original pre-download ordering retrospectively.

The installer moved the verified set into LM Studio's publisher/repository layout. LM Studio initially rejected Dragonfly's transfer metadata as an invalid model manifest. Renaming it to dragonfly-transfer.json restored indexing. On 2026-12-24 both the LM Studio CLI and its local API listed `deepseek-v4.1-flash-1214` with architecture deepseek41 and the exact byte total. Magnitude's catalog matched the pinned variant path and size to the live local ID `local:hf-ckpt-iq2_xxs:0c0430e48f33`. The standalone check stopped with ram_budget before inference. Only 8,740 MiB of RAM was available when rechecked. The existing Gemma instance was preserved.

The [Magnitude package](https://huggingface.co/magnitudedev/DeepSeek-V4.1-Flash-1214-GGUF) contains a six-shard IQ2_XXS text model under the MIT license at revision 4af51a45a574c17eff8f0565aa6d512eb5e05334. Only the 248,780,427,264-byte text package was requested. No auxiliary vision or drafter files were requested. The download checks each shard against its LFS hash. Magnitude's hardware assessment estimated 18.4 GB GPU, 40.3 GB RAM and 88.2 GB streamed from storage. Actual performance on D: has not been measured. The startup and inference budgets were formalized after transfer began. Timeouts are 5 seconds for metadata, 80 seconds for ordinary calls and 300 seconds for the standalone post-transfer check. The latter requires an idle Magnitude runtime, at least 18,000 MiB free GPU memory and 40,000 MiB free system RAM. It never changes routing.
