## 1. Command and execution plan

- [x] 1.1 Parse explicit commands, role hints and bounded multiline jobs. Reject invalid input before scheduling.
- [x] 1.2 Coordinate one batch, serialize model requests and overlap Docker checks. Preserve finished results on stop.
- [x] 1.3 Route explicit project jobs through the authenticated controller. Keep application outside chat.

## 2. Dashboard plan

- [x] 2.1 Connect the resident adapter and keep model switching, training and chat mutually exclusive during a batch.
- [x] 2.2 Expose command help, live states, output review and stop controls. Keep regular chat as the default.

## 3. Verification and release plan

- [x] 3.1 Test parsing, concurrency, failure isolation, cancellation, authorization boundaries and dashboard controls.
- [x] 3.2 Update operator docs and validate OpenSpec. Restart only while idle and verify a disposable live batch. Roll back by disabling the new command path and restoring the previous chat assets if necessary.
