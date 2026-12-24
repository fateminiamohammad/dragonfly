## ADDED Requirements

### Requirement: Select an approved adapter for one answer
The controller SHALL validate requested modes against current approvals and immutable weight identities. Per-message routing SHALL leave the saved default, training lineage and NA model unchanged.

#### Scenario: Automatic topic choice
- **WHEN** the user selects Auto and asks a question
- **THEN** the controller selects only a verified route and records its reason
- **AND** unsupported topics use the saved Core adapter with a visible explanation.

#### Scenario: Explicit selection
- **WHEN** the user chooses a specific approved adapter
- **THEN** that adapter answers without a classification step
- **AND** unknown, blocked or changed versions are rejected.

#### Scenario: Multiple adapters
- **WHEN** a compatible combination passes the paired evaluation
- **THEN** Hybrid can select the measured combination in memory without changing the base
- **AND** missing or regressed combinations stay unavailable.

### Requirement: Keep the base resident
Core SHALL serialize adapter operations, restore the default after temporary inference and prevent routing requests from changing approval or training state.

#### Scenario: Follow-up and isolation
- **WHEN** a follow-up arrives or another tab chooses a different adapter
- **THEN** preserve the relevant thread context and its recorded routing evidence without inheriting another tab's selection.
