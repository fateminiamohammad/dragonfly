## ADDED Requirements

### Requirement: Distinct named models
The local API SHALL offer two Core modes and three explicit NA aliases without fallback between tracks.

#### Scenario: A decision during generation
- **WHEN** a user submits a typed NA request while Atlas or Forge is busy
- **THEN** only the selected CPU worker scores the options and returns every probability.

### Requirement: Shared attachments and routing
The API SHALL accept local inline content and route Core turns through the same subject and workflow policy as chat.

#### Scenario: Read an attached document
- **WHEN** a client supplies inline document bytes
- **THEN** a bounded separate reader extracts the text without running macros or fetching links.

#### Scenario: Use a screenshot
- **WHEN** a Core turn includes an image
- **THEN** the model receives pixels and automatic vision routing, while NA image inputs use local OCR and labels.

#### Scenario: Mixed engineering and programming task
- **WHEN** the Atlas client submits a recognizable multi-stage goal
- **THEN** the shared planner selects the same adapters as dashboard Auto and streams only the final answer.
