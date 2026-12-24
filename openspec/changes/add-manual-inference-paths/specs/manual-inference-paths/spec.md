## ADDED Requirements

### Requirement: Select a path
The dashboard SHALL let a user select Dragonfly Core or NA Dragonfly independently of the active adapter.

#### Scenario: Run NA Dragonfly
- **WHEN** the user submits a typed decision
- **THEN** the encoder returns probabilities without generation, tool execution or fallback

### Requirement: Review teacher labels
The dashboard SHALL separate Gemma advice from decision inference and training.

#### Scenario: Approve a label
- **WHEN** the user verifies or corrects an explicit teacher suggestion and approves it
- **THEN** a private labelled record is saved with teacher provenance without updating any live weights
