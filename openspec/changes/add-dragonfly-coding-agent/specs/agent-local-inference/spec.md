## ADDED Requirements

### Requirement: Connect LM Studio
Given an enabled local provider, the agent SHALL return a bounded response or a typed failure without external fallback.

#### Scenario: Supported operation
- **WHEN** A configured local model answers a fixture within the configured budget
- **THEN** the caller receives text and the provider ID

#### Scenario: Failure or policy boundary
- **WHEN** The provider times out
- **THEN** return provider_timeout and make no request to another endpoint

### Requirement: Select a smaller local model
The agent SHALL offer project-approved local models and recheck the selected model before sending any project content. Explicit selections SHALL suppress teacher escalation for that run.

#### Scenario: Switch on a constrained machine
- **WHEN** a project owner chooses an available smaller model
- **THEN** use it for that run and record the actual model and revision without changing other users' settings

#### Scenario: A model becomes unavailable
- **WHEN** a selected model is unknown, disabled, offline or exceeds the configured memory budget
- **THEN** reject the request without sending project files to a substitute and allow the user to select another model
