## ADDED Requirements

### Requirement: Evaluate Magnitude and DeepSeek
The optional teacher SHALL remain disabled until compatibility, resource and usage checks pass.

#### Scenario: Supported operation
- **WHEN** A difficult task permits an available teacher within budget
- **THEN** record the escalation and its measured cost

#### Scenario: Failure or policy boundary
- **WHEN** The engine or model fails preflight
- **THEN** keep the teacher disabled and expose the reason without blocking local runs
