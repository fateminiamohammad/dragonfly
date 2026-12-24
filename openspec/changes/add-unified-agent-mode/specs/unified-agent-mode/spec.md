## ADDED Requirements

### Requirement: Supervise local agents
Unified Chat SHALL accept /agent, plan, parallel, status, stop and review commands and limit generation to one active request per resident model.

#### Scenario: Independent jobs
- **WHEN** a user starts several tasks
- **THEN** independent checks can overlap model requests and each task exposes a state and result

#### Scenario: Stop a batch
- **WHEN** a user stops unfinished jobs
- **THEN** no cancelled result is published and completed results remain available

### Requirement: Keep repository access explicit
The service SHALL use the authenticated coding controller for registered project work and SHALL never apply model output directly.

#### Scenario: No project credentials
- **WHEN** a project job is requested without operator configuration
- **THEN** the request fails before execution and local work remains available
