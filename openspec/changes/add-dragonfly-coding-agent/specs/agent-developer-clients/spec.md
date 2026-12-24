## ADDED Requirements

### Requirement: Deliver IDE integration and benchmarks
CLI and IDE clients SHALL expose the same run state, verification evidence and approval controls.

#### Scenario: Supported operation
- **WHEN** A run is opened in both clients
- **THEN** show the same patch digest, checks and approval state

#### Scenario: Failure or policy boundary
- **WHEN** An IDE reconnects after cancellation
- **THEN** show the terminal state without resubmitting or applying changes
