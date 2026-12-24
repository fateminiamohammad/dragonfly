## ADDED Requirements

### Requirement: Route tasks with Dragonfly Core
The router SHALL select only eligible providers using structured Core decisions and explicit policy.

#### Scenario: Supported operation
- **WHEN** Core selects an eligible local coding model with sufficient confidence
- **THEN** record the route and reason with the run

#### Scenario: Failure or policy boundary
- **WHEN** Only a disallowed remote provider is available
- **THEN** stop with no_eligible_provider and disclose no task data
