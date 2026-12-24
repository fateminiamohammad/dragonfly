## ADDED Requirements

### Requirement: Personalize context
Memory SHALL be opt-in, scoped by owner and repository, and independently removable.

#### Scenario: Supported operation
- **WHEN** An approved preference matches the active project
- **THEN** include it with its source in the context preview

#### Scenario: Failure or policy boundary
- **WHEN** A record is deleted or belongs to another owner
- **THEN** exclude it from retrieval even on a cache hit
