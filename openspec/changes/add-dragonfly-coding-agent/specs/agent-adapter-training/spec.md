## ADDED Requirements

### Requirement: Train a personalized coding adapter
Training SHALL use only eligible approved examples and preserve the active model until evaluation and promotion.

#### Scenario: Supported operation
- **WHEN** A compatible candidate passes the recorded gates and an operator approves it
- **THEN** switch the serving alias atomically and retain the previous version

#### Scenario: Failure or policy boundary
- **WHEN** A job exhausts GPU memory or includes an unapproved example
- **THEN** fail the job without changing the serving alias
