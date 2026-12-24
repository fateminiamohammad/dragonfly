## ADDED Requirements

### Requirement: Plan and propose repository edits
The agent SHALL produce reviewable patches against an identified base without modifying the source checkout.

#### Scenario: Supported operation
- **WHEN** A valid patch targets the captured base
- **THEN** show the diff and mark verification pending

#### Scenario: Failure or policy boundary
- **WHEN** A patch writes outside the snapshot
- **THEN** reject the entire patch and preserve the checkout
