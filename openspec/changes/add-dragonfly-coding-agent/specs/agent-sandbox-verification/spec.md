## ADDED Requirements

### Requirement: Run tests and review changes
Generated code SHALL execute only in an isolated worker with enforced limits and explicit approval before applying changes.

#### Scenario: Supported operation
- **WHEN** A verified diff is approved and its base still matches
- **THEN** apply exactly the reviewed patch and record the outcome

#### Scenario: Failure or policy boundary
- **WHEN** Isolation is unavailable or the patch changed after approval
- **THEN** block execution or application respectively and request fresh verification as needed
