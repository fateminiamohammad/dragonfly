## ADDED Requirements

### Requirement: Learn from verified solutions
The learning pipeline SHALL separate teacher generation, independent verification, training consent and release approval.

#### Scenario: Supported operation
- **WHEN** A verified and approved solution has training permission
- **THEN** include it once in the next versioned dataset

#### Scenario: Failure or policy boundary
- **WHEN** A candidate passes generated tests but fails independent tests
- **THEN** exclude it from training and record the failed checks
