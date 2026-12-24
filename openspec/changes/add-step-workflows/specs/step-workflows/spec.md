## ADDED Requirements

### Requirement: Route dependent work
Core SHALL plan bounded dependent tasks and execute on one base using approved routes. Step overrides SHALL take precedence over the tab selection. The workflow SHALL leave NA, training and teacher settings unchanged.

#### Scenario: Build an engineering application
- **WHEN** Auto receives a mixed engineering application goal
- **THEN** it separates inputs, requirements, design, implementation, engineering review, code review and synthesis
- **AND** each reviewer receives the relevant output and identifies its actual adapter.

#### Scenario: Use online evidence
- **WHEN** a user supplies a search query for a plan
- **THEN** the existing tool session and approval rules apply to that exact query
- **AND** generated text never triggers a tool.

### Requirement: Inspect and control progress
The local user SHALL see a compact timeline with expandable tasks, adapter reasons, handoffs, elapsed time, outcomes and a single final answer.

#### Scenario: Change the reviewer
- **WHEN** the user overrides an unstarted step
- **THEN** the controller validates it and keeps earlier results unchanged.

#### Scenario: Inconclusive model review
- **WHEN** a review repeats an earlier output or contains no usable prose
- **THEN** the controller retries once and flags a second failure for manual review.

#### Scenario: Stop a run
- **WHEN** a user cancels
- **THEN** no subsequent step runs, unfinished work cannot appear successful and completed results remain inspectable.
