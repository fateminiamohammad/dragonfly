## ADDED Requirements

### Requirement: Controlled tool calls
The assistant SHALL require an enabled tool and a valid approval mode before execution.

#### Scenario: Manual
- **WHEN** a user requests a manual tool
- **THEN** the exact input is displayed before execution and the user may cancel

#### Scenario: Auto
- **WHEN** a user explicitly submits a command for a tool set to Auto
- **THEN** it runs without a second prompt within the enabled session

#### Scenario: Recommendation
- **WHEN** a model recommends a tool
- **THEN** it cannot execute the tool without human review
