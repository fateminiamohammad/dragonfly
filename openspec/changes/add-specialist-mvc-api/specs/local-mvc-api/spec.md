## ADDED Requirements

### Requirement: Subject-scoped automatic routing
The controller SHALL support explicitly authorized specialists without granting default, training, blend or teacher status.

#### Scenario: Select an engineering specialist
- **WHEN** a scoped adapter leads the subject on comparable tests
- **THEN** Auto uses it and restores the saved adapter, and refuses changed files or withdrawn permission.

### Requirement: Local inference API
The MVC service SHALL authenticate local clients and expose model discovery and text Chat Completions using the shared Core worker.

#### Scenario: Client requests streaming
- **WHEN** an authorized client requests a stream
- **THEN** the service delivers incremental text, completion status and a final done marker, without writing dashboard history.

#### Scenario: Another operation owns the model
- **WHEN** chat, training or another client is using the worker
- **THEN** a concurrent generation request receives a busy response and cannot interrupt the running job.
