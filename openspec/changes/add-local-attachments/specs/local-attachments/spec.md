## ADDED Requirements

### Requirement: Review local files
The local dashboard SHALL accept PDF, Word, Excel, plain text and still images on both model paths.

#### Scenario: Attach a spreadsheet
- **WHEN** the user selects a sheet and confirms the preview
- **THEN** the text is attached to chat or placed in the NA decision document without submitting automatically

#### Scenario: Image input
- **WHEN** a user supplies an image to NA Dragonfly
- **THEN** local perception produces editable evidence without invoking Gemma

#### Scenario: Invalid files
- **WHEN** a file is unreadable or exceeds processing limits
- **THEN** the user sees a clear error and can retry without losing the previous input
