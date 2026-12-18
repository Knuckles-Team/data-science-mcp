# CONN-DATA-SCIENCE-MCP-DATA-PLATFORM-OPERATIONS — Test specification

Governing spec: [spec.md](spec.md).

| Test ID | Requirement | Level | Setup and input | Expected observation | Evidence |
|---|---|---|---|---|---|
| T-001 | CONN-DATA-SCIENCE-MCP-DATA-PLATFORM-OPERATIONS-R001 | Contract | A fixture backend | fixture runs list returns metrics and a baseline id. |  |
| T-002 | CONN-DATA-SCIENCE-MCP-DATA-PLATFORM-OPERATIONS-R002 | Integration | Real sandbox runner with an injected clock, and a virtual clock for the wait loop | Correct candidate passes, each adversarial candidate gets its named error, readiness starts the total deadline, a sandbox that never reports ready ends at the backstop. |  |

## Negative and boundary cases

A backend without the capability returns a typed unsupported result.

## Quality and release proof

Run the focused test with `uv run pytest` on the new test file.
