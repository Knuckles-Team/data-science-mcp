# CONN-DATA-SCIENCE-MCP — Test specification

Governing spec: [spec.md](spec.md).

| Test ID | Requirement | Level | Setup and input | Expected observation | Evidence |
|---|---|---|---|---|---|
| T-001 | FR-001 | Unit | Mocked HTTP | the adapter receives the compute scopes, the client is returned, and an unconfigured engine is probed once and logged by error type only. | `tests/test_engine_connection.py` |
| T-002 | FR-002 | Unit | Engine settings from the environment | the signed context carries the configured audience. | `tests/test_engine_audience.py` |

## Negative and boundary cases

The tests cover the error path that each row names.

## Quality and release proof

Run `pytest -q`. The served proof is the fleet acceptance check through the gateway.

## Rows awaiting bound tests
- `CONN-DATA-SCIENCE-MCP-R003`: planned proof `tests/test_distilled_scores.py::test_tool_uploads_median_scores_with_bounds`. Expected: A recording uploader receives the median 16-bit fixed-point score with minimum and maximum bounds per document.. Refusal: An unknown scorer_id is refused with SCORER_UNKNOWN and nothing is uploaded..

## Row test entries

- `CONN-DATA-SCIENCE-MCP-R004`: `tests/test_scion_0_16.py::test_the_scion_sdk_0_16_line_is_served` — parses pyproject.toml, asserts every scion-sdk requirement holds >=0.16.0,<0.17, reads uv.lock for a resolved 0.16.x scion-sdk, and imports the SDK RefusalError the served refusals ride on.
- `CONN-DATA-SCIENCE-MCP-R015`: `tests/test_effects.py::test_every_served_tool_has_its_declared_effect` — the effect table over every served tool; `tests/test_effects.py::test_a_destructive_tool_needs_an_approval` — each destructive tool refuses an unapproved call; `tests/test_effects.py::test_a_document_read_serves_named_fields`.

## Failure modes

| Row | Invalid input | Missing dependency | Concurrency or race | Partial failure | Retry and idempotency | Timeout or limit | Authz boundary | Upgrade, migration, rollback |
|---|---|---|---|---|---|---|---|---|
| `CONN-DATA-SCIENCE-MCP-R004` | n/a: the row reads a manifest and a lock, it takes no input | n/a: the dependency set is fixed by pyproject.toml | n/a: resolution is single-threaded at build time | n/a: the manifest and the lock resolve whole or not at all | n/a: reading them is a pure read | n/a: no I/O beyond the local files | n/a: the row holds no credential | `CONN-DATA-SCIENCE-MCP-R004` (the bound test fails when a pin leaves the 0.16 line or the lock resolves another line) |
| `CONN-DATA-SCIENCE-MCP-R015` | `CONN-DATA-SCIENCE-MCP-R015` (an unapproved destructive call is refused) | n/a: the declaration needs only the pinned SDK | n/a: each call is judged alone | n/a: the approval is checked before any effect | `CONN-DATA-SCIENCE-MCP-R015` (a repeated call is judged again) | n/a: the row sets no limit | `CONN-DATA-SCIENCE-MCP-R015` (approval_required without an approval reference) | `CONN-DATA-SCIENCE-MCP-R015` (a new tool fails the pinned count until it is classified) |
