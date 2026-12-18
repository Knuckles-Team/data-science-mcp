# CONN-DATA-SCIENCE-MCP-DATA-PLATFORM-OPERATIONS — Operations the data-platform vocabulary needs

Part: conn.data.data-science-mcp — data-science-mcp

Owner: data-science-mcp. Cross-repo IDs: `MEDULLA-DATAPLAT-VOCAB-R009`.

## Purpose and user stories

The medulla data-platform vocabulary answers competency questions from connector facts. One question needs an operation this connector lacks. This spec owns that operation.

## Why a new spec

The existing specs in `specs/` cover packaged content and identity, not tool operations. None owns a new connector operation.

## Scope and interfaces

Owned: the operation named in the first row, touching `data_science_mcp/mcp_server.py`, and the kernel verifier's deadline contract in the second row, touching `data_science_mcp/kernels/`. Non-goal: anything in the medulla vocabulary itself.

## Traceability

| Requirement | Design section | Test ID | Evidence |
|---|---|---|---|
| CONN-DATA-SCIENCE-MCP-DATA-PLATFORM-OPERATIONS-R001 | plan.md | T-001 |  |
| CONN-DATA-SCIENCE-MCP-DATA-PLATFORM-OPERATIONS-R002 | plan.md | T-002 |  |

## Open questions

- None.

## User Scenarios & Testing

### User Story 1 - Operations the data-platform vocabulary needs (Priority: P1)

The medulla data-platform vocabulary answers competency questions from connector facts. One question needs an operation this connector lacks. This spec owns that operation.

**Acceptance Scenarios**:

1. **Given** the connector is configured, **When** the behaviour of row `CONN-DATA-SCIENCE-MCP-DATA-PLATFORM-OPERATIONS-R001` (run-registry read) is exercised, **Then** fixture runs list returns metrics and a baseline id. Planned test: `tests/test_mcp_tools.py::test_run_registry_read_returns_metrics_and_baseline`.
2. **Given** a kernel sandbox is configured, **When** the behaviour of row `CONN-DATA-SCIENCE-MCP-DATA-PLATFORM-OPERATIONS-R002` (kernel verification deadlines start at readiness) is exercised, **Then** a correct candidate passes and each adversarial candidate gets its named error under host load. Proving test: `tests/test_kernel_sandbox_security.py::test_total_deadline_is_measured_from_readiness_on_the_injected_clock`.

### Edge Cases

- If `CONN-DATA-SCIENCE-MCP-DATA-PLATFORM-OPERATIONS-R001` is not met, its proving test fails: run-registry read.

## Requirements

- **FR-001**: Run-registry read. Rows: `CONN-DATA-SCIENCE-MCP-DATA-PLATFORM-OPERATIONS-R001`.
- **FR-002**: Kernel verification deadlines start at readiness. Rows: `CONN-DATA-SCIENCE-MCP-DATA-PLATFORM-OPERATIONS-R002`.

## Success Criteria

- **SC-001**: Fixture runs list returns metrics and a baseline id. Planned test: `tests/test_mcp_tools.py::test_run_registry_read_returns_metrics_and_baseline`. Rows: `CONN-DATA-SCIENCE-MCP-DATA-PLATFORM-OPERATIONS-R001`.
- **SC-002**: A kernel candidate's verdict does not depend on how long interpreter start-up took. Rows: `CONN-DATA-SCIENCE-MCP-DATA-PLATFORM-OPERATIONS-R002`.

## Assumptions

- The external system is reachable with operator-supplied credentials.
- The SDK and engine contracts the rows cite are at the floors declared in `pyproject.toml`.

## Traceability

| Label | Rows | Design section | Test ID | Evidence |
|---|---|---|---|---|
| FR-001 | `CONN-DATA-SCIENCE-MCP-DATA-PLATFORM-OPERATIONS-R001` | [plan.md](plan.md) | T-001 | [test-spec.md](test-spec.md) |
| FR-002 | `CONN-DATA-SCIENCE-MCP-DATA-PLATFORM-OPERATIONS-R002` | [plan.md](plan.md) | T-002 | [test-spec.md](test-spec.md) |
