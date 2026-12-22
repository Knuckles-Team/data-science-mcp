# CONN-DATA-SCIENCE-MCP — Engine compute connection

Part: conn.data.data-science-mcp — data-science-mcp

Owner: data-science-mcp. Cross-repo IDs: `MEDULLA-DECISION-ENGINE-R910.1`, `MEDULLA-DECISION-ENGINE-R910.5`, `MEDULLA-DECISION-ENGINE-R910.8`.

## Purpose and user stories

A model or quant tool must run its compute in the graph engine. The connector must reach the engine with a signed request context.

## Overlap check

No other fleet connector trains, evaluates or forecasts with these models.
`documentdb-mcp`, `postgres-mcp` and `vector-mcp` store and search records; they
fit no model. The engine owns the compute that this connector calls.

## Cross-connector use cases

The connector's runs and datasets join other connectors' records through the
dataset digest and the run name.

### CQ-1 Which training runs used a dataset that was exported from a postgres-mcp table and recorded in a gitlab-api pipeline?

- Join keys: dataset digest; pipeline identifier
- OWL: TrainingRun wasDerivedFrom DatasetVersion
- SHACL: a training run names exactly one dataset version
- UQL: SELECT ?r ?d WHERE { ?r a :TrainingRun ; prov:wasDerivedFrom ?d }

### CQ-2 Which dataset versions were curated from documents that documentdb-mcp holds and embeddings that vector-mcp indexes?

- Join keys: record content digest
- OWL: DatasetVersion wasDerivedFrom its parent datasets
- SHACL: a dataset version carries its fingerprint
- UQL: SELECT ?d ?p WHERE { ?d a :DatasetVersion ; prov:wasDerivedFrom ?p }

### CQ-3 Which models tracked by langfuse-agent evaluations and released through gitlab-api came from a given dataset version?

- Join keys: run name; release identifier
- OWL: TrainingRun wasDerivedFrom DatasetVersion
- SHACL: a run name is unique among the recorded runs
- UQL: SELECT ?r WHERE { ?r a :TrainingRun ; prov:wasDerivedFrom ?d }

## Why a new spec

The `specs/` tree held only the template and the index.
No local spec owned this behavior, so this spec is the first capability spec.

## Scope and interfaces

The connector owns its operations and their MCP tool annotations.
The connector SDK owns tool registration, transport and the shared client contracts.
Code: ../../data_science_mcp/ml_engine.py ../../tests/test_engine_connection.py ../../tests/test_engine_audience.py

## Traceability

| Requirement | Design section | Test ID | Evidence |
|---|---|---|---|
| FR-001 | plan.md#architecture | T-001 | `tests/test_engine_connection.py` |
| FR-002 | plan.md#architecture | T-002 | `tests/test_engine_audience.py` |

## Open questions

- None.

## User Scenarios & Testing

### User Story 1 - Engine compute connection (Priority: P1)

A model or quant tool must run its compute in the graph engine. The connector must reach the engine with a signed request context.

**Acceptance Scenarios**:

1. **Given** the connector is configured, **When** the behaviour of row `CONN-DATA-SCIENCE-MCP-R001` (signed engine compute connection) is exercised, **Then** `tests/test_engine_connection.py` must show: the adapter receives the compute scopes, the client is returned, and an unconfigured engine is probed once and logged by error type only. Test: `tests/test_engine_connection.py::test_connects_with_a_signed_compute_context`.
2. **Given** the connector is configured, **When** the behaviour of row `CONN-DATA-SCIENCE-MCP-R002` (engine audience from the deployment) is exercised, **Then** `tests/test_engine_audience.py` must show: the signed context carries the configured audience. Test: `tests/test_engine_audience.py::test_signed_context_carries_the_configured_audience`.
3. **Given** the connector is configured, **When** the behaviour of row `CONN-DATA-SCIENCE-MCP-R003` (served tool uploads teacher scores) is exercised, **Then** served tool uploads teacher scores.

### User Story 2 - Forecast a series with the model that has earned it (Priority: P2)

A person or agent needs a forecast of a measured series. The connector runs the baselines and, where the engine allows it, a pretrained model, and returns quantiles with the identity of each model.

**Acceptance Scenarios**:

1. **Given** a batch of series, **When** the client calls `forecast`, **Then** each series returns a monotone quantile matrix for each model with its digest and licence (`CONN-DATA-SCIENCE-MCP-R010`).
2. **Given** a series, **When** the client calls `forecast_backtest`, **Then** no origin uses a later value (`CONN-DATA-SCIENCE-MCP-R011`).
3. **Given** non-commercial weights, **When** the declared use is commercial, **Then** the model is refused before any file is read (`CONN-DATA-SCIENCE-MCP-R012`).
4. **Given** the engine is absent, **When** the client asks for `auto`, **Then** the seasonal naive result returns (`CONN-DATA-SCIENCE-MCP-R013`).
5. **Given** results of a forecast, **When** the client calls `forecast_store`, **Then** each result is stored as one record or refused with its code (`CONN-DATA-SCIENCE-MCP-R014`).

### Edge Cases

- If `CONN-DATA-SCIENCE-MCP-R001` is not met, its proving test fails: signed engine compute connection.
- If `CONN-DATA-SCIENCE-MCP-R002` is not met, its proving test fails: engine audience from the deployment.
- If `CONN-DATA-SCIENCE-MCP-R003` is not met, its proving test fails: served tool uploads teacher scores.

## Requirements

- **FR-001**: Signed engine compute connection. Rows: `CONN-DATA-SCIENCE-MCP-R001`.
- **FR-002**: Engine audience from the deployment. Rows: `CONN-DATA-SCIENCE-MCP-R002`.
- **FR-003**: Served tool uploads teacher scores. Rows: `CONN-DATA-SCIENCE-MCP-R003`.

- **FR-004**: One forecast tool with interchangeable models. Rows: `CONN-DATA-SCIENCE-MCP-R010`.
- **FR-005**: Rolling-origin backtest without look-ahead. Rows: `CONN-DATA-SCIENCE-MCP-R011`.
- **FR-006**: Weights by pinned digest with a licence. Rows: `CONN-DATA-SCIENCE-MCP-R012`.
- **FR-007**: Engine choice with a seasonal naive fallback. Rows: `CONN-DATA-SCIENCE-MCP-R013`.
- **FR-008**: Results stored as records. Rows: `CONN-DATA-SCIENCE-MCP-R014`.

## Success Criteria

- **SC-001**: `tests/test_engine_connection.py` must show: the adapter receives the compute scopes, the client is returned, and an unconfigured engine is probed once and logged by error type only. Rows: `CONN-DATA-SCIENCE-MCP-R001`.
- **SC-002**: `tests/test_engine_audience.py` must show: the signed context carries the configured audience. Rows: `CONN-DATA-SCIENCE-MCP-R002`.
- **SC-003**: Served tool uploads teacher scores. Rows: `CONN-DATA-SCIENCE-MCP-R003`.

- **SC-004**: Every forecast result names its model, weights digest and licence. Rows: `CONN-DATA-SCIENCE-MCP-R010`, `CONN-DATA-SCIENCE-MCP-R012`.
- **SC-005**: Changing a later value never changes an earlier origin. Rows: `CONN-DATA-SCIENCE-MCP-R011`.
- **SC-006**: A model the engine did not choose does not run under `auto`. Rows: `CONN-DATA-SCIENCE-MCP-R013`.

## Assumptions

- The external system is reachable with operator-supplied credentials.
- The SDK and engine contracts the rows cite are at the floors declared in `pyproject.toml`.

## Traceability

| Label | Rows | Design section | Test ID | Evidence |
|---|---|---|---|---|
| FR-001 | `CONN-DATA-SCIENCE-MCP-R001` | [plan.md](plan.md) | T-001 | [test-spec.md](test-spec.md) |
| FR-002 | `CONN-DATA-SCIENCE-MCP-R002` | [plan.md](plan.md) | T-002 | [test-spec.md](test-spec.md) |
| FR-003 | `CONN-DATA-SCIENCE-MCP-R003` | [plan.md](plan.md) | T-003 | [test-spec.md](test-spec.md) |
| FR-004 | `CONN-DATA-SCIENCE-MCP-R010` | [plan.md](plan.md) | T-004 | [test-spec.md](test-spec.md) |
| FR-005 | `CONN-DATA-SCIENCE-MCP-R011` | [plan.md](plan.md) | T-005 | [test-spec.md](test-spec.md) |
| FR-006 | `CONN-DATA-SCIENCE-MCP-R012` | [plan.md](plan.md) | T-006 | [test-spec.md](test-spec.md) |
| FR-007 | `CONN-DATA-SCIENCE-MCP-R013` | [plan.md](plan.md) | T-007 | [test-spec.md](test-spec.md) |
| FR-008 | `CONN-DATA-SCIENCE-MCP-R014` | [plan.md](plan.md) | T-008 | [test-spec.md](test-spec.md) |
