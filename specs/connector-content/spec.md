# CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT — The connector serves its packaged content

Part: conn.data.data-science-mcp — data-science-mcp

Owner: data-science-mcp. Cross-repo IDs: `SCION-CONNECTOR-CONTROL-R071`, `SCION-CONNECTOR-CONTROL-R073`.

## Purpose and user stories

The `data-science-mcp` server serves its packaged skills, prompts and ontology to any client, with no wiring of its own.

## Why a new spec

The specs of this repository were read; none owns this capability. This spec states it for this connector only.

## Scope and interfaces

In scope: the rows of [requirements.md](requirements.md). Out of scope: the SDK modules and the engine, which own the shared capabilities.

## User Scenarios & Testing

### User Story 1 - The connector serves its packaged content (Priority: P1)

The `data-science-mcp` server serves its packaged skills, prompts and ontology to any client, with no wiring of its own.

**Acceptance Scenarios**:

1. **Given** the connector is configured, **When** the behaviour of row `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R001` (default content) is exercised, **Then** `resources/list` includes `skill://` and `ontology://`; `prompts/list` includes each packaged prompt. Planned test: `tests/test_default_content_surfaces.py::test_default_content_lists_skill_and_ontology_resources_and_prompts`.

### Edge Cases

- If `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R001` is not met, its proving test fails: default content.

## Requirements

- **FR-001**: Default content. Rows: `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R001`.
- **FR-002**: Data scientist agent: build models that are accurate and explainable. Rows: `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R003`.
- **FR-003**: ML engineer agent: prepare corpora and run fine-tuning and deep-model training. Rows: `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R004`.
- **FR-004**: Data science operator agent. Rows: `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R005`.
- **FR-005**: Quant analyst agent: quote, size and validate trading strategies from numeric series. Rows: `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R006`.
- **FR-006**: Every prompt states what it changes and waits for approval on each destructive tool it names. Rows: `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R007`.

## Success Criteria

- **SC-001**: `resources/list` includes `skill://` and `ontology://`; `prompts/list` includes each packaged prompt. Planned test: `tests/test_default_content_surfaces.py::test_default_content_lists_skill_and_ontology_resources_and_prompts`. Rows: `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R001`.
- **SC-002**: The prompt `data-science-mcp-data-scientist` is named by exactly one row that states its outcome, tools, changes, approvals and refusals. Rows: `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R003`.
- **SC-003**: The prompt `data-science-mcp-ml-engineer` is named by exactly one row that states its outcome, tools, changes, approvals and refusals. Rows: `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R004`.
- **SC-004**: The prompt `data-science-mcp-operator` is named by exactly one row that states its outcome, tools, changes, approvals and refusals. Rows: `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R005`.
- **SC-005**: The prompt `data-science-mcp-quant-analyst` is named by exactly one row that states its outcome, tools, changes, approvals and refusals. Rows: `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R006`.
- **SC-006**: Every prompt states what it changes and waits for approval on each destructive tool it names. Rows: `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R007`.

## Assumptions

- The external system is reachable with operator-supplied credentials.
- The SDK and engine contracts the rows cite are at the floors declared in `pyproject.toml`.

## Traceability

| Label | Rows | Design section | Test ID | Evidence |
|---|---|---|---|---|
| FR-001 | `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R001` | [plan.md](plan.md) | T-001 | [test-spec.md](test-spec.md) |
| FR-002 | `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R003` | [plan.md](plan.md) | T-002 | [test-spec.md](test-spec.md) |
| FR-003 | `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R004` | [plan.md](plan.md) | T-003 | [test-spec.md](test-spec.md) |
| FR-004 | `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R005` | [plan.md](plan.md) | T-004 | [test-spec.md](test-spec.md) |
| FR-005 | `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R006` | [plan.md](plan.md) | T-005 | [test-spec.md](test-spec.md) |
| FR-006 | `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R007` | plan.md Production caller chain | T-006 | tests/test_prompt_approval.py::test_every_prompt_waits_for_approval_on_the_destructive_tools_it_names |
