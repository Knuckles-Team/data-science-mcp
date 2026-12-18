# CONN-DATA-SCIENCE-MCP-DATA-PLATFORM-OPERATIONS — Implementation plan

Governing spec: [spec.md](spec.md). Rows: [requirements.md](requirements.md).

## Summary

The operation joins the existing tool surface in `data_science_mcp/mcp_server.py`. It reuses the connector's client and auth. One tool per API operation. Read-only. The connector returns typed data; medulla maps it.

## Technical Context

- **Language/Version**: Python 3.14 (floor 3.12)
- **Primary Dependencies**: scion-sdk, fastmcp
- **Storage**: N/A; the connector stores nothing
- **Testing**: pytest; the proof level each row names
- **Target Platform**: Linux containers
- **Project Type**: connector (MCP server)
- **Performance Goals**: N/A
- **Constraints**: one tool per API operation; shared capabilities come from the SDK
- **Scale/Scope**: 2 rows

## Constitution Check

- One owner per concept: pass. The connector owns one external system's calls, mappings and tools only.
- Connectors depend on the SDK and are called through arbora: pass.
- No ratchets: pass. The rows add no suppression.

## Project Structure

```text
data_science_mcp/mcp_server.py  existing
```

## Phase 0: Research

No unknowns. Each row names the code it touches.

## Phase 1: Design

### Interfaces and data model

A new MCP tool with a typed result. No migration.

### Live integration path

Client call, then the MCP tool in `data_science_mcp/mcp_server.py`, then the backend API.

### Quality and release gates

The repo's pre-commit gates and the focused test named in the row.

### Risks, alternatives, and decisions

A backend without the capability returns a typed unsupported result.

## Phase 2: Task approach

`tasks.md` holds one task line per row, producer first.

## Complexity Tracking

None. The constitution check passed.

## Build contract

The repository pre-commit hooks apply: `ruff-format`, `connector-standard`, `secrets`, `tests-fast`. Each row names its proving test. No suppression and no duplicate implementation.

## Production caller chain

1. `CONN-DATA-SCIENCE-MCP-DATA-PLATFORM-OPERATIONS-R001`: (planned) The `data-science-mcp` console script runs `scion_sdk.cli:serve` and loads `data_science_mcp/__init__.py::connector`; the new read tool will register through `tool_registry` next to `register_model_evolution_tools` in `data_science_mcp/mcp_server.py`, and run records today live only in `data_science_mcp/tracking.py::RunTracker`.

2. `CONN-DATA-SCIENCE-MCP-DATA-PLATFORM-OPERATIONS-R002`: `KernelVerifier.verify` in `data_science_mcp/kernels/kernel_verifier.py` runs `data_science_mcp.kernels._runner`, which starts `_worker.py`, which starts `_candidate_worker.py`; the readiness events travel back the same way.

## Cross-repo seams

none. The cited owner rows are library capabilities the connector calls in process; spec.md names them.
