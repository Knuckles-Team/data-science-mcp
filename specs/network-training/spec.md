# CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING — Train, export and quantize a small network

Owner: data-science-mcp. Cross-repo IDs: CONN-LEAN-MCP-R035, MEDULLA-NETWORK-DESIGN-R004.2.

## Delivery mapping

Component: data-science-mcp connector
Part: conn.data.data-science-mcp — data-science-mcp
Depends-on: [SCION-CONNECTOR-CONTROL-R071](https://github.com/Knuckles-Team/scion-sdk/blob/main/specs/connector-control/requirements.md)
Code: ../../data_science_mcp/network_training.py ../../data_science_mcp/mcp_server.py

## Outcome and scope

A caller trains a small network from a description within a time, memory and epoch budget, exports it with a manifest and quantizes it. Every result carries its provenance and a measured accuracy. The connector proves nothing about the network. The prover connector checks the structure against the manifest and the design engine decides.

## User Scenarios & Testing

### User Story 1 - A caller trains and exports a small network (Priority: P1)

The design engine has chosen a perceptron for a sensor board and wants trained weights.

**Acceptance Scenarios**:

1. **Given** a canonical description and a data set, **When** the caller trains with a budget, **Then** the call returns weights and a measured held-out accuracy.
2. **Given** a budget of one epoch for a network that needs ten, **When** the caller trains, **Then** the call refuses `BUDGET_EXCEEDED`.

### User Story 2 - A caller quantizes the network for a device without floating point (Priority: P2)

The device has no floating-point unit.

**Acceptance Scenarios**:

1. **Given** a trained export, **When** the caller quantizes to 8 bits, **Then** the call returns a fixed-point export and the measured accuracy.

### Edge Cases

- The data set is not found: the call refuses `DATASET_NOT_FOUND`.
- An operator is not trainable in the first slice: the call refuses `OPERATOR_NOT_TRAINABLE`.
- The export reloads to different outputs: the call refuses `EXPORT_RELOAD_DIFFERS`.
- The calibration data is missing: the call refuses `CALIBRATION_DATA_MISSING`.

## Requirements

- **FR-001**: The connector trains within a budget and reproduces a run from one seed. Rows: `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001`.
- **FR-002**: The connector exports weights with a manifest that reloads to the same outputs. Rows: `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002`, `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R003`.
- **FR-003**: The connector quantizes and reports measured accuracy. Rows: `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R004`.
- **FR-004**: Each result carries a provenance record. Rows: `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R005`.

## Success Criteria

- **SC-001**: A repeated run with one seed gives one weights digest. Rows: `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001`.
- **SC-002**: An over-budget run refuses with the code. Rows: `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001`.
- **SC-003**: Each export has a manifest and reloads to the same outputs. Rows: `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002`, `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R003`.

## Assumptions

- Training runs on CPU torch in the first slice; accelerators are a later row.
- The data set sits inside the connector data root under the path policy.

## Why a new spec

The specs of this repository were read: `connector` holds the packaging rows, `connector-content` the served content rows and `data-platform-operations` the data platform rows. None covers training a small network from a description. The training trainers serve language-model tasks and `ml_engine.py` fits estimators, and neither exports weights with a manifest.

## Scope and interfaces

In scope: training within a budget, export with a manifest, quantization and the provenance record. Out of scope: proofs about the network (the prover connector), the choice of network (the design engine), deployment and measurement on a device (the tunnel connector).

## Traceability

| Label | Rows | Design section | Test ID | Evidence |
|---|---|---|---|---|
| FR-001 | `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001` | [plan.md](plan.md) | T-001 | [test-spec.md](test-spec.md) |
| FR-002 | `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002`, `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R003` | [plan.md](plan.md) | T-002 | [test-spec.md](test-spec.md) |
| FR-003 | `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R004` | [plan.md](plan.md) | T-003 | [test-spec.md](test-spec.md) |
| FR-004 | `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R005` | [plan.md](plan.md) | T-004 | [test-spec.md](test-spec.md) |
