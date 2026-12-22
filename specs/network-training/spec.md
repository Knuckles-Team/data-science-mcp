# CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING — Train and export a small network

Part: conn.data.data-science-mcp — data-science-mcp

Owner: data-science-mcp. Cross-repo IDs: `MEDULLA-NETWORK-DESIGN-R004.2`.

## Purpose and user stories

A caller trains a small network from a canonical description within a time, memory and epoch budget and exports it with a manifest of its structure. Every result carries a measured held-out accuracy and the digests that identify the weights. The connector proves nothing about the network: the design engine decides and records the result.

## Overlap check

No other fleet connector trains a network. `tunnel-manager` deploys and measures
an artifact on a device, and the prover connector proves properties of one;
neither produces weights.

## Cross-connector use cases

An export is named by its manifest and weights digests, which other connectors
refer to.

### CQ-1 Which exported networks did tunnel-manager deploy to a host that systems-manager reports hardware for?

- Join keys: weights digest; machine key of kind host
- OWL: the deployment names the exported artifact and its host
- SHACL: an export carries exactly one weights digest and one manifest digest
- UQL: SELECT ?h WHERE { ?h a :Host ; core:observes ?m }

### CQ-2 Which training datasets of an exported network come from a postgres-mcp table or a documentdb-mcp collection?

- Join keys: dataset digest
- OWL: TrainingRun wasDerivedFrom DatasetVersion
- SHACL: a training run names exactly one dataset version
- UQL: SELECT ?r ?d WHERE { ?r a :TrainingRun ; prov:wasDerivedFrom ?d }

### CQ-3 Which gitlab-api releases ship an export that langfuse-agent holds evaluations for?

- Join keys: manifest digest; release identifier
- OWL: the release refers to the export by its manifest digest
- SHACL: a manifest digest identifies one export
- UQL: SELECT ?r WHERE { ?r a :TrainingRun }

## Why a new spec

The specs of this repository were read: `connector` holds the engine connection and the forecast rows, `connector-content` the packaged content and `data-platform-operations` the data platform rows. None covers training a small network from a description. The searches `git grep -n "network" -- specs` and `git grep -n "export" -- specs` found no owner. The trainers of `data_science_mcp/trainers/` serve language-model tasks, and `ml_engine.py` fits estimators; neither exports weights with a manifest.

## Scope and interfaces

In scope: the tools `network_train` and `network_export`, the budget, the held-out measurement and the manifest. Out of scope: proofs about the network (the prover connector), the choice of network and the elimination (the design engine), quantization, deployment and measurement on a device (the tunnel connector).

## User Scenarios & Testing

### User Story 1 - A caller trains and exports a small network (Priority: P1)

The design engine chose a perceptron for a sensor board and needs trained weights with a measured accuracy.

**Acceptance Scenarios**:

1. **Given** a canonical description and a data set, **When** the caller trains with a budget, **Then** the call returns a weights reference, its digest and the held-out accuracy in parts per million (`CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001`).
2. **Given** a budget of one epoch for a run of ten epochs, **When** the caller trains, **Then** the call refuses `BUDGET_EXCEEDED` (`CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001`).
3. **Given** trained weights, **When** the caller exports them, **Then** the call returns the export reference, the manifest and its digest (`CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002`).

### Edge Cases

- The data set is not found: the call refuses `DATASET_NOT_FOUND`.
- An operator is outside the first slice: the call refuses `OPERATOR_NOT_TRAINABLE`.
- The weights reference is unknown: the export refuses `WEIGHTS_NOT_FOUND`.

## Requirements

- **FR-001**: The connector trains within a budget and reproduces a run from one seed. Rows: `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001`.
- **FR-002**: The connector exports weights with a manifest of the structure. Rows: `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002`.

## Success Criteria

- **SC-001**: A repeated run with one seed gives one weights digest. Rows: `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001`.
- **SC-002**: An over-budget run refuses with the code and stores nothing. Rows: `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001`.
- **SC-003**: Each export has a manifest whose layers equal the description. Rows: `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002`.

## Assumptions

- Training runs on a CPU in the first slice; an accelerator is a later row.
- The data set sits inside the connector data root under the path policy.

## Traceability

| Label | Rows | Design section | Test ID | Evidence |
|---|---|---|---|---|
| FR-001 | `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001` | [plan.md](plan.md) | T-001 | [test-spec.md](test-spec.md) |
| FR-002 | `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002` | [plan.md](plan.md) | T-003 | [test-spec.md](test-spec.md) |
