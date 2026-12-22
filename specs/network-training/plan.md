# CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING — Implementation plan

Governing spec: [spec.md](spec.md). Rows: [requirements.md](requirements.md).

## Summary

`network_training.py` trains a small network from a canonical description inside a budget and exports it with a manifest.

## Technical Context

- **Language/Version**: Python 3.14 (floor 3.12)
- **Primary Dependencies**: scion-sdk, the training extra (CPU build)
- **Storage**: weights and export files under `NETWORK_EXPORT_ROOT`, named by digest
- **Testing**: pytest with a small fixture data set
- **Target Platform**: Linux containers on a CPU host
- **Project Type**: connector (MCP server)
- **Performance Goals**: 5 s for one epoch of 50000 parameters over 10000 samples
- **Constraints**: one tool per operation; the data reference is confined by the path policy
- **Scale/Scope**: 2 rows

## Constitution Check

- One owner per concept: pass. The connector owns training and export; the engine owns the choice and the record.
- Connectors depend on the SDK and are called through arbora: pass.
- No ratchets: pass.

## Project Structure

```text
data_science_mcp/network_training.py  (new)
data_science_mcp/mcp_server.py  existing
data_science_mcp/path_policy.py  existing
tests/test_network_training.py  (new)
```

## Phase 0: Research

No unknowns. The split rule (last fifth in file order), the determinism rule (one thread, one seed) and the budget meaning (a cap checked against the run length) are fixed in the rows.

## Phase 1: Design

1. **Owner.** This connector trains and exports. The design engine chooses the network and records the measurement (`MEDULLA-NETWORK-DESIGN-R004.2`).
2. **Cohesion.** Training, the budget check and the manifest change together in one module.
3. **Dependency direction.** The module points to the path policy and the training extra; nothing points back.
4. **Interface depth.** Two tools hide the loop, the budget and the digests behind one call each.
5. **Special cases.** A budget below the run length refuses before training; an over-budget run stores nothing.
6. **State.** None between calls; the files are named by digest.
7. **Environment.** `DATA_SCIENCE_DATA_ROOT` and `NETWORK_EXPORT_ROOT`; the training extra is installed in the connector image.

## Phase 2: Task approach

`tasks.md` holds one task line per row, producer first.

## Complexity Tracking

None. The constitution check passed.

## Build contract

The repository pre-commit hooks apply: `ruff-format`, `connector-standard`, `secrets`, `tests-fast`. Each row names its proving test. No suppression and no duplicate implementation.

## Production caller chain

1. `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001`: the `data-science-mcp` console script runs `scion_sdk.cli:serve`, which loads `data_science_mcp/__init__.py::connector`; the tool `network_train` (planned) in `data_science_mcp/mcp_server.py` calls `train_network` in `data_science_mcp/network_training.py` (new).
2. `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002`: the tool `network_export` (planned) in `data_science_mcp/mcp_server.py` calls `export_network` in `data_science_mcp/network_training.py` (new).

## Cross-repo seams

- Training and export are called by the design engine through arbora: [network-training.md](contracts/network-training.md) (providers `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001` and `CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002`, consumer `MEDULLA-NETWORK-DESIGN-R004.2`).
- Seam: capability class for a built-in agent: `ARBORA-BUILTIN-R081`. Contract: [arbora-capability-class.md](contracts/arbora-capability-class.md).
