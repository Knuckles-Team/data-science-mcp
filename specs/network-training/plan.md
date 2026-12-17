# CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING — Plan

## Summary

The connector gains four tools that train, export and quantize a small network and a provenance record on each result.

## Technical Context

- **Language/Version**: Python 3.14 (floor 3.12).
- **Primary Dependencies**: `torch` of the training extra, `numpy`, the SDK.
- **Storage**: Weights and manifests under the connector export root; no database.
- **Testing**: pytest under `tests/`; each row names its test.
- **Target Platform**: Linux hosts that run the connector; devices are targets only.
- **Project Type**: MCP connector tools.
- **Performance Goals**: One epoch of a 50 000 parameter perceptron over 10 000 samples takes at most 5 s on one CPU core.
- **Constraints**: No proof claim is made. No network access during a training call. Paths follow the path policy.
- **Scale/Scope**: 5 behaviour rows.

## Constitution Check

- **R-I. Connector scope**: pass. The tools train and export with this connector's own training libraries.
- **Organization standards**: pass. Rows follow the spec standard and name no private host or path.

## Project Structure

- `data_science_mcp/network_training.py` (planned)
- `data_science_mcp/mcp_server.py` (tool registration)
- `tests/test_network_training.py` (planned)

## Phase 0: Research

Unknowns and their resolution are in [research.md](research.md).

## Phase 1: Design

- **Owner.** The connector owns training and export, the one external capability of this system.
- **Cohesion.** One module holds the logic of these tools; they change together.
- **Dependency direction.** The module depends on the connector's own helpers and the SDK; nothing depends back on it.
- **Interface depth.** none. Concrete functions with one production caller each in the tool registration.
- **Special cases.** none. Device and data differences are inputs, not branches.
- **State.** none. Each call is a pure request and reply; files are content addressed.
- **Environment.** Knobs are environment settings read once at start. No script is added.

## Phase 2: Task approach

Deliver the rows in the order of the requirements file; producer rows come first.

## Complexity Tracking

None.

## Build contract

Each tool is registered once with a typed result. New refusal codes are unique within the connector. No secret is returned or logged.

## Production caller chain

- Entry: MCP tool `network_train` in `data_science_mcp/mcp_server.py` -> `train_network` -> the torch loop.
- Entry: MCP tools `network_export` and `network_quantize` -> `export_network` and `quantize_network`.

## Cross-repo seams

- Export match: the manifest of CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002 is read by CONN-LEAN-MCP-R035 (contracts/network-training.md).
