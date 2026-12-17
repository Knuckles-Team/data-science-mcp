# Seam: training, export and the structure manifest

Provider: data-science-mcp CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002
Consumer: lean-mcp CONN-LEAN-MCP-R035

## Wire shape

The export result holds `export_ref`, `manifest` and `manifest_digest`. The manifest has `description_digest`, `layers` (operator, input shape, output shape, element type, parameter shapes), `parameter_count` and `weights_digest`. The result also carries `manifest_digest`.

## Refusal codes

`WEIGHTS_NOT_FOUND` and `EXPORT_RELOAD_DIFFERS`.

## Authoritative types

The manifest schema is owned here (`data_science_mcp/network_training.py`, planned).

## Test vectors

`tests/vectors/manifest_perceptron.json` (planned) is shared with the lean-mcp tests of the match check.
