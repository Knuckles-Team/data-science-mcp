# CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING — Research

## Decisions

- D-1: The connector exports a manifest and makes no equality claim. The prover connector compares the manifest with the description by digest and by structure.
- D-2: The reload check is a test with the level `tested`. It says nothing about other inputs.
- D-3: Accuracy is measured on held-out data and reported with the data set digest. The design engine owns the accuracy requirement.
- D-4: The first slice trains only the operators that the first-slice catalogue holds.

## Grounding

- Entry point: `data_science_mcp/mcp_server.py:48` (`register_model_training_tools`) is the model for registering new tools.
- Caller: `data_science_mcp/ml_engine.py:97` (`MLEngine`) shows estimator fit and predict and is not reused for weights.
- Config: `data_science_mcp/path_policy.py:39` (`resolve_data_path`) limits data and export paths.
- Contract: CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R001 holds the packaged content rows and is not extended here.

## Assumptions

- A-1: CPU torch trains the first-slice operators within the budgets. Status: decided D-4. Decision: the budget row names a benchmark.
- A-2: A manifest is enough for a structural match. Status: decided D-1. Decision: the prover connector reads only the manifest.

## Gap sweep

- crud: n/a: the connector stores exports, and cleanup is by the export root policy
- consumers: CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002
- config: CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001
- docs: n/a: the spec documents the change
- observability: CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R005
- security-privacy: CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002
- performance: CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001
- deploy: n/a: no deployment change
- non-goals: n/a: proofs, choice and deployment belong to other owners

## Contradictions

- same-repo: none found
- cross-repo-index: none found; cross-repo rows are cited by ID and filed in their owners
- constitution: none found
- ecosystem-boundaries: none found; this connector owns calls and tools of its own system only

## Alternatives

- Train with the existing language-model trainers. Rejected: they serve language-model tasks and export no manifest.
- Prove equality inside this connector. Rejected: proofs belong to the prover connector.

## Review

- Author: the verified-networks specification agent
- Reviewer: an independent adversarial reviewer, a fresh agent that saw only the specs (run 2026-12-17)
- R-1: An export could differ from its description. Closed by: CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R003
- R-2: A run could not be reproduced. Closed by: CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R005
- R-3: A manifest can drift from the weights. Closed by: CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002
- R-4: The trainable operators can be fewer than the catalogue. Closed by: CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001
