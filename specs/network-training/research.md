# CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING — Research

## Grounding

- Path policy: `data_science_mcp/path_policy.py:21` (`data_root`) and `:40` (resolve beneath the data root).
- Tool registration: `data_science_mcp/__init__.py:1` (the connector entry) and `data_science_mcp/mcp_server.py:1`.
- Existing row: `CONN-DATA-SCIENCE-MCP-R001` (the engine connection).
- Cross-repo row: `MEDULLA-NETWORK-DESIGN-R004.2` (the consumer of the measured accuracy).

## Assumptions

- A-1: The design engine compares accuracy as an integer in parts per million. Status: resolved-by-fact `MEDULLA-NETWORK-DESIGN-R004.2`. Decision: the result carries `held_out_accuracy_ppm`.
- A-2: One CPU thread with deterministic algorithms gives identical weights for one seed. Status: decided D-1. Decision: the row requires one thread and the test compares two runs.
- A-3: A budget is a cap, not a target. Status: decided D-2. Decision: `epochs` is the run length and a budget below it refuses before training.
- A-4: The weights store needs no quota in the first slice. Status: decided D-3. Decision: the host disk bounds it and a quota row waits for a measured need.

## Gap sweep

- crud: CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001
- consumers: CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002
- config: CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001
- docs: n/a: the tool descriptions and the quickstart are the documentation
- observability: n/a: the SDK traces each tool call and the result names the digests
- security-privacy: CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002
- performance: CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001
- deploy: n/a: the connector image already carries the training extra
- non-goals: n/a: proofs, the choice of network, quantization and device measurement belong to other owners

## Contradictions

- same-repo: none found; `CONN-DATA-SCIENCE-MCP-R001` keeps compute in the engine and this training is the existing delegated family
- cross-repo-index: none found with the id index
- constitution: none found
- ecosystem-boundaries: none found; the connector holds no choice and no proof

## Alternatives

- Hold the held-out split at random. Rejected: a file-order split is reproducible without a second seed.
- Return accuracy as a float. Rejected: the engine compares integers in parts per million.

## Review

- Author: the spec 3.3.7 owner-row lane
- Reviewer: an independent adversarial reviewer, a fresh agent that saw only the spec files (run 2026-12-18)
- R-1: The held-out split was undefined for sample counts not divisible by 5. Closed by: CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001
- R-2: A malformed dataset had no refusal code. Closed by: CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001
- R-3: A budget overrun could return a partial result. Closed by: CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001
- R-4: Determinism named no optimizer, batch size or float text form. Closed by: CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001
- R-5: A reader could see a partial weights file. Closed by: CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R001
- R-6: A crafted weights reference could escape the store, and stored weights were not re-verified. Closed by: CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R002
- R-7: Store quota and retention are not bounded. Closed by: decided D-3 (the store is bounded by the host disk and the owner prunes it; a quota row waits for a measured need).
