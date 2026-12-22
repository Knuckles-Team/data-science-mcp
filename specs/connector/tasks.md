# CONN-DATA-SCIENCE-MCP — Implementation tasks

Governing spec: [spec.md](spec.md). Design: [plan.md](plan.md). Rows: [requirements.md](requirements.md).

Each task line reads `- [ ] T001 [P] [US1] <ID>-R012.4 description`. Order is producer first.

- [x] T001 [US1] CONN-DATA-SCIENCE-MCP-R001 Signed engine compute connection.
- [x] T002 [US1] CONN-DATA-SCIENCE-MCP-R002 Engine audience from the deployment.
- [ ] T003 [US1] CONN-DATA-SCIENCE-MCP-R003 Served tool uploads teacher scores.
- [x] T004 [US1] CONN-DATA-SCIENCE-MCP-R004 Serve the scion-sdk 0.16 line: move the pin, relock, and bind the test.
- [ ] T005 [US2] CONN-DATA-SCIENCE-MCP-R010 One `forecast` tool runs interchangeable models behind one contract.
- [ ] T006 [US2] CONN-DATA-SCIENCE-MCP-R011 A rolling-origin backtest has no look-ahead.
- [ ] T007 [US2] CONN-DATA-SCIENCE-MCP-R012 Weights load only by pinned digest and carry their licence.
- [ ] T008 [US2] CONN-DATA-SCIENCE-MCP-R013 The engine chooses the model, and the connector falls back to seasonal naive.
- [ ] T009 [US2] CONN-DATA-SCIENCE-MCP-R014 A tool stores results as forecast records through the engine.
- [x] T010 [US1] CONN-DATA-SCIENCE-MCP-R015 Declare the effect of every tool. Bound: `tests/test_effects.py`.
- [x] T011 [US1] CONN-DATA-SCIENCE-MCP-R016 Confine every tool path to the data root. Bound: `tests/test_data_root_paths.py`.
- [x] T012 [US1] CONN-DATA-SCIENCE-MCP-R017 Build the connector on first access so the sandbox loads no tool module. Bound: `tests/test_sandbox_startup.py`.
- [ ] T013 [US1] CONN-DATA-SCIENCE-MCP-R018 Start the limits at readiness.
  - Files: `data_science_mcp/kernels/_worker.py`, `data_science_mcp/kernels/_runner.py`, new: `tests/kernels/test_verifier_deadlines.py`.
  - Outcome: The test must delay the start, hang in the load, hang in a call, never report, and forge a report.
  - Refusal triggers: n/a: the row states no refusal.
  - Accept: `pytest tests/kernels/test_verifier_deadlines.py::test_a_slow_start_does_not_count_against_the_kernel -q`.
