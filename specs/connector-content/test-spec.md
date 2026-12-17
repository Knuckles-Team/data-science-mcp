# CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT — Test specification

Governing spec: [spec.md](spec.md).

| Test ID | Requirement | Proving test | Expected observation |
|---|---|---|---|
| T-001 | `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R001` | `tests/test_default_content_surfaces.py`, `tests/test_ontology_one_schema.py` | The listings include the packaged skills, ontology and prompts. |
| T-002 | `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R003` | `tests/test_agent_rows.py` | The prompt `data-science-mcp-data-scientist` has exactly one row and the row names only tools the prompt holds. |
| T-003 | `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R004` | `tests/test_agent_rows.py` | The prompt `data-science-mcp-ml-engineer` has exactly one row and the row names only tools the prompt holds. |
| T-004 | `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R005` | `tests/test_agent_rows.py` | The prompt `data-science-mcp-operator` has exactly one row and the row names only tools the prompt holds. |
| T-005 | `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R006` | `tests/test_agent_rows.py` | The prompt `data-science-mcp-quant-analyst` has exactly one row and the row names only tools the prompt holds. |
| T-006 | `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R007` | `tests/test_connector_declaration.py::test_the_declaration_names_only_what_the_connector_serves` | Test: every named tool and parameter is served. |
| T-007 | `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R009` | `tests/test_prompt_approval.py::test_every_prompt_waits_for_approval_on_the_destructive_tools_it_names` | — builds the real server, asserts  every audited tool carries the destructive declaration, every prompt lists the destructive tools it names for approval and states what it changes, and a prompt that drops the approval is refused. |

## Row test entries

- `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R002`: `tests/test_surface_aggregator.py::test_the_served_surface_is_byte_identical` (planned): the served surface reads byte-identical through the declaration module alone and through the aggregator's reachable modules.
- `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R008`: `tests/test_tool_effects.py::test_every_served_tool_states_read_only_destructive_or_an_effect` — builds the real server and asserts every tool states its effect.

## Failure modes

| Row | Invalid input | Missing dependency | Concurrency or race | Partial failure | Retry and idempotency | Timeout or limit | Authz boundary | Upgrade, migration, rollback |
|---|---|---|---|---|---|---|---|---|
| `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R002` | `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R002` (a malformed aggregator re-export refuses at the reader, naming the module and the line). | `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R002` (the reader follows the aggregator's in-package imports; without the reachable modules it reads nothing rather than a partial surface). | n/a: the audit reads the package offline and holds no shared state. | n/a: the audit reads every reachable module in one run and reports all gaps at once. | n/a: the read is deterministic over the package content. | n/a: the read sets no limit and walks the package only. | n/a: the audit reads the package and holds no credentials. | n/a: the re-export is a module shape inside the package; a rollback restores the single-module declaration file. |
| `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R003` | n/a: the declaration is authored code | n/a: it needs only the SDK | n/a: read once at start | n/a: built whole | n/a: deterministic | n/a: bounded | n/a: it gates certification only | n/a: older SDKs never import the module |
| `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R009` | `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R009` (a prompt that drops the approval fails the proving test) | n/a: the row changes static prompt text and one declaration; it holds no runtime state | n/a: the declaration and the prompts are read together by the proving test | n/a: reading a declaration is repeatable | n/a: the row sets no limit | `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R009` (the destructive declaration is what the caller's approval rules read) | n/a: removing the row restores the prior declaration and prompt text |
| `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R009` | `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R009` (a served tool that states no effect fails the proving test) | n/a: the row declares a static table; it holds no runtime state | n/a: the row declares a static table; it holds no runtime state | n/a: the declaration and the served tools are read together by the proving test | n/a: reading a declaration is repeatable | n/a: the row sets no limit | `CONN-DATA-SCIENCE-MCP-CONNECTOR-CONTENT-R009` (the effect declaration is what the caller's approval rules read) | n/a: removing the row restores the prior declaration |
