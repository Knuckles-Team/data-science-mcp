# Seam: capability class for a built-in agent

Provider: arbora ARBORA-BUILTIN-R081
Consumer: data-science-mcp CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING-R006

## Wire shape

The declaration of the connector lists the class `ml_training` with its sensitivity. Arbora reads the class when the connector is admitted. The declaration names no agent and no tool of another connector.

## Refusal codes

None. While the class has no provider, arbora does not offer the agent and names the class.

## Authoritative types

The table of capability classes in arbora owns the names. The connector holds only the name that it declares.

## Test vectors

`tests/test_capability_declaration.py` (planned).
