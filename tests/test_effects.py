"""Every served tool declares its effect (CONN-DATA-SCIENCE-MCP-R015).

The destructive table names every tool that is not a read; all others must be
served read-only, and the total is pinned so a new tool cannot ship without a
decision.
"""

from __future__ import annotations

import pytest
from fastmcp import Client
from mcp.shared.exceptions import MCPError
from scion_sdk.connector import build_server
from scion_sdk.mcp.destructive import is_declared_destructive
from scion_sdk.mcp.tool_surface import registered_tools

pytestmark = pytest.mark.spec("CONN-DATA-SCIENCE-MCP-R015")

SERVED_TOOLS = 71

DESTRUCTIVE_TOOLS = frozenset(
    {
        "curate_corpus",
        "dataset_lineage",
        "evolve_model_class",
        "fit_model",
        "grade_response",
        "load_dataset",
        "merge_adapters_ties",
        "prepare_pretrain_data",
        "pretrain_model",
        "run_interpretability_suite",
        "train_dpo",
        "train_grpo",
        "train_ppo",
        "train_reward",
        "train_sft",
        "train_tokenizer",
        "upload_teacher_scores",
    }
)

#: Reads that serve a JSON document, with fields of their named result.
NAMED_READS = {
    "build_training_dataset": {"kind", "count", "records"},
    "compose_reward": {"reward"},
    "decontaminate_corpus": {"kept", "n_removed", "n_in", "n_out"},
    "dedup_corpus": {"kept", "removed", "n_in", "n_out"},
    "deep_train_predict": {"algo", "available", "result"},
}


@pytest.fixture(scope="module")
def server():
    _args, mcp = build_server("data_science_mcp", command_args=[])
    return mcp


def test_every_served_tool_has_its_declared_effect(server):
    served = registered_tools(server)

    assert len(served) == SERVED_TOOLS
    assert set(served) >= DESTRUCTIVE_TOOLS
    for name, tool in served.items():
        changes = name in DESTRUCTIVE_TOOLS
        assert tool.annotations.destructive_hint is changes, name
        assert tool.annotations.read_only_hint is not changes, name
        if changes:
            assert is_declared_destructive(tool.fn), name


@pytest.mark.parametrize("name", sorted(DESTRUCTIVE_TOOLS))
@pytest.mark.asyncio
async def test_a_destructive_tool_needs_an_approval(server, name):
    # The upload also needs an acting user, which the server asks for first.
    refusal = (
        "actor_required" if name == "upload_teacher_scores" else "approval_required"
    )
    async with Client(server) as client:
        with pytest.raises(MCPError, match=refusal):
            await client.call_tool(name, {})


@pytest.mark.parametrize("name", sorted(NAMED_READS))
def test_a_document_read_serves_named_fields(server, name):
    schema = registered_tools(server)[name].output_schema

    assert set(schema["properties"]) == NAMED_READS[name] | {"error"}


@pytest.mark.asyncio
async def test_a_document_read_answers_without_an_approval(server):
    async with Client(server) as client:
        result = await client.call_tool(
            "compose_reward",
            {"components_json": '{"a": 1.0}', "weights_json": '{"a": 2.0}'},
        )

    assert result.structured_content == {"reward": 2.0}
