"""CONN-DATA-SCIENCE-MCP-R003: the served tool uploads teacher scores."""

from __future__ import annotations

import sys
from typing import Any

import pytest
from scion_sdk.connector import build_server
from scion_sdk.mcp.actor_binding import ACTOR_REQUIRED_META

from data_science_mcp.mcp import mcp_trainers
from data_science_mcp.trainers import eval_hooks

sys.argv = ["mcp_server.py"]


class RecordingUploader:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int, list[Any]]] = []

    async def upload(
        self, scorer_id: str, scorer_revision: int, judgments: list[Any]
    ) -> int:
        self.calls.append((scorer_id, scorer_revision, list(judgments)))
        return 1


@pytest.fixture
def uploader(monkeypatch: pytest.MonkeyPatch) -> RecordingUploader:
    recorder = RecordingUploader()

    async def factory() -> RecordingUploader:
        return recorder

    monkeypatch.setattr(mcp_trainers, "uploader_factory", factory)
    return recorder


async def _tool() -> Any:
    _, mcp = build_server("data_science_mcp", command_args=[])
    return next(t for t in await mcp.list_tools() if t.name == "upload_teacher_scores")


DOCS = [
    {
        "document_id": "a",
        "input": "q",
        "output": "the cat sat",
        "context": {"expected": "cat"},
    },
    {
        "document_id": "b",
        "input": "q",
        "output": "nothing",
        "context": {"expected": "cat"},
    },
]


@pytest.mark.spec("CONN-DATA-SCIENCE-MCP-R003")
@pytest.mark.asyncio
async def test_tool_uploads_median_scores_with_bounds(
    uploader: RecordingUploader,
) -> None:
    tool = await _tool()
    assert tool.meta[ACTOR_REQUIRED_META] is True
    result = await tool.fn(scorer_id="grounded", scorer_revision=2, documents=DOCS)
    assert result["uploaded"] == 2 and result["samples"] == 3
    ((scorer_id, revision, judgments),) = uploader.calls
    assert (scorer_id, revision) == ("grounded", 2)
    assert [
        (j.document_id, j.score_q16, j.fidelity_lo_q16, j.fidelity_hi_q16)
        for j in judgments
    ] == [
        ("a", 65536, 65536, 65536),
        ("b", 0, 0, 0),
    ]


@pytest.mark.spec("CONN-DATA-SCIENCE-MCP-R003")
@pytest.mark.asyncio
async def test_unknown_scorer_is_refused_before_any_upload(
    uploader: RecordingUploader,
) -> None:
    tool = await _tool()
    with pytest.raises(ValueError, match="SCORER_UNKNOWN"):
        await tool.fn(scorer_id="nope", scorer_revision=1, documents=DOCS)
    assert uploader.calls == []


@pytest.mark.spec("CONN-DATA-SCIENCE-MCP-R003")
def test_median_and_bounds_over_varying_samples() -> None:
    scores = iter([0.2, 0.8, 0.5])

    def scorer(inp: str, out: str, ctx: Any) -> tuple[str, float, bool]:
        return "varying", next(scores), True

    median, lo, hi = eval_hooks.teacher_judgment(scorer, "", "", None, 3)
    assert (median, lo, hi) == (32768, round(0.2 * 65536), round(0.8 * 65536))


@pytest.mark.spec("CONN-DATA-SCIENCE-MCP-R003")
@pytest.mark.parametrize(
    "raw,expected", [(None, 3), (0, 1), (99, 9), ("5", 5), ("x", 3)]
)
def test_distill_samples_default_and_range(
    raw: Any, expected: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DISTILL_SAMPLES", raising=False)
    assert eval_hooks.distill_samples(raw) == expected
