"""The named result of each read that serves a JSON document (R015).

Each tool returns one of these objects. The text content is the same JSON
document as before; the structured content now names its fields.
"""

from __future__ import annotations

from typing import Any

from typing_extensions import TypedDict


class TrainingDataset(TypedDict, total=False):
    kind: str
    count: int
    records: Any
    error: str


class Reward(TypedDict, total=False):
    reward: float
    error: str


class DedupedCorpus(TypedDict, total=False):
    kept: list[Any]
    removed: dict[str, int]
    n_in: int
    n_out: int
    error: str


class DecontaminatedCorpus(TypedDict, total=False):
    kept: list[Any]
    n_removed: int
    n_in: int
    n_out: int
    error: str


class DeepModelRun(TypedDict, total=False):
    algo: str
    available: bool
    result: dict[str, Any]
    error: str


__all__ = [
    "DecontaminatedCorpus",
    "DedupedCorpus",
    "DeepModelRun",
    "Reward",
    "TrainingDataset",
]
