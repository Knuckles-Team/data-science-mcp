#!/usr/bin/python
"""Filesystem boundary for MCP-triggered data-science operations.

Every file path a tool takes is resolved here, and only here, before anything
opens it (CONN-DATA-SCIENCE-MCP-R016). A refusal is a :class:`DataPathError`;
its message names the rule, never the path the value resolved to.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path, PureWindowsPath
from typing import Any

from fastmcp.exceptions import ToolError
from scion_sdk import paths

_BUILTIN_DATASETS = {
    "breast_cancer",
    "california",
    "diabetes",
    "digits",
    "iris",
    "wine",
}


_REPOSITORY_ID = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?"
)


class DataPathError(ToolError, ValueError):
    """A file path a tool call may not use."""

    code = "DATA_PATH_REFUSED"

    def __init__(self, reason: str) -> None:
        super().__init__(f"{self.code}: {reason}")


def data_root() -> Path:
    """Return the sole root available to MCP-triggered file reads and writes."""
    configured = os.environ.get("DATA_SCIENCE_DATA_ROOT")
    if configured and (
        len(configured) > 4096 or any(char in configured for char in "\x00\r\n")
    ):
        raise DataPathError("Configured data root is invalid") from None
    try:
        root = (
            Path(configured).expanduser()
            if configured
            else paths.data_dir() / "data-science-mcp"
        )
        return root.resolve()
    except (OSError, RuntimeError):
        raise DataPathError("Configured data root is invalid") from None


def resolve_data_path(value: str, *, must_exist: bool = False) -> Path:
    """Resolve ``value`` beneath :func:`data_root`, rejecting traversal/symlinks."""
    raw = str(value or "").strip()
    if not raw or len(raw) > 4096 or "\x00" in raw or "\r" in raw or "\n" in raw:
        raise DataPathError("Invalid data path") from None
    if PureWindowsPath(raw).is_absolute() and not Path(raw).is_absolute():
        raise DataPathError("Data path uses a foreign absolute path") from None

    try:
        root = data_root()
        root.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError):
        raise DataPathError("Configured data root is unavailable") from None
    try:
        candidate = Path(raw).expanduser()
    except (OSError, RuntimeError):
        raise DataPathError("Invalid data path") from None
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        lexical = Path(os.path.abspath(candidate))
        relative = lexical.relative_to(root)
    except (OSError, ValueError):
        raise DataPathError("Data path escapes DATA_SCIENCE_DATA_ROOT") from None
    current = root
    for component in relative.parts:
        current /= component
        if current.is_symlink():
            raise DataPathError("Data paths must not traverse symbolic links") from None
    try:
        resolved = candidate.resolve(strict=must_exist)
        resolved.relative_to(root)
    except (OSError, ValueError):
        raise DataPathError("Data path escapes DATA_SCIENCE_DATA_ROOT") from None
    if resolved == root:
        raise DataPathError("Data path must name a file") from None
    return resolved


def authorized_dataset_source(name: str) -> str | None:
    """Resolve an MCP CSV input; built-in and unknown logical names need no path."""
    if name.lower() in _BUILTIN_DATASETS or not name.lower().endswith(".csv"):
        return None
    return str(resolve_data_path(name, must_exist=True))


def _refuse_links_below(directory: Path) -> None:
    for parent, folders, files in os.walk(directory):
        if any(Path(parent, entry).is_symlink() for entry in folders + files):
            raise DataPathError("Data directories must not hold symbolic links")


def resolve_data_directory(value: str, *, must_exist: bool = False) -> str:
    """Resolve a directory a tool reads from or writes into."""
    resolved = resolve_data_path(value, must_exist=must_exist)
    if resolved.exists() and not resolved.is_dir():
        raise DataPathError("Data path must name a directory")
    _refuse_links_below(resolved)
    return str(resolved)


def resolve_model_reference(value: str) -> str:
    """A Hub repository ID unchanged, or a local model or dataset under the root.

    A value that is written as a path, or that exists as a file, is a local
    reference. A library that receives it would read it from disk, so it must
    be under the root.
    """
    raw = str(value or "").strip()
    if not raw or len(raw) > 4096 or any(char in raw for char in "\x00\r\n"):
        raise DataPathError("Invalid data path")
    path = Path(raw)
    written_as_path = path.is_absolute() or raw.startswith((".", "~"))
    if written_as_path or path.exists() or (data_root() / path).exists():
        resolved = resolve_data_path(raw, must_exist=True)
        if resolved.is_dir():
            _refuse_links_below(resolved)
        return str(resolved)
    if not _REPOSITORY_ID.fullmatch(raw):
        raise DataPathError("Not a repository ID or a path under the data root")
    return raw


#: The trainer options that name something on disk, and how each is resolved.
PATH_OPTIONS: dict[str, Callable[[str], str]] = {
    "base_model": resolve_model_reference,
    "output_dir": resolve_data_directory,
    "resume_from": lambda value: resolve_data_directory(value, must_exist=True),
}


def confine_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """``options`` with every :data:`PATH_OPTIONS` value resolved."""
    confined = dict(options)
    for key, resolve in PATH_OPTIONS.items():
        value = confined.get(key)
        if value is None or value == "":
            continue
        if not isinstance(value, str):
            raise DataPathError("A path option must be a string")
        confined[key] = resolve(value)
    return confined


__all__ = [
    "PATH_OPTIONS",
    "DataPathError",
    "authorized_dataset_source",
    "confine_options",
    "data_root",
    "resolve_data_directory",
    "resolve_data_path",
    "resolve_model_reference",
]
