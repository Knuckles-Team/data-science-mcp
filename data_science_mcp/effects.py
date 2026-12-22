"""What each served tool does to state (CONN-DATA-SCIENCE-MCP-R015).

A tool that registers or replaces a dataset or a model, records a grade or a
lineage node, writes a file, trains, or uploads is destructive: it is declared
with the SDK ``destructive_operation`` and served with :data:`DESTRUCTIVE`, so
a served call needs an approval. A tool that only computes an answer from what
it was given is served with :data:`READ_ONLY`.
"""

from __future__ import annotations

#: Annotations of a tool that changes nothing.
READ_ONLY = {"readOnlyHint": True, "destructiveHint": False}

#: Annotations of a tool that changes state; declare its function too.
DESTRUCTIVE = {"readOnlyHint": False, "destructiveHint": True}

__all__ = ["DESTRUCTIVE", "READ_ONLY"]
