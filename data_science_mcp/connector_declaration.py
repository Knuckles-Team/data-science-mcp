"""What Data Science provides to the core (SCION-CONNECTOR-CONTROL-R075.9).

Declared in typed code; the served ``connector://resources`` is derived from it.
"""

from __future__ import annotations

from scion_sdk.manifest.connector_declaration import (
    CapabilityClaim,
    ConnectorDeclaration,
)

DECLARATION = ConnectorDeclaration(
    title="Data Science",
    capabilities=(
        CapabilityClaim(id="mining.deep_train_predict", tool="deep_train_predict"),
    ),
)
