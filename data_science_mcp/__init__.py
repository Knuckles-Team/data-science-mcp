#!/usr/bin/env python
"""Data science connector.

``connector`` is built on first access. The kernel sandbox starts an
interpreter per role that imports only ``data_science_mcp.kernels``, and each
start is inside a time limit, so importing the package must load no tool module.
"""

from typing import Any


def _build_connector() -> Any:
    from scion_sdk.connector import Connector

    from data_science_mcp.mcp.mcp_data_engine import register_data_engine_tools
    from data_science_mcp.mcp.mcp_deep_delegate import register_deep_delegate_tools
    from data_science_mcp.mcp.mcp_quant import register_quant_tools
    from data_science_mcp.mcp.mcp_trainers import (
        register_distilled_score_tools,
        register_trainer_tools,
    )
    from data_science_mcp.mcp.mcp_training_data import register_training_data_tools
    from data_science_mcp.mcp_server import (
        register_data_management_tools,
        register_interpretability_tools,
        register_model_evolution_tools,
        register_model_training_tools,
    )

    return Connector(
        tool_registry=(
            ("model-training", "MODEL_TRAININGTOOL", register_model_training_tools),
            ("training-data", "MODEL_TRAININGTOOL", register_training_data_tools),
            ("trainer", "MODEL_TRAININGTOOL", register_trainer_tools),
            ("distilled-scores", "MODEL_TRAININGTOOL", register_distilled_score_tools),
            ("deep-delegate", "MODEL_TRAININGTOOL", register_deep_delegate_tools),
            ("model-evolution", "MODEL_EVOLUTIONTOOL", register_model_evolution_tools),
            (
                "interpretability",
                "INTERPRETABILITYTOOL",
                register_interpretability_tools,
            ),
            ("data-management", "DATA_MANAGEMENTTOOL", register_data_management_tools),
            ("data-engine", "DATA_ENGINETOOL", register_data_engine_tools),
            ("quant", "QUANTTOOL", register_quant_tools),
        ),
        instructions="Data Science MCP Server for model training, evaluation, and evolution. Integrates with scion-sdk IModelEvolver  for Agentic-iModels workflows.",
    )


def __getattr__(name: str) -> Any:
    if name != "connector":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    built = _build_connector()
    globals()[name] = built
    return built
