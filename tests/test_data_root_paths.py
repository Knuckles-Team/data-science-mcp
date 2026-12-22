"""Every file path a tool takes is confined (CONN-DATA-SCIENCE-MCP-R016)."""

from __future__ import annotations

import ast
import dataclasses
import json
from pathlib import Path

import pytest
from fastmcp import Client
from scion_sdk.connector import build_server
from scion_sdk.mcp.call_context import APPROVAL_META_KEY
from scion_sdk.mcp.tool_surface import registered_tools

from data_science_mcp import path_policy
from data_science_mcp.trainers import TrainConfig

pytestmark = pytest.mark.spec("CONN-DATA-SCIENCE-MCP-R016")

APPROVED = {APPROVAL_META_KEY: "approval-under-test"}

TRAINERS = (
    "train_sft",
    "train_dpo",
    "train_grpo",
    "train_reward",
    "train_ppo",
    "pretrain_model",
)

#: Every ``tool:parameter`` whose value can name something on disk.
PATH_PARAMETERS = frozenset(
    {
        "cross_validate:dataset_name",
        "fit_model:dataset_name",
        "load_dataset:name",
        "prepare_pretrain_data:corpus_spec_json",
        "prepare_pretrain_data:options_json",
        "prepare_pretrain_data:out_path",
        "train_tokenizer:options_json",
    }
    | {f"{tool}:options_json" for tool in TRAINERS}
)

#: String parameters that are data or in-memory keys and reach no file.
DATA_PARAMETERS = {
    "build_training_dataset": "kind items_json options_json",
    "compose_reward": "components_json weights_json conditions_json",
    "cross_validate": "model_class hyperparameters_json",
    "curate_corpus": "records_json eval_texts_json options_json",
    "dataset_lineage": "name version options_json",
    "decontaminate_corpus": "records_json eval_texts_json options_json",
    "dedup_corpus": "records_json options_json",
    "deep_train_predict": "algo x_json y_json values_json x_predict_json params_json",
    "describe_dataset": "name",
    "evaluate_model": "model_id dataset_name split",
    "evolve_model_class": "model_class",
    "fit_model": "model_class hyperparameters_json",
    "generate_interpretability_tests": "model_id",
    "grade_response": "test_id response expected",
    "interpretability_reference": "model_id",
    "list_training_runs": "dataset_version",
    "load_dataset": "target_column",
    "merge_adapters_ties": "base_json task_vectors_json options_json",
    "predict": "model_id inputs_json",
    "pretrain_model": "dataset_json",
    "quant_derivatives_calibrate": "strikes_json market_vols_json",
    "quant_derivatives_smile": "strikes_json",
    "quant_forensic": "this_year_json prior_year_json",
    "quant_microstructure_hardiman_bouchaud": "times_json",
    "quant_microstructure_hawkes_mle": "times_json",
    "quant_microstructure_microprice_series": "bid_px_json bid_sz_json ask_px_json ask_sz_json",
    "quant_microstructure_ofi_series": "ts_json bid_px_json bid_sz_json ask_px_json ask_sz_json",
    "quant_microstructure_queue_imbalance": "bid_q_json ask_q_json bid_rate_json ask_rate_json",
    "quant_microstructure_realized_vol_tick": "mid_json",
    "quant_microstructure_vpin_pm": "buy_vol_json sell_vol_json p_mean_json",
    "quant_signals_alpha_combination": "returns_matrix_json",
    "quant_signals_convergence_gate": "strengths_json",
    "quant_signals_effective_independent_n": "returns_matrix_json",
    "quant_signals_order_book_imbalance": "v_bid_json v_ask_json",
    "quant_signals_spread_reversion": "bid_px_json ask_px_json",
    "quant_sizing_empirical_kelly": "historical_returns_json",
    "quant_statespace_adf_test": "series_json",
    "quant_statespace_kalman_beta": "market_returns_json asset_returns_json",
    "quant_statespace_kalman_filter": "observations_json",
    "quant_statespace_kalman_volatility": "returns_json",
    "quant_statespace_markov_transition": "states_json",
    "quant_statespace_ou_calibrate": "spread_json",
    "quant_validation_brier_score": "forecasts_json outcomes_json",
    "quant_validation_deflated_sharpe": "sr_returns_json",
    "quant_validation_diebold_mariano": "losses_a_json losses_b_json",
    "quant_validation_probability_backtest_overfit": "insample_json oos_json",
    "run_interpretability_suite": "model_id answers_json",
    "split_dataset": "name",
    "train_dpo": "dataset_json",
    "train_grpo": "dataset_json",
    "train_ppo": "dataset_json",
    "train_reward": "dataset_json",
    "train_sft": "dataset_json",
    "train_tokenizer": "corpus_json",
    "upload_teacher_scores": "scorer_id",
}

#: Trainer settings held as text that name nothing on disk.
TEXT_SETTINGS = frozenset(
    {
        "model_revision",
        "device",
        "reward_source",
        "precision",
        "lr_scheduler",
        "attn_impl",
        "distributed",
        "tracker",
        "run_name",
        "dataset_version",
        "parent_run",
    }
)

ESCAPES = ("absolute", "parent", "link")


@pytest.fixture(scope="module")
def server():
    _args, mcp = build_server("data_science_mcp", command_args=[])
    return mcp


@pytest.fixture
def outside(tmp_path, monkeypatch) -> Path:
    """A data root, and a directory beside it that no tool may reach."""
    root = tmp_path / "root"
    beyond = tmp_path / "beyond"
    root.mkdir()
    beyond.mkdir()
    (beyond / "secret.csv").write_text("x,y\n1,2\n2,3\n")
    (beyond / "secret.jsonl").write_text('{"text": "x"}\n')
    (root / "linked").symlink_to(beyond)
    monkeypatch.setenv("DATA_SCIENCE_DATA_ROOT", str(root))
    return beyond


def _escape(kind: str, outside: Path, name: str) -> str:
    return {
        "absolute": str(outside / name),
        "parent": f"../beyond/{name}",
        "link": f"linked/{name}",
    }[kind]


async def _refused(server, tool: str, arguments: dict, outside: Path) -> None:
    async with Client(server) as client:
        result = await client.call_tool(
            tool, arguments, meta=APPROVED, raise_on_error=False
        )
    text = " ".join(getattr(part, "text", "") for part in result.content)
    assert result.is_error, text
    assert path_policy.DataPathError.code in text
    assert str(outside) not in text


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ESCAPES)
@pytest.mark.parametrize(
    ("tool", "parameter", "extra"),
    [
        ("load_dataset", "name", {}),
        ("fit_model", "dataset_name", {"model_class": "Ridge"}),
        ("cross_validate", "dataset_name", {"model_class": "Ridge"}),
    ],
)
async def test_a_dataset_path_is_confined(
    server, outside, tool, parameter, extra, kind
):
    value = _escape(kind, outside, "secret.csv")

    await _refused(server, tool, {**extra, parameter: value}, outside)


def _prepare(out_path="tokens.npy", spec=None, tokenizer="org/model") -> dict:
    options = {"execute": True, "limit": 1, "tokenizer": tokenizer}
    return {
        "corpus_spec_json": json.dumps(["text"] if spec is None else spec),
        "out_path": out_path,
        "options_json": json.dumps(options),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ESCAPES)
async def test_the_pretrain_data_paths_are_confined(server, outside, kind):
    output = _escape(kind, outside, "tokens.npy")
    corpus = _escape(kind, outside, "secret.jsonl")
    model = _escape(kind, outside, "")

    for arguments in (
        _prepare(out_path=output),
        _prepare(spec=corpus),
        _prepare(tokenizer=model),
    ):
        await _refused(server, "prepare_pretrain_data", arguments, outside)
    assert not (outside / "tokens.npy").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ESCAPES)
@pytest.mark.parametrize("option", sorted(path_policy.PATH_OPTIONS))
@pytest.mark.parametrize("tool", TRAINERS)
async def test_a_trainer_path_option_is_confined(server, outside, tool, option, kind):
    options = json.dumps({option: _escape(kind, outside, "")})

    await _refused(server, tool, {"options_json": options}, outside)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ESCAPES)
async def test_the_tokenizer_output_is_confined(server, outside, kind):
    options = json.dumps({"output_dir": _escape(kind, outside, "tokenizer")})

    await _refused(server, "train_tokenizer", {"options_json": options}, outside)
    assert not (outside / "tokenizer").exists()


def test_a_link_inside_a_model_directory_is_refused(outside):
    checkpoint = path_policy.data_root() / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model_state.pt").symlink_to(outside / "secret.csv")

    with pytest.raises(path_policy.DataPathError):
        path_policy.confine_options({"resume_from": "checkpoint"})


def test_a_relative_data_root_is_resolved_before_the_check(outside, monkeypatch):
    monkeypatch.chdir(outside.parent)
    monkeypatch.setenv("DATA_SCIENCE_DATA_ROOT", "root")

    assert path_policy.resolve_data_path("a.csv") == outside.parent / "root" / "a.csv"
    with pytest.raises(path_policy.DataPathError):
        path_policy.resolve_data_path("../beyond/secret.csv")


def test_a_file_in_the_working_directory_is_not_taken_as_a_repository(
    outside, monkeypatch
):
    monkeypatch.chdir(outside)

    with pytest.raises(path_policy.DataPathError):
        path_policy.resolve_model_reference("secret.csv")
    assert path_policy.resolve_model_reference("org/model") == "org/model"


def test_every_text_parameter_is_classified(server):
    """A new string parameter fails here until it is confined or listed."""
    served = set()
    for name, tool in registered_tools(server).items():
        for parameter, schema in tool.parameters.get("properties", {}).items():
            kinds = {schema.get("type")}
            kinds |= {branch.get("type") for branch in schema.get("anyOf", [])}
            if "string" in kinds:
                served.add(f"{name}:{parameter}")
    data = {
        f"{tool}:{parameter}"
        for tool, parameters in DATA_PARAMETERS.items()
        for parameter in parameters.split()
    }

    assert not data & PATH_PARAMETERS
    assert served == data | PATH_PARAMETERS


def test_every_text_trainer_setting_is_classified():
    """A new string setting of the trainers fails here until it is classified."""
    text = {f.name for f in dataclasses.fields(TrainConfig) if "str" in str(f.type)}

    assert text == TEXT_SETTINGS | set(path_policy.PATH_OPTIONS)


def test_tool_modules_touch_files_only_through_the_loader():
    package = Path(path_policy.__file__).parent
    modules = [package / "mcp_server.py", *sorted((package / "mcp").glob("*.py"))]
    found = []
    for module in modules:
        for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "id", getattr(node.func, "attr", ""))
                if name in {"open", "expanduser", "Path"}:
                    found.append(f"{module.name}:{node.lineno}:{name}")

    assert found == []
