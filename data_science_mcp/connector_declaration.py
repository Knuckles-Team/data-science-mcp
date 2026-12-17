"""What Data Science provides to the core (SCION-CONNECTOR-CONTROL-R075.9).

Declared in typed code; the served ``connector://resources`` is derived from it.
"""

from __future__ import annotations

from scion_sdk.manifest.connector_declaration import (
    CapabilityClaim,
    ConnectorDeclaration,
)
from scion_sdk.manifest.connector_profile import (
    ConnectorProfile,
    ProfileExample,
    ProfilePurpose,
    ProfileSetting,
)

PROFILE = ConnectorProfile(
    sentence="Load datasets, train and evaluate machine-learning models, build training corpora, and run quantitative finance calculations.",
    asks=(
        "Load the iris dataset, fit a random forest on it and tell me the test score.",
        "Which of my fitted models ranks best, and which features drive its predictions?",
        "What fraction of my bankroll should I bet if my edge is 5 percent at even odds, using the Kelly rule?",
    ),
    example=ProfileExample(
        tool="load_dataset",
        arguments={"name": "iris"},
        text="Loads the built-in iris sample dataset and returns its shape and columns; nothing is written.",
    ),
    purposes=(
        ProfilePurpose(
            purpose="Datasets",
            can_do="Load a sample dataset or a CSV file, describe it and split it into train, test and validation sets.",
            tools=("load_dataset", "describe_dataset", "split_dataset"),
        ),
        ProfilePurpose(
            purpose="Models",
            can_do="Fit a model, predict, evaluate it, cross-validate, rank fitted models and run a delegated deep model.",
            tools=(
                "fit_model",
                "predict",
                "evaluate_model",
                "cross_validate",
                "rank_models",
                "deep_train_predict",
            ),
        ),
        ProfilePurpose(
            purpose="Model search",
            can_do="Submit a model to the evolutionary frontier and read the current Pareto frontier of model classes.",
            tools=("evolve_model_class", "get_pareto_frontier"),
        ),
        ProfilePurpose(
            purpose="Interpretability checks",
            can_do="Generate an interpretability test suite for a model, grade answers against reference answers and run the whole audit.",
            tools=(
                "generate_interpretability_tests",
                "interpretability_reference",
                "grade_response",
                "run_interpretability_suite",
            ),
        ),
        ProfilePurpose(
            purpose="Training data",
            can_do="Build, deduplicate, decontaminate and curate training corpora, tokenize them for pretraining and record their lineage.",
            tools=(
                "build_training_dataset",
                "dedup_corpus",
                "decontaminate_corpus",
                "curate_corpus",
                "prepare_pretrain_data",
                "dataset_lineage",
                "upload_teacher_scores",
            ),
        ),
        ProfilePurpose(
            purpose="Language-model training",
            can_do="Pretrain a language model, fine-tune it with SFT, DPO, GRPO or PPO, train reward models and tokenizers, merge adapters and list past runs.",
            tools=(
                "train_*",
                "pretrain_model",
                "merge_adapters_ties",
                "compose_reward",
                "list_training_runs",
            ),
        ),
        ProfilePurpose(
            purpose="Market making",
            can_do="Compute quotes, spreads and expected profit for market-making strategies.",
            tools=("quant_market_making_*",),
        ),
        ProfilePurpose(
            purpose="Order flow",
            can_do="Compute microprice, order-flow imbalance, toxicity, self-excitation and realized volatility from tick data.",
            tools=("quant_microstructure_*",),
        ),
        ProfilePurpose(
            purpose="Position sizing",
            can_do="Work out bet sizes with Kelly variants and credible intervals.",
            tools=("quant_sizing_*",),
        ),
        ProfilePurpose(
            purpose="Backtest validation",
            can_do="Test a backtest for overfitting and compare forecasts with purged cross-validation, deflated Sharpe, Diebold-Mariano and Brier scores.",
            tools=("quant_validation_*",),
        ),
        ProfilePurpose(
            purpose="Statistical arbitrage",
            can_do="Run Kalman filters, Ornstein-Uhlenbeck fits, stationarity tests and Markov transition estimates.",
            tools=("quant_statespace_*",),
        ),
        ProfilePurpose(
            purpose="Signal combination",
            can_do="Combine alpha signals and measure information ratio, breadth, order-book imbalance and spread reversion.",
            tools=("quant_signals_*",),
        ),
        ProfilePurpose(
            purpose="Derivatives",
            can_do="Calibrate a SABR volatility model, then read its smile and implied volatility.",
            tools=("quant_derivatives_*",),
        ),
        ProfilePurpose(
            purpose="Forensic accounting",
            can_do="Score two years of company accounts for signs of manipulation.",
            tools=("quant_forensic",),
        ),
    ),
    settings=(
        ProfileSetting(
            name="DATA_SCIENCE_DATA_ROOT",
            required=False,
            meaning="The only folder the tools may read datasets from and write results to.",
            example="/path/to/data",
        ),
        ProfileSetting(
            name="INFERENCE_BASE_URL",
            required=False,
            meaning="Address of an OpenAI-compatible inference server used when training steps need generated text.",
            example="https://inference.example.com/v1",
        ),
        ProfileSetting(
            name="INFERENCE_API_KEY",
            required=False,
            meaning="Key for that inference server.",
            example="your-api-key",
        ),
    ),
)

DECLARATION = ConnectorDeclaration(
    profile=PROFILE,
    title="Data Science",
    capabilities=(
        CapabilityClaim(id="mining.deep_train_predict", tool="deep_train_predict"),
    ),
)
