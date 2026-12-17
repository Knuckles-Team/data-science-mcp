# Data Science

[Pages](https://knuckles-team.github.io/data-science-mcp/) | [Canopy](https://knuckles-team.github.io/architecture/#repo=data-science-mcp) | [Organization](https://knuckles-team.github.io/)

[![PyPI](https://img.shields.io/pypi/v/data-science-mcp)](https://pypi.org/project/data-science-mcp/) [![License](https://img.shields.io/pypi/l/data-science-mcp)](LICENSE) [![CI](https://github.com/Knuckles-Team/data-science-mcp/actions/workflows/connector.yml/badge.svg)](https://github.com/Knuckles-Team/data-science-mcp/actions/workflows/connector.yml)

Load datasets, train and evaluate machine-learning models, build training corpora, and run quantitative finance calculations.

## What you can ask

- Load the iris dataset, fit a random forest on it and tell me the test score.
- Which of my fitted models ranks best, and which features drive its predictions?
- What fraction of my bankroll should I bet if my edge is 5 percent at even odds, using the Kelly rule?

## Use it through Arbora

```bash
arbora plugin install --harness <harness>
```

`<harness>` is one of `claude-code`, `opencode`, `codex`, `grok`. Then ask your harness to find the tools: `find(intent="Data Science tools")`. Arbora serves this connector as the fleet server `data-science-mcp`.

If `find` does not list the tools, the connector is not enabled in your Arbora yet. Ask the operator of your Arbora to enable `data-science-mcp`, or start it yourself as below.

Without Arbora, install the package and start the server yourself:

```bash
pip install data-science-mcp
data-science-mcp --transport stdio
```

## Example

Loads the built-in iris sample dataset and returns its shape and columns; nothing is written.

```python
act(
    op="fleet.call",
    params={
        "server": "data-science-mcp",
        "tool": "load_dataset",
        "arguments": {"name": "iris"},
    },
)
```

## Tools by purpose

71 tools; 53 only read and change nothing. The last column names every tool that changes or removes data.

| Purpose | What you can do | Tools that change or remove data |
|---|---|---|
| Datasets | Load a sample dataset or a CSV file, describe it and split it into train, test and validation sets. | `split_dataset` |
| Models | Fit a model, predict, evaluate it, cross-validate, rank fitted models and run a delegated deep model. | `deep_train_predict`, `fit_model` |
| Model search | Submit a model to the evolutionary frontier and read the current Pareto frontier of model classes. | `evolve_model_class` |
| Interpretability checks | Generate an interpretability test suite for a model, grade answers against reference answers and run the whole audit. | none |
| Training data | Build, deduplicate, decontaminate and curate training corpora, tokenize them for pretraining and record their lineage. | `build_training_dataset`, `curate_corpus`, `decontaminate_corpus`, `dedup_corpus`, `prepare_pretrain_data`, `upload_teacher_scores` |
| Language-model training | Pretrain a language model, fine-tune it with SFT, DPO, GRPO or PPO, train reward models and tokenizers, merge adapters and list past runs. | `merge_adapters_ties`, `pretrain_model`, `train_dpo`, `train_grpo`, `train_ppo`, `train_reward`, `train_sft`, `train_tokenizer` |
| Market making | Compute quotes, spreads and expected profit for market-making strategies. | none |
| Order flow | Compute microprice, order-flow imbalance, toxicity, self-excitation and realized volatility from tick data. | none |
| Position sizing | Work out bet sizes with Kelly variants and credible intervals. | none |
| Backtest validation | Test a backtest for overfitting and compare forecasts with purged cross-validation, deflated Sharpe, Diebold-Mariano and Brier scores. | none |
| Statistical arbitrage | Run Kalman filters, Ornstein-Uhlenbeck fits, stationarity tests and Markov transition estimates. | none |
| Signal combination | Combine alpha signals and measure information ratio, breadth, order-book imbalance and spread reversion. | none |
| Derivatives | Calibrate a SABR volatility model, then read its smile and implied volatility. | none |
| Forensic accounting | Score two years of company accounts for signs of manipulation. | none |

## Settings

| Setting | Required | What it does |
|---|---|---|
| `DATA_SCIENCE_DATA_ROOT` | no | The only folder the tools may read datasets from and write results to. |
| `INFERENCE_BASE_URL` | no | Address of an OpenAI-compatible inference server used when training steps need generated text. |
| `INFERENCE_API_KEY` | no | Key for that inference server. |

Transport, port, TLS profile and telemetry settings that every connector shares come from the SDK (`SCION_*` and `MCP_*`; see the scion-sdk documentation). Secrets are never written to logs.

## Development

```bash
scripts/bootstrap.sh
uv run pytest
```

Architecture and the full environment-variable reference are in [`docs/`](docs/).

## License

MIT. See [LICENSE](LICENSE).
