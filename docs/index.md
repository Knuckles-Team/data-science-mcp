# Python

Reads your Python data science workspace to build training datasets, fit and cross-validate models, and price derivatives and market-making strategies.

**Ask your agent**

- Which training runs finished successfully this week?
- How many rows are in this dataset?
- Which model scores best on the validation set?

**Use it through Arbora.** Connect your assistant once with `arbora plugin install --harness <your harness>`,
then ask in plain words, or look for its tools with `find(intent="Python tools")`. [How to use Arbora](/use/).

**Install it on its own**

```
pip install data-science-mcp
```

**What needs your approval.** Anything that changes data asks first, for example `build_training_dataset`, `compose_reward`, `curate_corpus`, `decontaminate_corpus`.

## Overview

`data-science-mcp` exposes typed, deterministic MCP tools for the full model
lifecycle — load datasets, fit and cross-validate estimators, rank models on a
Pareto frontier, generate interpretability suites, and fine-tune open-weight models
with SFT / DPO / GRPO. It provides:

- **`MLEngine`** — a stateful façade over the `medulla` Rust compute engine
  (`fit`, `predict`, `evaluate`, `cross_validate`, `load_dataset`, `split_dataset`).
  All ML compute runs in the engine over its MessagePack/UDS protocol; there is no
  scikit-learn compute path.
- **Action-routed MCP tools** across five domains — model training, model evolution,
  interpretability, data management, and quantitative finance — each independently
  togglable to control LLM context.
- **An in-house training substrate** (Wave C): a deterministic SFT/DPO/GRPO corpus and
  reward engine plus torch/PEFT gradient trainers, CPU-smoke-tested on a toy model.
- **A bundled Pydantic-AI A2A agent** that wraps the tool surface for the Agent
  Control Protocol and the Agent Web UI.

## Explore the documentation

<div class="grid cards" markdown>

- :material-rocket-start: **[Installation](installation.md)** — pip, source, extras, and the prebuilt Docker image.
- :material-server-network: **[Deployment](deployment.md)** — run the MCP server and A2A agent, Docker Compose, Caddy + Technitium.
- :material-console: **[Usage](usage.md)** — the MCP tools, the `MLEngine` Python API, and the CLI.
- :material-sitemap: **[Overview](overview.md)** — ecosystem role, enterprise readiness, and the concept registry.
- :material-school: **[Model Training](training.md)** — the SFT/DPO/GRPO corpus, reward engine, and gradient trainers.
- :material-tag-multiple: **[Concepts](concepts.md)** — the `CONCEPT:DSCI-*` registry.

</div>

## Quick start

```bash
pip install "data-science-mcp[all]"
data-science-mcp                 # stdio MCP server (default transport)
```

Run it as a network server:

```bash
data-science-mcp --transport streamable-http --host 0.0.0.0 --port 8000
```

See **[Installation](installation.md)** and **[Deployment](deployment.md)** for the
full matrix (PyPI extras, Docker image, all transports, the A2A agent, reverse proxy,
DNS).
