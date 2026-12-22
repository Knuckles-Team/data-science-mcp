# CONN-DATA-SCIENCE-MCP-NETWORK-TRAINING — Quickstart

Train a small perceptron on a fixture data set and export it.

1. Stage a CSV fixture under `DATA_SCIENCE_DATA_ROOT`.
2. Run `pytest tests/test_network_training.py` on a build host. The reproducibility test trains twice with one seed and compares the weights digests.
