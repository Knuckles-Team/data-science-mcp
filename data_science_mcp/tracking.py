#!/usr/bin/python
"""Experiment tracking for the training substrate (CONCEPT:DS-AHE.trainer.concept-3).

A single :class:`RunTracker` abstraction over the trackers the trainers emit to.
Three backends, all **lazy** and all **best-effort** (telemetry must never crash a
training run):

* ``none``   — no-op (default; keeps CPU tests + the [training] extra clean).
* ``mlflow`` — self-hosted MLflow run + params/metrics (the homelab dashboard).
* ``wandb``  — Weights & Biases run (available, non-default).

Independently, ``kg_log=True`` mirrors the run into the medulla as a
``TrainingRun`` provenance node via the scion-sdk KG facade, so every run,
its hyper-parameters, and its metric trajectory are queryable as graph nodes
alongside the datasets (:mod:`data_science_mcp.data_engine`) and checkpoints.

The user-selected default for the agent flow is **MLflow + KG mirror**
(``tracker="mlflow"``, ``kg_log=True``); the trainers themselves default to
``none`` so nothing is imported unless asked.

Concept: run-tracker
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger("data_science_mcp.tracking")

#: Finished runs of this process, newest last (no persisted run store exists).
_RUN_REGISTRY: list[dict[str, Any]] = []
_RUN_REGISTRY_LIMIT = 1000


def recorded_runs(dataset_version: str | None = None) -> list[dict[str, Any]]:
    """The finished runs of this process as registry records, oldest first.

    Each record carries the run name, its dataset version, the summary
    validation metrics and the baseline run (the run it derives from).
    """
    return [
        dict(r)
        for r in _RUN_REGISTRY
        if dataset_version is None or r["dataset_version"] == dataset_version
    ]


def clear_recorded_runs() -> None:
    """Forget every recorded run (tests, and a fresh process-local registry)."""
    _RUN_REGISTRY.clear()


class RunTracker:
    """Lazy, best-effort experiment tracker (mlflow / wandb / none + KG mirror)."""

    def __init__(
        self,
        backend: str = "none",
        *,
        run_name: str | None = None,
        kg_log: bool = False,
        params: dict[str, Any] | None = None,
        dataset_version: str | None = None,
        parent_run: str | None = None,
    ) -> None:
        self.backend = (backend or "none").lower()
        self.run_name = run_name
        self.kg_log = kg_log
        self.params = dict(params or {})
        self.dataset_version = dataset_version
        self.parent_run = parent_run
        # In-memory mirror — always populated, so a run is inspectable/testable
        # even with no external tracker and forms the KG provenance payload.
        self.records: list[dict[str, Any]] = []
        self.summary: dict[str, Any] = {}
        self._active = False
        self._mlflow: Any = None
        self._wandb: Any = None

    @classmethod
    def from_config(
        cls, config: Any, *, params: dict[str, Any] | None = None
    ) -> RunTracker:
        """Build a tracker from a ``TrainConfig`` (``tracker``/``run_name``/``kg_log``)."""
        return cls(
            getattr(config, "tracker", "none"),
            run_name=getattr(config, "run_name", None),
            kg_log=getattr(config, "kg_log", False),
            params=params,
            dataset_version=getattr(config, "dataset_version", None),
            parent_run=getattr(config, "parent_run", None),
        )

    # --- lifecycle ----------------------------------------------------------
    def start(self) -> RunTracker:
        """Open the run on the selected backend (best-effort)."""
        self._active = True
        if self.backend == "mlflow":
            try:
                import mlflow

                self._mlflow = mlflow
                mlflow.start_run(run_name=self.run_name)
                if self.params:
                    mlflow.log_params(_flat(self.params))
            except Exception as e:  # pragma: no cover - external service
                logger.warning("Operation failed: error_type=%s", type(e).__name__)
                self._mlflow = None
        elif self.backend == "wandb":
            try:
                import wandb

                self._wandb = wandb
                wandb.init(name=self.run_name, config=_flat(self.params))
            except Exception as e:  # pragma: no cover - external service
                logger.warning("Operation failed: error_type=%s", type(e).__name__)
                self._wandb = None
        return self

    def log_params(self, params: dict[str, Any]) -> None:
        self.params.update(params)
        if self._mlflow is not None:
            try:  # pragma: no cover - external service
                self._mlflow.log_params(_flat(params))
            except Exception:
                pass

    def log_metrics(
        self, metrics: dict[str, float], *, step: int | None = None
    ) -> None:
        """Record a metric point (mirrored in memory; forwarded to the backend)."""
        rec = {"step": step, **{k: _num(v) for k, v in metrics.items()}}
        self.records.append(rec)
        if self._mlflow is not None:
            try:  # pragma: no cover - external service
                self._mlflow.log_metrics(
                    {k: _num(v) for k, v in metrics.items()}, step=step
                )
            except Exception:
                pass
        if self._wandb is not None:
            try:  # pragma: no cover - external service
                self._wandb.log({k: _num(v) for k, v in metrics.items()}, step=step)
            except Exception:
                pass

    def end(self, summary: dict[str, Any] | None = None) -> dict[str, Any]:
        """Close the run, mirror to the KG, and return the provenance payload."""
        self.summary = dict(summary or {})
        if self._mlflow is not None:
            try:  # pragma: no cover - external service
                if self.summary:
                    self._mlflow.log_metrics(
                        {k: _num(v) for k, v in self.summary.items() if _is_num(v)}
                    )
                self._mlflow.end_run()
            except Exception:
                pass
        if self._wandb is not None:
            try:  # pragma: no cover - external service
                self._wandb.finish()
            except Exception:
                pass
        payload = self.provenance()
        _RUN_REGISTRY.append(
            {
                "run_name": payload["run_name"],
                "dataset_version": payload["dataset_version"],
                "metrics": dict(payload["summary"]),
                "baseline_run": payload["parent_run"],
            }
        )
        del _RUN_REGISTRY[:-_RUN_REGISTRY_LIMIT]
        if self.kg_log:
            _kg_mirror(payload)
        self._active = False
        return payload

    def provenance(self) -> dict[str, Any]:
        """The run as a single provenance record (KG ``TrainingRun`` payload).

        ``was_derived_from`` carries the PROV-O lineage edges (the curated
        ``DatasetVersion`` and the upstream run) so the dataset→…→model chain is
        recoverable by transitive closure over the graph.
        """
        derived = [x for x in (self.dataset_version, self.parent_run) if x]
        return {
            "kind": "TrainingRun",
            "run_name": self.run_name,
            "backend": self.backend,
            "params": _flat(self.params),
            "metrics": self.records,
            "summary": self.summary,
            "dataset_version": self.dataset_version,
            "parent_run": self.parent_run,
            "was_derived_from": derived,
        }


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _num(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _flat(d: dict[str, Any]) -> dict[str, Any]:
    """Coerce param values to tracker-friendly scalars/strings."""
    out: dict[str, Any] = {}
    for k, v in (d or {}).items():
        out[k] = v if isinstance(v, (int, float, str, bool)) or v is None else str(v)
    return out


def _kg_mirror(payload: dict[str, Any]) -> None:
    """Best-effort write of a ``TrainingRun`` node to the medulla KG.

    Pushes through the SDK knowledge-ingest path; any failure (no engine, API drift) is
    swallowed — provenance is telemetry, never a training blocker.
    """
    from data_science_mcp.kg_log import log_provenance

    log_provenance(payload)


__all__ = ["RunTracker", "clear_recorded_runs", "recorded_runs"]
