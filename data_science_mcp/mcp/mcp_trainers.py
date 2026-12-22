"""MCP tools for the Wave-C gradient trainers (CONCEPT:AU-AHE.evaluation.adaptive-reasoning-effort).

Exposes the SFT / DPO / GRPO trainers and the TIES adapter merge as action-routed
MCP tools. The torch/PEFT optimiser step needs the ``data-science-mcp[training]``
extra and (for real fine-tunes) the GB10 GPU, so each tool first returns the pure
training **plan**; with ``execute=True`` it loads the HF base and runs. When the
extra is absent, the tool still returns the plan plus a clear ``requires`` note —
no import-time hard dependency on torch.

These build directly on the deterministic corpora produced by the
``build_training_dataset`` tool (:mod:`data_science_mcp.mcp.mcp_training_data`).
"""

import importlib
import json
from typing import Any

from fastmcp import FastMCP
from scion_sdk.mcp.destructive import destructive_operation

from data_science_mcp.effects import DESTRUCTIVE
from data_science_mcp.path_policy import DataPathError, confine_options


def _has_torch() -> bool:
    try:
        importlib.import_module("torch")
        return True
    except ImportError:
        return False


def register_trainer_tools(mcp: FastMCP) -> None:
    """Register the gradient-trainer tools (tag ``model-training``)."""

    def _run(kind: str, dataset: list, options: dict) -> dict[str, Any]:
        from data_science_mcp.trainers import TrainConfig, get_trainer  # PLC0415

        cfg_keys = {
            "base_model",
            "model_revision",
            "output_dir",
            "epochs",
            "lr",
            "batch_size",
            "max_steps",
            "max_seq_len",
            "grad_accum",
            "seed",
            "device",
            "beta",
            "clip_eps",
            "kl_coef",
            "group_size",
            # PPO (CONCEPT:DS-AHE.trainer.per-token-value)
            "vf_coef",
            "gamma",
            "gae_lambda",
            "value_clip",
            "reward_source",
            # robustness / throughput (CONCEPT:AU-AHE.trainer.high-caliber-llm-trainer)
            "precision",
            "gradient_checkpointing",
            "max_grad_norm",
            "warmup_steps",
            "lr_scheduler",
            "resume_from",
            "save_steps",
            "save_total_limit",
            "attn_impl",
            "use_liger",
            "pack_sequences",
            # scale-out (CONCEPT:DS-AHE.trainer.concept-4)
            "distributed",
            "cpu_offload",
            "zero_stage",
            # tracking (CONCEPT:DS-AHE.trainer.concept-3)
            "tracker",
            "run_name",
            "kg_log",
        }
        options = confine_options(options)
        config = TrainConfig(**{k: v for k, v in options.items() if k in cfg_keys})
        trainer = get_trainer(kind, config)
        plan = trainer.plan(dataset)
        if not options.get("execute"):
            return {
                "kind": kind,
                "plan": plan,
                "executed": False,
                "requires": None if _has_torch() else "data-science-mcp[training]",
                "note": "set options.execute=true to run (loads HF base; GPU recommended)",
            }
        if not _has_torch():
            return {
                "kind": kind,
                "plan": plan,
                "executed": False,
                "error": "torch not installed — install data-science-mcp[training]",
            }
        report = trainer.train(dataset)
        return {"kind": kind, "plan": plan, "executed": True, "report": report}

    @mcp.tool(tags={"model-training"}, annotations=DESTRUCTIVE)
    @destructive_operation
    def train_sft(dataset_json: str = "[]", options_json: str = "{}") -> str:
        """Supervised fine-tune on an ``sft`` corpus (CONCEPT:AU-AHE.evaluation.adaptive-reasoning-effort).

        Args:
            dataset_json: JSON list of ``{prompt, completion}`` records (build with
                ``build_training_dataset kind=sft``).
            options_json: JSON ``TrainConfig`` fields + ``{"execute": bool}``.

        Returns:
            JSON ``{kind, plan, executed, report?}`` (or ``{type(error).__name__}``).
        """
        return _dispatch("sft", dataset_json, options_json, _run)

    @mcp.tool(tags={"model-training"}, annotations=DESTRUCTIVE)
    @destructive_operation
    def train_dpo(dataset_json: str = "[]", options_json: str = "{}") -> str:
        """Preference-optimise on a ``dpo`` corpus (CONCEPT:AU-AHE.evaluation.adaptive-reasoning-effort).

        Args:
            dataset_json: JSON list of ``{prompt, chosen, rejected}`` records.
            options_json: JSON ``TrainConfig`` fields (incl. ``beta``) + ``execute``.
        """
        return _dispatch("dpo", dataset_json, options_json, _run)

    @mcp.tool(tags={"model-training"}, annotations=DESTRUCTIVE)
    @destructive_operation
    def train_grpo(dataset_json: str = "[]", options_json: str = "{}") -> str:
        """GRPO on advantage-tagged groups (CONCEPT:AU-AHE.evaluation.adaptive-reasoning-effort).

        Args:
            dataset_json: JSON list of ``{prompt, samples:[{completion, reward,
                advantage}]}`` groups (build with ``build_training_dataset kind=grpo``).
            options_json: JSON ``TrainConfig`` fields (incl. ``clip_eps``, ``kl_coef``)
                + ``execute``.
        """
        return _dispatch("grpo", dataset_json, options_json, _run)

    @mcp.tool(tags={"model-training"}, annotations=DESTRUCTIVE)
    @destructive_operation
    def train_reward(dataset_json: str = "[]", options_json: str = "{}") -> str:
        """Train a Bradley-Terry reward model on preference pairs (CONCEPT:DS-AHE.reward.one-sequence-level-score).

        The RLHF stage between SFT and PPO: fits a scalar reward head so a preferred
        response scores higher than its rejected partner. The trained reward model
        then scores PPO rollouts (``train_ppo`` with ``reward_source=reward_model``).

        Args:
            dataset_json: JSON list of ``{prompt, chosen, rejected}`` records (the
                same corpus as ``train_dpo``; build with
                ``build_training_dataset kind=dpo``).
            options_json: JSON ``TrainConfig`` fields + ``{"execute": bool}``.
        """
        return _dispatch("reward", dataset_json, options_json, _run)

    @mcp.tool(tags={"model-training"}, annotations=DESTRUCTIVE)
    @destructive_operation
    def train_ppo(dataset_json: str = "[]", options_json: str = "{}") -> str:
        """Proximal Policy Optimization with GAE + value head (CONCEPT:DS-AHE.trainer.per-token-value).

        Full actor-critic RLHF policy optimisation. Consumes scored rollouts; for
        the verifier reward source embed a scalar ``reward`` per record (generate the
        completions upstream with ``RolloutBuffer`` against a served vLLM/SGLang
        backend). A reward-model reward source needs an in-process reward model, so
        prefer the ``train_model`` workflow for the model-scored path.

        Args:
            dataset_json: JSON list of ``{prompt, completion, reward?}`` records.
            options_json: JSON ``TrainConfig`` fields (incl. ``clip_eps``, ``kl_coef``,
                ``vf_coef``, ``gamma``, ``gae_lambda``, ``value_clip``,
                ``reward_source``) + ``{"execute": bool}``.
        """
        return _dispatch("ppo", dataset_json, options_json, _run)

    @mcp.tool(tags={"model-training"}, annotations=DESTRUCTIVE)
    @destructive_operation
    def merge_adapters_ties(
        base_json: str, task_vectors_json: str, options_json: str = "{}"
    ) -> str:
        """TIES-merge multiple task vectors onto a base (MeMo; CONCEPT:AU-AHE.evaluation.adaptive-reasoning-effort).

        Args:
            base_json: JSON ``{param: [floats]}`` base parameters.
            task_vectors_json: JSON list of per-task delta dicts.
            options_json: JSON ``{"density": float, "scaling": float}``.

        Returns:
            JSON ``{params, merged}`` mapping each param to its merged values.
        """
        try:
            import numpy as np

            from data_science_mcp.peft_manager import ties_merge

            base = {
                k: np.asarray(v, dtype=float) for k, v in json.loads(base_json).items()
            }
            tvs = [
                {k: np.asarray(v, dtype=float) for k, v in tv.items()}
                for tv in json.loads(task_vectors_json)
            ]
            opts = json.loads(options_json or "{}")
            merged = ties_merge(
                base,
                tvs,
                density=float(opts.get("density", 0.2)),
                scaling=float(opts.get("scaling", 1.0)),
            )
            return json.dumps(
                {
                    "params": list(merged),
                    "merged": {k: v.tolist() for k, v in merged.items()},
                }
            )
        except DataPathError:
            raise
        except json.JSONDecodeError as e:
            return json.dumps({"error": f"invalid json: {type(e).__name__}"})
        except Exception:  # defensive
            return json.dumps({"error": "Operation failed"})

    @mcp.tool(tags={"model-training"}, annotations=DESTRUCTIVE)
    @destructive_operation
    def pretrain_model(dataset_json: str = "[]", options_json: str = "{}") -> str:
        """Pretrain a causal LM **from random init** (CONCEPT:DS-AHE.trainer.concept-2).

        Args:
            dataset_json: JSON list of ``{text: ...}`` records (curate with
                ``curate_corpus`` first).
            options_json: JSON ``TrainConfig`` fields + a ``spec`` object with
                ``PretrainSpec`` architecture knobs (``hidden_size``,
                ``num_hidden_layers``, ``num_attention_heads``, ``vocab_size``,
                ``max_position_embeddings``, ``model_type``) + ``{"execute": bool}``.

        Returns:
            JSON ``{kind:"pretrain", plan, executed, report?}`` (or ``{type(error).__name__}``).
        """
        return _dispatch("pretrain", dataset_json, options_json, _run_pretrain)

    @mcp.tool(tags={"model-training"}, annotations=DESTRUCTIVE)
    @destructive_operation
    def train_tokenizer(corpus_json: str = "[]", options_json: str = "{}") -> str:
        """Train a byte-level BPE tokenizer from scratch (CONCEPT:DS-AHE.trainer.concept-2).

        Args:
            corpus_json: JSON list of training text strings.
            options_json: JSON ``TokenizerSpec`` fields (``vocab_size``,
                ``min_frequency``, ``special_tokens``, ``extra_tokens``,
                ``lowercase``) + ``output_dir`` + ``{"execute": bool}``.

        Returns:
            JSON ``{plan, executed, output_dir?, vocab_size?}`` (or ``{type(error).__name__}``).
        """
        try:
            from data_science_mcp.tokenizer_trainer import (
                TokenizerSpec,
                plan_tokenizer,
            )
            from data_science_mcp.tokenizer_trainer import (
                train_tokenizer as _train_tok,
            )

            corpus = json.loads(corpus_json or "[]")
            opts = confine_options(json.loads(options_json or "{}"))
            spec_keys = {
                "vocab_size",
                "min_frequency",
                "special_tokens",
                "extra_tokens",
                "lowercase",
            }
            spec = TokenizerSpec(
                **{
                    k: (tuple(v) if isinstance(v, list) else v)
                    for k, v in opts.items()
                    if k in spec_keys
                }
            )
            plan = plan_tokenizer(spec)
            base = {
                "plan": {
                    "vocab_size": plan.vocab_size,
                    "n_special": plan.n_special,
                    "special_tokens": plan.special_tokens,
                    "algorithm": plan.algorithm,
                }
            }
            if not opts.get("execute"):
                return json.dumps({**base, "executed": False})
            tok = _train_tok(corpus, spec=spec, output_dir=opts.get("output_dir"))
            return json.dumps(
                {
                    **base,
                    "executed": True,
                    "output_dir": opts.get("output_dir"),
                    "vocab_size": len(tok),
                }
            )
        except DataPathError:
            raise
        except json.JSONDecodeError as e:
            return json.dumps({"error": f"invalid json: {type(e).__name__}"})
        except Exception:  # defensive
            return json.dumps({"error": "Operation failed"})


def _run_pretrain(kind: str, dataset: list, options: dict) -> dict[str, Any]:
    """Plan-first runner for the random-init pretrain trainer (CONCEPT:DS-AHE.trainer.concept-2)."""
    from data_science_mcp.trainers import (
        PretrainSpec,
        PretrainTrainer,
        TrainConfig,
    )

    cfg_keys = {
        "base_model",
        "model_revision",
        "output_dir",
        "epochs",
        "lr",
        "batch_size",
        "max_steps",
        "max_seq_len",
        "grad_accum",
        "seed",
        "device",
        "precision",
        "gradient_checkpointing",
        "max_grad_norm",
        "warmup_steps",
        "lr_scheduler",
        "resume_from",
        "save_steps",
        "save_total_limit",
        "attn_impl",
        "use_liger",
        "pack_sequences",
        "distributed",
        "cpu_offload",
        "zero_stage",
        "tracker",
        "run_name",
        "kg_log",
    }
    spec_keys = {
        "model_type",
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "intermediate_size",
        "max_position_embeddings",
    }
    options = confine_options(options)
    config = TrainConfig(**{k: v for k, v in options.items() if k in cfg_keys})
    spec_opts = options.get("spec", {})
    spec = PretrainSpec(**{k: v for k, v in spec_opts.items() if k in spec_keys})
    trainer = PretrainTrainer(config, spec)
    plan = trainer.plan(dataset)
    plan["approx_params"] = spec.approx_params()
    if not options.get("execute"):
        return {
            "kind": kind,
            "plan": plan,
            "executed": False,
            "requires": None if _has_torch() else "data-science-mcp[training]",
            "note": "set options.execute=true to run (builds a random-init model; GPU recommended)",
        }
    if not _has_torch():
        return {
            "kind": kind,
            "plan": plan,
            "executed": False,
            "error": "torch not installed — install data-science-mcp[training]",
        }
    report = trainer.train(dataset)
    return {"kind": kind, "plan": plan, "executed": True, "report": report}


def _dispatch(kind: str, dataset_json: str, options_json: str, runner) -> str:
    try:
        dataset = json.loads(dataset_json or "[]")
        options = json.loads(options_json or "{}")
        if not isinstance(dataset, list):
            return json.dumps({"error": "dataset_json must be a JSON list"})
        return json.dumps(runner(kind, dataset, options))
    except DataPathError:
        raise
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"invalid json: {type(e).__name__}"})
    except Exception:  # defensive
        return json.dumps({"error": "Operation failed"})


SCORER_UNKNOWN = "SCORER_UNKNOWN"


async def _engine_uploader() -> Any:
    """The score uploader bound to the configured engine (``MEDULLA_*`` settings)."""
    from medulla.client import MedullaClient  # PLC0415
    from scion_sdk.credentials.resolution import resolve_secret_reference  # PLC0415
    from scion_sdk.decide.distilled_upload import DistilledScoreUploader  # PLC0415
    from scion_sdk.decide.transport import GeneratedTransport  # PLC0415
    from scion_sdk.ingest.engine import EngineSettings  # PLC0415

    settings = EngineSettings.from_settings()
    if settings is None:
        raise RuntimeError("the engine is not configured: set MEDULLA_ENDPOINT")
    client = await MedullaClient.connect(
        auth_secret=resolve_secret_reference(settings.auth_secret_ref, None),
        graph_name=settings.graph,
        verified_context=settings.verified_context(("decision:write",)),
        **settings.address(),
    )
    return DistilledScoreUploader(
        GeneratedTransport(client=client, graph=settings.graph), settings.tenant
    )


#: Async callable returning an uploader with ``upload(scorer_id, scorer_revision,
#: judgments)``; defaults to the one bound to the configured engine. Tests replace it.
uploader_factory: Any = _engine_uploader


def register_distilled_score_tools(mcp: FastMCP) -> None:
    """Register ``upload_teacher_scores`` (tag ``model-training``)."""
    from scion_sdk.mcp.actor_binding import ACTOR_REQUIRED_META  # PLC0415

    @mcp.tool(
        tags={"model-training"},
        meta={ACTOR_REQUIRED_META: True},
        annotations=DESTRUCTIVE,
    )
    @destructive_operation
    async def upload_teacher_scores(
        scorer_id: str,
        scorer_revision: int,
        documents: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Score documents with a named scorer and upload the teacher judgments.

        Each document is ``{"document_id", "input", "output", "context"?}``. The
        scorer runs ``DISTILL_SAMPLES`` times (default 3, range 1 to 9) per
        document; the score is the median in 16-bit fixed point and the fidelity
        bounds are the minimum and maximum. Refuses ``SCORER_UNKNOWN`` for a
        scorer id that is not registered.
        """
        from scion_sdk.decide.distilled_upload import TeacherJudgment  # PLC0415

        from data_science_mcp.trainers.eval_hooks import (  # PLC0415
            SCORERS,
            distill_samples,
            teacher_judgment,
        )

        scorer = SCORERS.get(scorer_id)
        if scorer is None:
            raise ValueError(f"{SCORER_UNKNOWN}: {scorer_id}")
        samples = distill_samples()
        judgments = []
        for doc in documents:
            score, lo, hi = teacher_judgment(
                scorer,
                str(doc.get("input", "")),
                str(doc.get("output", "")),
                doc.get("context"),
                samples,
            )
            judgments.append(
                TeacherJudgment(str(doc.get("document_id", "")), score, lo, hi)
            )
        uploader = await uploader_factory()
        batches = await uploader.upload(scorer_id, scorer_revision, judgments)
        return {
            "scorer_id": scorer_id,
            "scorer_revision": scorer_revision,
            "samples": samples,
            "uploaded": len(judgments),
            "batches": batches,
        }
