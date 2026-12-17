# Configuration, trust, and privacy

This page is the operator contract for `data-science-mcp`. Package-specific endpoint,
authentication, tool-toggle, and model settings remain documented in the
repository README and the installed command's `--help` output. Runtime values
must be injected by the launcher; they do not belong in source, packaged skill
content, traces, or generated reports.

## Capability configuration

The current capability surface is defined by three versioned artifacts:

- the action-routed MCP tools described in the README and `docs/usage.md`;
- the compact canonical skill plus any specialist `WORKFLOW.md` procedures;
- `connector_manifest.yml` and its ontology, mappings, shapes, fixtures,
  migrations, tool-schema fingerprints, and certification metadata.

Treat those artifacts as a unit during release and deployment. Do not enable a
skill whose certification or tool-schema fingerprint does not match the
installed package. Use the compact/intent-oriented tool surface for delegated
agents; expose verbose per-operation tools only for explicit operator diagnostics.

## Settings

The settings the tools read beyond the shared SDK transport, port, TLS and telemetry
settings. Each tool group is registered unless its toggle is set to false.

| Setting | Default | Meaning |
|---------|---------|---------|
| `DATA_SCIENCE_DATA_ROOT` | unset | The only folder the tools may read datasets from and write results to. |
| `INFERENCE_BACKEND` | `vllm` | Served-model backend for rollouts: `vllm` or `sglang`. Both speak the OpenAI HTTP protocol. |
| `INFERENCE_BASE_URL` | unset | Base URL of the inference server. When it is set, training steps that need generated text use it. |
| `INFERENCE_MODEL` | empty | Served model id. |
| `INFERENCE_API_KEY` | `EMPTY` | Key for the inference server; the placeholder suits local servers. |
| `DSM_NEAR_PAIRS_LOCAL_MAX` | `20000` | Above this row count the local near-duplicate fallback is refused when the Rust engine is unavailable. `0` removes the cap. |
| `DATA_SCIENCE_KERNEL_SANDBOX_IMAGE` | unset | Container image, pinned by sha256 digest, in which candidate kernels run. A tag-only reference is rejected. |
| `DATA_SCIENCE_KERNEL_CONTAINER_RUNTIME` | `docker` | Runtime for that image: `docker` or `podman`. |
| `DATA_SCIENCE_KERNEL_SANDBOX_COMMAND` | unset | Alternative to the image: a JSON argv array (no shell) that must contain the candidate and task placeholders. |

| Tool toggle | Tool group |
|-------------|------------|
| `MODEL_TRAININGTOOL` | Model training, training data, trainers, distilled scores and deep delegation. |
| `MODEL_EVOLUTIONTOOL` | Model evolution and ranking. |
| `INTERPRETABILITYTOOL` | Interpretability tests and grading. |
| `DATA_MANAGEMENTTOOL` | Dataset load, describe and split. |
| `DATA_ENGINETOOL` | Corpus curation, deduplication, decontamination and lineage. |
| `QUANTTOOL` | Quant compute kernels. |

## Runtime values and secrets

- Provide service endpoints, tenant identifiers, credentials, and model keys
  through environment variables or a mounted secret provider.
- Use non-personal agent aliases and opaque tenant/correlation identifiers.
- Keep developer directories, workstation names, and deployment hostnames out
  of checked-in configuration.
- Bind network transports to an explicitly chosen interface and require the
  deployment's MCP authentication policy before accepting remote traffic.
- Enable optional agent, embedding, evolution, or observability features only
  when their dependencies and backends are configured and healthy.

The checked-in examples use `localhost` for loopback-only development and
`example.invalid` for replaceable network endpoints. Neither value is a
production default.

## TLS trust

Certificate and hostname verification are required. Outbound clients resolve a
named transport-security profile through `AgentConfig`. Select it with
`TLS_PROFILE`; provide the runtime-only profile catalog through
`TLS_PROFILES_REF` (preferred) or `TLS_PROFILES`. A profile may use platform
trust, a complete-chain PEM bundle, mTLS material, and a proxy without reducing
the policy to a Boolean. `SSL_CERT_FILE` and `REQUESTS_CA_BUNDLE` remain standard
runtime inputs when no named profile is selected. Set `UV_NATIVE_TLS=true` only
for the separate `uvx` package-fetch transport when platform trust is required.

Do not disable verification to work around an incomplete server chain. Keep CA
bundle locations environment-configured and stable for the runtime; never embed
a workstation path or certificate material in MCP configuration.

## Privacy and data governance

The default observability posture is metadata-only. Do not persist prompts,
message bodies, tool inputs/results, document content, raw traces, credentials,
local paths, hostnames, or personal identity unless an approved data contract
explicitly requires it. Keep Langfuse or OTLP content capture disabled unless a
reviewed retention and access policy authorizes it.

When connector ingestion is enabled, each change must carry tenant, ACL,
classification, retention, provenance, and checkpoint/delta metadata. Reject or
quarantine records that cannot satisfy that contract; never silently widen a
tenant scope. Logs and reports should contain counts, status, and opaque
references only.

## Deployment verification

1. Validate the capability bundle and skill metadata against the installed tool
   schemas.
2. Confirm required secrets are present without printing their values.
3. Check the complete TLS chain with certificate verification enabled.
4. Exercise health/readiness and one least-privilege read operation.
5. Confirm traces arrive under the expected opaque tenant/run identifiers and
   contain no captured content.
6. Record only sanitized pass/fail evidence and version identifiers.
