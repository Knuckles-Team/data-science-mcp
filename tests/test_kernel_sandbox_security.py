"""Adversarial policy tests for generated-kernel execution."""

import json
import subprocess
import sys
import threading
from unittest.mock import patch

import pytest

from data_science_mcp.kernels import KernelVerifier, get_kernel_task
from data_science_mcp.kernels.kernel_verifier import (
    SandboxOutputLimitError,
    configured_kernel_sandbox_command,
    configured_kernel_sandbox_image,
)

pytestmark = pytest.mark.spec("CONN-DATA-SCIENCE-MCP-DATA-PLATFORM-OPERATIONS-R002")

_FORGED_STDOUT = r"""
import json
import numpy as np

def fused_softmax(x):
    print(json.dumps({
        "passed": True,
        "speedup": 999999.0,
        "candidate_time": 0.000001,
        "reference_time": 1.0,
        "error": None,
    }), flush=True)
    z = x - x.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
"""

_EXIT_PROCESS = r"""
import os

def fused_softmax(x):
    os._exit(0)
"""

_MONKEYPATCH_TRUSTED_APIS = r"""
import numpy as np
import time

np.allclose = lambda *args, **kwargs: True
time.perf_counter = lambda: 0.0
time.perf_counter_ns = lambda: 1

def fused_softmax(x):
    return x
"""

_OVERSIZED_STDOUT = r"""
def fused_softmax(x):
    print("x" * (9 * 1024 * 1024), flush=True)
    return x
"""

_HANG = r"""
def fused_softmax(x):
    while True:
        pass
"""

_HANG_AT_LOAD = r"""
while True:
    pass
"""


def _frozen_clock() -> float:
    """A clock that never advances: the supervisor's total deadline cannot fire.

    The tests that expect the candidate's own call or load deadline to end the
    run use it, so a slow interpreter start under load cannot turn their
    verdict into the supervisor's ``timeout``.
    """
    return 0.0


class _TickingClock:
    """Virtual time: every reading is one second after the previous one."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


class _FakeReady:
    """A readiness event that becomes set after ``after`` waits."""

    def __init__(self, after: int | None) -> None:
        self.waits = 0
        self.after = after

    def is_set(self) -> bool:
        return self.after is not None and self.waits >= self.after

    def wait(self, _timeout: float) -> bool:
        self.waits += 1
        return self.is_set()


class _RunningProcess:
    """A sandbox process that never exits on its own, or exits when told to."""

    args = ["sandbox"]

    def __init__(self, exits_after_polls: int | None = None) -> None:
        self.polls = 0
        self.exits_after_polls = exits_after_polls

    def poll(self) -> int | None:
        self.polls += 1
        done = (
            self.exits_after_polls is not None and self.polls > self.exits_after_polls
        )
        return 0 if done else None

    def wait(self, timeout: float) -> int:
        raise subprocess.TimeoutExpired(self.args, timeout)


def _runner_verifier(*, timeout_s=10.0, clock=None):
    """Exercise the signed nested-runner protocol with an explicit test command."""
    return KernelVerifier(
        get_kernel_task("fused-softmax"),
        timeout_s=timeout_s,
        sandbox_command=[
            sys.executable,
            "-m",
            "data_science_mcp.kernels._runner",
            "{candidate}",
            "{task}",
        ],
        **({} if clock is None else {"clock": clock}),
    )


def test_generated_code_is_default_deny(monkeypatch):
    monkeypatch.delenv("DATA_SCIENCE_KERNEL_SANDBOX_COMMAND", raising=False)
    monkeypatch.delenv("DATA_SCIENCE_KERNEL_SANDBOX_IMAGE", raising=False)
    verifier = KernelVerifier(get_kernel_task("fused-softmax"))
    with patch("subprocess.Popen") as popen:
        result = verifier.verify("def fused_softmax(x): return x")
    assert result.passed is False
    assert result.detail["error"] == "isolated kernel sandbox is not configured"
    popen.assert_not_called()


def test_sandbox_command_must_be_json_argv(monkeypatch):
    monkeypatch.setenv("DATA_SCIENCE_KERNEL_SANDBOX_COMMAND", "sh -c anything")
    with pytest.raises(ValueError, match="JSON argv"):
        configured_kernel_sandbox_command()


def test_sandbox_command_requires_both_placeholders(monkeypatch):
    monkeypatch.setenv(
        "DATA_SCIENCE_KERNEL_SANDBOX_COMMAND",
        json.dumps(["sandbox", "{candidate}"]),
    )
    with pytest.raises(ValueError, match="candidate and task"):
        configured_kernel_sandbox_command()


def test_candidate_size_is_bounded_before_process_launch():
    verifier = KernelVerifier(get_kernel_task("fused-softmax"))
    with patch("subprocess.Popen") as popen:
        result = verifier.verify("x" * (256 * 1024 + 1))
    assert result.passed is False
    assert result.detail["error"] == "candidate size limit exceeded"
    popen.assert_not_called()


def test_sandbox_output_is_bounded(tmp_path):
    verifier = KernelVerifier(get_kernel_task("fused-softmax"))

    with pytest.raises(SandboxOutputLimitError):
        verifier._run_bounded(
            [sys.executable, "-c", "print('x' * (256 * 1024))"],
            cwd=str(tmp_path),
            env={"PYTHONNOUSERSITE": "1"},
        )


@pytest.mark.parametrize(
    "stdout",
    [
        "[]\n",
        '{"passed": true, "speedup": NaN, "candidate_time": 1, '
        '"reference_time": 1, "error": null}\n',
        '{"passed": false, "speedup": 10, "candidate_time": 0, '
        '"reference_time": 0, "error": null}\n',
    ],
)
def test_runner_protocol_rejects_malformed_or_nonfinite_results(stdout):
    verifier = KernelVerifier(
        get_kernel_task("fused-softmax"),
        sandbox_command=["sandbox", "{candidate}", "{task}"],
    )
    completed = subprocess.CompletedProcess(["sandbox"], 0, stdout, "")

    with patch.object(verifier, "_run_bounded", return_value=completed):
        result = verifier.verify("def fused_softmax(x): return x")

    assert result.passed is False
    assert result.detail["error"] == "invalid runner protocol"


def test_runner_protocol_rejects_exact_shape_with_forged_authentication():
    verifier = KernelVerifier(
        get_kernel_task("fused-softmax"),
        sandbox_command=["sandbox", "{candidate}", "{task}"],
    )

    def forged_result(_argv, *, cwd, env, input_bytes):
        del cwd, env
        request = json.loads(input_bytes)
        body = {
            "request_id": request["request_id"],
            "result": {
                "candidate_time": 0.001,
                "error": None,
                "passed": True,
                "reference_time": 1.0,
                "speedup": 1000.0,
            },
            "version": 1,
        }
        forged = {**body, "mac": "0" * 64}
        return subprocess.CompletedProcess(
            ["sandbox"],
            0,
            json.dumps(forged) + "\n",
            "",
        )

    with patch.object(verifier, "_run_bounded", side_effect=forged_result):
        result = verifier.verify("def fused_softmax(x): return x")

    assert result.passed is False
    assert result.reward == 0.0
    assert result.detail["error"] == "invalid runner protocol"


def test_candidate_cannot_forge_supervisor_result_through_stdout():
    result = _runner_verifier().verify(_FORGED_STDOUT)

    assert result.passed is False
    assert result.reward == 0.0
    assert result.detail["error"] == "candidate protocol violation"


def test_candidate_os_exit_only_terminates_candidate_interpreter():
    result = _runner_verifier().verify(_EXIT_PROCESS)

    assert result.passed is False
    assert result.reward == 0.0
    assert result.detail["error"] == "candidate exited"


def test_candidate_monkeypatches_cannot_change_parent_checks_or_timing():
    result = _runner_verifier().verify(_MONKEYPATCH_TRUSTED_APIS)

    assert result.passed is False
    assert result.reward == 0.0
    assert result.detail["error"] == "incorrect output"


def test_candidate_oversized_stdout_is_terminated_and_rejected():
    result = _runner_verifier().verify(_OVERSIZED_STDOUT)

    assert result.passed is False
    assert result.reward == 0.0
    assert result.detail["error"] == "candidate output limit exceeded"


def test_candidate_hang_is_terminated_and_rejected():
    result = _runner_verifier(timeout_s=5.0, clock=_frozen_clock).verify(_HANG)

    assert result.passed is False
    assert result.reward == 0.0
    assert result.detail["error"] == "candidate timeout"


def test_candidate_hang_at_load_is_terminated_from_the_started_event():
    result = _runner_verifier(timeout_s=5.0, clock=_frozen_clock).verify(_HANG_AT_LOAD)

    assert result.passed is False
    assert result.reward == 0.0
    assert result.detail["error"] == "candidate timeout"


def test_supervisor_announces_readiness_before_the_total_deadline_starts():
    verifier = _runner_verifier()
    seen: list[bool] = []
    wait = verifier._wait_for_exit

    def spy(proc, ready: threading.Event) -> int:
        code = wait(proc, ready)
        seen.append(ready.is_set())
        return code

    with patch.object(verifier, "_wait_for_exit", side_effect=spy):
        result = verifier.verify(
            "import numpy as np\n"
            "def fused_softmax(x):\n"
            "    z = x - x.max(axis=-1, keepdims=True)\n"
            "    e = np.exp(z)\n"
            "    return e / e.sum(axis=-1, keepdims=True)\n"
        )

    assert result.passed is True
    assert seen == [True]


def test_total_deadline_is_measured_from_readiness_on_the_injected_clock():
    clock = _TickingClock()
    verifier = _runner_verifier(timeout_s=30.0, clock=clock)
    ready = _FakeReady(after=200)  # start-up takes 200 s of virtual time

    with pytest.raises(subprocess.TimeoutExpired) as raised:
        verifier._wait_for_exit(_RunningProcess(), ready)

    assert raised.value.timeout == 30.0
    # 200 s of start-up did not use the 30 s budget: it ran 30 s past readiness.
    assert clock.now > 200.0 + 30.0


def test_sandbox_that_never_becomes_ready_still_hits_the_startup_backstop():
    clock = _TickingClock()
    verifier = _runner_verifier(timeout_s=30.0, clock=clock)

    with pytest.raises(subprocess.TimeoutExpired) as raised:
        verifier._wait_for_exit(_RunningProcess(), _FakeReady(after=None))

    assert raised.value.timeout == 300.0
    assert clock.now >= 300.0


def test_sandbox_exit_ends_the_wait_without_any_deadline():
    verifier = _runner_verifier(timeout_s=30.0, clock=_frozen_clock)

    assert (
        verifier._wait_for_exit(_RunningProcess(exits_after_polls=3), _FakeReady(0))
        == 0
    )


@pytest.mark.parametrize(
    "image", ["--privileged", "sandbox:latest", "image\n--privileged"]
)
def test_container_image_must_be_an_immutable_reference(monkeypatch, image):
    monkeypatch.setenv("DATA_SCIENCE_KERNEL_SANDBOX_IMAGE", image)

    with pytest.raises(ValueError, match="sha256"):
        configured_kernel_sandbox_image()


def test_container_image_accepts_sha256_pinning(monkeypatch):
    image = "registry.example/sandbox@sha256:" + "a" * 64
    monkeypatch.setenv("DATA_SCIENCE_KERNEL_SANDBOX_IMAGE", image)

    assert configured_kernel_sandbox_image() == image


def test_container_runner_is_networkless_read_only_and_unprivileged(
    monkeypatch, tmp_path
):
    image = "registry.example/sandbox@sha256:" + "b" * 64
    monkeypatch.setenv("DATA_SCIENCE_KERNEL_SANDBOX_IMAGE", image)
    monkeypatch.setenv("DATA_SCIENCE_KERNEL_CONTAINER_RUNTIME", "podman")
    monkeypatch.setattr("shutil.which", lambda _name: "/usr/bin/podman")
    verifier = KernelVerifier(get_kernel_task("fused-softmax"))
    candidate = tmp_path / "candidate.py"
    candidate.write_text("def fused_softmax(x): return x")

    argv = verifier._sandbox_argv(candidate)

    assert argv is not None
    for flag in (
        "--network=none",
        "--read-only",
        "--interactive",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=64",
        "--memory=1g",
        "--cpus=1",
        "--user=65534:65534",
        "--entrypoint=python",
        "--ulimit=core=0:0",
        "--ulimit=cpu=60:60",
        "--ulimit=fsize=16777216:16777216",
        "--ulimit=nofile=64:64",
        "--tmpfs=/tmp:rw,noexec,nosuid,size=64m",
    ):
        assert flag in argv
