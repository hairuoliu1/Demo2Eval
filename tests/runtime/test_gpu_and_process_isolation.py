"""Unit tests for CUDA_VISIBLE_DEVICES GPU scoping and process isolation/lifecycle."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from demo2eval.runtime import jobs, process


def test_gpu_queries_scope_to_cuda_visible_devices(tmp_path, monkeypatch):
    seen_commands: list[list[str]] = []

    def fake_run(argv, **kwargs):
        del kwargs
        seen_commands.append(list(argv))
        if "--query-gpu=memory.used" in argv:
            return SimpleNamespace(returncode=0, stdout="2048\n")
        if "--query-gpu=memory.free" in argv:
            return SimpleNamespace(returncode=0, stdout="16384\n")
        if "--query-compute-apps=pid" in argv:
            return SimpleNamespace(returncode=0, stdout="")
        raise AssertionError(f"unexpected command: {argv}")

    monkeypatch.setattr(jobs.subprocess, "run", fake_run)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2, 3")

    assert jobs.gpu_memory_gib() == pytest.approx(2.0)
    assert seen_commands[-1][:3] == ["nvidia-smi", "-i", "2,3"]

    runner = jobs.Runner(tmp_path / "wb")
    runner.budget["exclusive_gpu"] = True
    spec = jobs.JobSpec(
        capability="probe",
        version="1",
        argv=(sys.executable, "-c", "pass"),
        gpu=True,
        gpu_reservation_gib=8.0,
        gpu_memory_gib=24.0,
    )
    assert runner.resource_wait_reason(spec) is None
    assert all(cmd[:3] == ["nvidia-smi", "-i", "2,3"] for cmd in seen_commands)


def test_empty_cuda_visible_devices_reports_unavailable(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(RuntimeError, match="no visible CUDA devices"):
        jobs.gpu_memory_gib()

    runner = jobs.Runner(tmp_path / "wb")
    runner.budget["exclusive_gpu"] = True
    assert runner.resource_wait_reason() == "no visible CUDA devices configured"


def test_isolated_environment_strip_runtime_omits_isaac_and_conda_vars():
    source = {
        "PATH": "/usr/bin",
        "CUDA_VISIBLE_DEVICES": "1",
        "LD_LIBRARY_PATH": "/isaac/lib",
        "PYTHONPATH": "/isaac/python",
        "CONDA_PREFIX": "/opt/conda/envs/isaac",
        "VIRTUAL_ENV": "/opt/venv",
        "ISAAC_PATH": "/isaac",
        "CARB_APP_PATH": "/isaac/kit",
        "PXR_PLUGINPATH_NAME": "/isaac/usd",
        "SECRET_TOKEN": "nope",
    }
    stripped = process.isolated_environment(source, strip_runtime=True)
    assert stripped == {"PATH": "/usr/bin", "CUDA_VISIBLE_DEVICES": "1"}
    full = process.isolated_environment(source)
    assert full["ISAAC_PATH"] == "/isaac"
    assert "SECRET_TOKEN" not in full


def test_process_memory_gib_includes_children_spawned_by_non_main_thread():
    child_code = "import time; x = bytearray(b'1') * (32 << 20); time.sleep(30)"
    script = f"""
import subprocess, sys, threading, time
ready = threading.Event()
def spawn():
    subprocess.Popen([sys.executable, "-c", {child_code!r}])
    ready.set()
    time.sleep(30)
t = threading.Thread(target=spawn, daemon=True)
t.start()
ready.wait()
print("READY", flush=True)
time.sleep(30)
"""
    proc = subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        assert proc.stdout.readline().strip() == "READY"
        deadline = time.monotonic() + 5.0
        rss_gib = 0.0
        while time.monotonic() < deadline:
            rss_gib = process.process_memory_gib(proc.pid)
            if rss_gib >= 0.03:
                break
            time.sleep(0.05)
        assert rss_gib >= 0.03
    finally:
        process.terminate_process(proc, grace_s=1)


def test_spawn_process_allows_graceful_sigterm_shutdown(tmp_path):
    marker = tmp_path / "graceful.txt"
    script = f"""
import pathlib, signal, sys, time
def handle(_sig, _frame):
    pathlib.Path({str(marker)!r}).write_text("clean")
    sys.exit(0)
signal.signal(signal.SIGTERM, handle)
print("READY", flush=True)
time.sleep(30)
"""
    proc = process.spawn_process(
        [sys.executable, "-c", script],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout.readline().strip() == "READY"
        process.terminate_process(proc, grace_s=3)
        assert marker.read_text() == "clean"
        assert proc.returncode == 0
    finally:
        process.terminate_process(proc, grace_s=1)


def test_terminate_process_ignores_sigkill_race(monkeypatch):
    class _StubProc:
        pid = 999999

        def __init__(self):
            self.waits = 0

        def poll(self):
            return None

        def wait(self, timeout=None):
            self.waits += 1
            if self.waits == 1:
                raise subprocess.TimeoutExpired("cmd", timeout or 1)
            return 0

    calls = []

    def fake_killpg(pid, sig):
        calls.append((pid, sig))
        raise ProcessLookupError

    monkeypatch.setattr(os, "killpg", fake_killpg)
    process.terminate_process(_StubProc(), grace_s=0.01)
    assert len(calls) == 2
