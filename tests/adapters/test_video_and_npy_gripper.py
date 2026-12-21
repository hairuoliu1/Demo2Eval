"""Unit tests for ffmpeg lifecycle handling in video.py and NPY/MP4 gripper_source checks."""

from __future__ import annotations

import io
import json
import subprocess

import numpy as np
import pytest

from demo2eval.adapters.datasets import npy_mp4, video
from demo2eval.cli.recordings import ingest


def test_video_frames_terminates_before_closing_stdout_and_kills_on_timeout(tmp_path, monkeypatch):
    events: list[str] = []

    class _FakeStdout:
        def __init__(self):
            self.reads = 0

        def read(self, size):
            self.reads += 1
            return bytes(size)

        def close(self):
            events.append("stdout.close")

    class _FakeProcess:
        def __init__(self, *, timeout_first: bool, returncode: int):
            self.stdout = _FakeStdout()
            self._timeout_first = timeout_first
            self._comm_calls = 0
            self.returncode = returncode

        def poll(self):
            return None

        def terminate(self):
            events.append("process.terminate")

        def kill(self):
            events.append("process.kill")

        def communicate(self, timeout=None):
            del timeout
            self._comm_calls += 1
            if self._timeout_first and self._comm_calls == 1:
                raise subprocess.TimeoutExpired("ffmpeg", 15)
            return (b"", b"")

    monkeypatch.setattr(video, "video_info", lambda _p: {"width": "2", "height": "2"})

    # 1. Partial consumption terminates before closing stdout and tolerates SIGPIPE (-13).
    monkeypatch.setattr(
        video.subprocess,
        "Popen",
        lambda *_a, **_kw: _FakeProcess(timeout_first=False, returncode=-13),
    )
    with video.video_frames(tmp_path / "clip.mp4") as frames:
        first = next(frames)
        assert first.shape == (2, 2, 3)
    assert events == ["process.terminate", "stdout.close"]

    # 2. Timeout during communicate kills ffmpeg instead of leaking the subprocess.
    events.clear()
    monkeypatch.setattr(
        video.subprocess,
        "Popen",
        lambda *_a, **_kw: _FakeProcess(timeout_first=True, returncode=-15),
    )
    with video.video_frames(tmp_path / "clip.mp4") as frames:
        next(frames)
    assert events == ["process.terminate", "stdout.close", "process.kill"]


def test_video_writer_close_reports_encoder_failure_despite_broken_pipe(tmp_path, monkeypatch):
    class _BrokenStdin(io.BytesIO):
        def close(self):
            raise BrokenPipeError("ffmpeg exited early")

    class _FailedProc:
        def __init__(self):
            self.stdin = _BrokenStdin()

        def wait(self, timeout=None):
            del timeout
            return 1

        def poll(self):
            return 1

    monkeypatch.setattr(video.subprocess, "Popen", lambda *_a, **_kw: _FailedProc())
    writer = video.VideoWriter(tmp_path / "out.mp4", (16, 16), 25)
    with pytest.raises(RuntimeError, match="video encoder failed"):
        writer.close()


def _write_minimal_npy_episode(root):
    root.mkdir(parents=True)
    ts = np.array([1_000_000_000, 1_040_000_000, 1_080_000_000], dtype=np.int64)
    q = np.zeros((3, 6), dtype=np.float64)
    g = np.full((3, 1), 0.5, dtype=np.float64)
    np.save(root / "left-joint_pos.npy", q)
    np.save(root / "left-gripper_pos.npy", g)
    np.save(root / "left-feedback-timestamp-ns.npy", ts)
    np.save(root / "top-timestamp.npy", np.array([1000.0, 1040.0, 1080.0], dtype=np.float64))
    (root / "top-images-rgb.mp4").write_bytes(b"placeholder")
    (root / "metadata.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "arm_names": ["left"],
                "num_arm_joints": 6,
                "task_name": "test task",
                "cameras": [{"name": "top", "width": 64, "height": 48}],
            }
        )
    )


def test_npy_mp4_rejects_mixed_gripper_source_on_single_clock_and_ingest_validates_files(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        npy_mp4,
        "video_info",
        lambda _p: {
            "width": "64",
            "height": "48",
            "nb_frames": "3",
            "r_frame_rate": "25/1",
            "duration": "0.12",
        },
    )
    episode = tmp_path / "ep0"
    _write_minimal_npy_episode(episode)
    bundle = npy_mp4.NpyMp4Adapter().read(episode)

    with pytest.raises(ValueError, match="cannot mix gripper_source"):
        npy_mp4.command_timeline(bundle, "left", "state", "action")

    # Missing action-left-*.npy must fail ingest rather than silently falling back to state.
    with pytest.raises(FileNotFoundError):
        ingest(episode, None, "state", "action")

    # Once action files exist, ingest validates both separate clocks cleanly.
    ts = np.array([1_000_000_000, 1_040_000_000, 1_080_000_000], dtype=np.int64)
    np.save(episode / "action-left-joint.npy", np.zeros((3, 6), dtype=np.float64))
    np.save(episode / "action-left-gripper.npy", np.full((3, 1), 0.2, dtype=np.float64))
    np.save(episode / "controller-left-timestamp-ns.npy", ts)
    result = ingest(episode, None, "state", "action")
    assert result["control"]["source"] == "state"
    assert result["control"]["gripper_source"] == "action"
