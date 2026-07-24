from __future__ import annotations

import os

import pytest

from gcode_animation.output import codec_for_output, finish_ffmpeg


def test_h264_containers_use_h264():
    for name in ("x.mp4", "x.mov", "x.mkv"):
        args = codec_for_output(name, 18).args
        assert "libx264" in args


def test_webm_uses_vp9():
    args = codec_for_output("x.webm", 24).args
    assert "libvpx-vp9" in args
    assert "libx264" not in args


def test_unknown_video_extension_is_rejected():
    with pytest.raises(ValueError):
        codec_for_output("x.avi", 20)


class _FakePipe:
    def __init__(self, payload: bytes = b""):
        self.closed = False
        self._payload = payload

    def close(self):
        self.closed = True

    def read(self):
        return self._payload


class _FakeProcess:
    def __init__(self, return_code: int, stderr: bytes = b""):
        self.stdin = _FakePipe()
        self.stderr = _FakePipe(stderr)
        self._return_code = return_code

    def wait(self):
        return self._return_code


def test_ffmpeg_failure_removes_partial_file_and_reports_stderr(tmp_path):
    output = tmp_path / "broken.mp4"
    output.write_bytes(b"partial")
    process = _FakeProcess(1, b"encoder exploded")
    with pytest.raises(RuntimeError, match="encoder exploded"):
        finish_ffmpeg(process, os.fspath(output))
    assert process.stdin.closed
    assert not output.exists()


def test_ffmpeg_success_requires_nonempty_output(tmp_path):
    output = tmp_path / "empty.mp4"
    output.write_bytes(b"")
    with pytest.raises(RuntimeError, match="produced no output"):
        finish_ffmpeg(_FakeProcess(0), os.fspath(output))
