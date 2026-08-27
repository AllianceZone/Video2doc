"""Shared fixtures: a real (synthetic) test video built with ffmpeg, and a set
of fixed transcript segments used in place of a real Whisper call."""

import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

FAKE_SEGMENTS = [
    {"start": 0.0, "end": 2.0, "text": "This is the first thing we discuss in this recording."},
    {"start": 2.0, "end": 4.5, "text": "It covers the basic setup of the new dashboard."},
    {"start": 4.5, "end": 6.0, "text": "Next we look at how leads get assigned to sales reps."},
    {"start": 6.0, "end": 8.5, "text": "The assignment rule is based on region and account size."},
    {"start": 8.5, "end": 10.0, "text": "Finally we review the reporting export options."},
    {"start": 10.0, "end": 12.0, "text": "Exports can be scheduled daily or triggered manually."},
]


@pytest.fixture(scope="session")
def _has_ffmpeg() -> bool:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not on PATH")
    return True


@pytest.fixture
def test_video(_has_ffmpeg, tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("media")
    path = d / "test_video.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=5:duration=12",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=12",
            "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac",
            str(path), "-loglevel", "error",
        ],
        check=True,
    )
    return path


@pytest.fixture
def test_audio(_has_ffmpeg, tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("media")
    path = d / "test_audio.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=440:duration=12",
         str(path), "-loglevel", "error"],
        check=True,
    )
    return path
