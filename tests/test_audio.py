"""Unit tests for Silent Background Audio Recording Engine and Audio API Endpoints."""

import json
import os
import sys
import tempfile
from pathlib import Path
import pytest

from config import AudioConfig, AppConfig, DEFAULT_CONFIG
from audio_recorder import AudioRecorder
from manager import CameraManager
from web_dashboard import create_app


def test_audioop_not_imported():
    """Python 3.13 deprecation invariant: Ensure naked audioop is never imported."""
    assert "audioop" not in sys.modules
    import audio_recorder
    assert "audioop" not in dir(audio_recorder)


def test_audio_recorder_init():
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = AudioConfig(recordings_dir=Path(tmpdir))
        recorder = AudioRecorder(cfg)
        status = recorder.get_status()

        assert status["recording"] is False
        assert status["silent_mode"] is True
        assert status["device"] == cfg.device
        assert status["codec"] == "aac"
        assert status["recordings_dir"] == str(Path(tmpdir).resolve())


def test_audio_recorder_list_recordings():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        cfg = AudioConfig(recordings_dir=tmp_path)
        recorder = AudioRecorder(cfg)

        # Initially empty
        assert recorder.list_recordings() == []

        # Create dummy m4a files
        f1 = tmp_path / "audio_2026-09-20_20-00-00.m4a"
        f1.write_bytes(b"dummy audio data 12345")
        f2 = tmp_path / "audio_2026-09-20_20-15-00.m4a"
        f2.write_bytes(b"dummy audio data 67890abcdef")

        recordings = recorder.list_recordings()
        assert len(recordings) == 2
        # Verify ordering (newest first)
        assert recordings[0]["filename"] == "audio_2026-09-20_20-15-00.m4a"
        assert recordings[0]["size_bytes"] == len(b"dummy audio data 67890abcdef")
        assert "created_time" in recordings[0]


def test_audio_api_endpoints():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        app_cfg = AppConfig(
            audio=AudioConfig(recordings_dir=tmp_path),
            recordings_dir=tmp_path
        )
        manager = CameraManager(app_cfg)
        app = create_app(manager, app_cfg)
        app.config["TESTING"] = True

        with app.test_client() as client:
            # 1. Test /api/audio/status
            resp = client.get("/api/audio/status")
            assert resp.status_code == 200
            data = json.loads(resp.data)
            assert "recording" in data
            assert data["silent_mode"] is True

            # 2. Test /api/recordings (empty)
            resp = client.get("/api/recordings")
            assert resp.status_code == 200
            data = json.loads(resp.data)
            assert isinstance(data, list)
            assert len(data) == 0

            # 3. Create dummy recording and fetch /api/recordings & /recordings/<file>
            test_file = tmp_path / "audio_test_sample.m4a"
            test_file.write_bytes(b"\x00\x00\x00\x20ftypM4A ")

            resp = client.get("/api/recordings")
            assert resp.status_code == 200
            data = json.loads(resp.data)
            assert len(data) == 1
            assert data[0]["filename"] == "audio_test_sample.m4a"

            # 4. Test download / streaming route
            resp = client.get("/recordings/audio_test_sample.m4a")
            assert resp.status_code == 200
            assert resp.data == b"\x00\x00\x00\x20ftypM4A "

            # 5. Test index HTML contains Audio UI elements
            resp = client.get("/")
            assert resp.status_code == 200
            assert b"badge-audio" in resp.data
            assert b"audio-modal" in resp.data
            assert b"audio-player" in resp.data
