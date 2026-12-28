"""Runtime detection helpers stay host-agnostic and honor environment overrides."""

import os
from pathlib import Path

from hardware import (
    detect_audio_source,
    detect_primary_video_device,
    detect_secondary_video_device,
    detect_usb_mobile_device,
    list_v4l2_nodes,
)


def test_primary_video_device_honors_env(monkeypatch):
    monkeypatch.setenv("CAM_PRIMARY_VIDEO_DEVICE", "/dev/video-test-primary")
    assert detect_primary_video_device() == "/dev/video-test-primary"


def test_secondary_video_device_honors_env(monkeypatch):
    monkeypatch.setenv("CAM_SECONDARY_VIDEO_DEVICE", "/dev/video-test-secondary")
    assert detect_secondary_video_device() == "/dev/video-test-secondary"


def test_audio_source_honors_env(monkeypatch):
    monkeypatch.setenv("CAM_AUDIO_DEVICE", "runtime-input")
    assert detect_audio_source() == "runtime-input"


def test_v4l2_listing_returns_existing_nodes_only():
    for node in list_v4l2_nodes():
        assert Path(node).exists()
        assert Path(node).name.startswith("video")


def test_usb_detection_returns_runtime_tuple():
    attached, vid, pid = detect_usb_mobile_device()
    assert isinstance(attached, bool)
    assert isinstance(vid, str)
    assert isinstance(pid, str)


def test_repository_sources_do_not_store_personal_identifiers():
    repo_root = Path(__file__).resolve().parent.parent
    skip_dirs = {".git", ".pytest_cache", "__pycache__", ".venv", "tests"}
    email_hits = []
    path_hits = []
    private_ip_hits = []
    mac_hits = []

    import re

    email_re = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    mac_re = re.compile(r"\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b")
    private_ip_re = re.compile(
        r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3})\b"
    )
    local_path_markers = ("/media/", "/mnt/", "/home/", "/Users/")

    for path in repo_root.rglob("*"):
        if any(part in skip_dirs for part in path.parts) or not path.is_file() or path.is_symlink():
            continue
        if path.suffix.lower() not in {".py", ".sh", ".md", ".ini", ".txt", ".json", ".yml", ".yaml"}:
            continue
        text = path.read_text(errors="ignore")
        rel = str(path.relative_to(repo_root))
        if email_re.search(text):
            email_hits.append(rel)
        if mac_re.search(text):
            mac_hits.append(rel)
        if private_ip_re.search(text):
            private_ip_hits.append(rel)
        for marker in local_path_markers:
            if marker in text:
                path_hits.append(f"{rel}:{marker}")

    assert email_hits == []
    assert mac_hits == []
    assert private_ip_hits == []
    assert path_hits == []
