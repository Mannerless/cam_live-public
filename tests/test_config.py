"""Configuration defaults must stay portable and free of host-specific paths."""

from pathlib import Path

from config import BASE_DIR, DEFAULT_CONFIG, EVENTS_DIR, LOGS_DIR, RECORDINGS_DIR, SNAPSHOTS_DIR


def test_default_storage_dirs_are_repo_relative():
    assert SNAPSHOTS_DIR == BASE_DIR / "snapshots"
    assert EVENTS_DIR == BASE_DIR / "events"
    assert LOGS_DIR == BASE_DIR / "logs"
    assert RECORDINGS_DIR == BASE_DIR / "recordings"
    assert DEFAULT_CONFIG.snapshots_dir == SNAPSHOTS_DIR
    assert DEFAULT_CONFIG.events_dir == EVENTS_DIR
    assert DEFAULT_CONFIG.logs_dir == LOGS_DIR
    assert DEFAULT_CONFIG.recordings_dir == RECORDINGS_DIR


def test_default_storage_dirs_are_real_directories():
    for directory in (SNAPSHOTS_DIR, EVENTS_DIR, LOGS_DIR, RECORDINGS_DIR):
        assert directory.is_dir()
        assert not directory.is_symlink()


def test_default_audio_device_is_runtime_resolved():
    assert DEFAULT_CONFIG.audio.device
    assert DEFAULT_CONFIG.audio.fallback_device == "default"


def test_mobile_camera_defaults_are_not_pinned_to_one_host():
    assert DEFAULT_CONFIG.s24_camera.usb_vendor_id == ""
    assert DEFAULT_CONFIG.s24_camera.usb_product_ids == []
    assert DEFAULT_CONFIG.s24_camera.preferred_uvc_device == ""


def test_repo_contains_no_absolute_symlinks():
    repo_root = Path(__file__).resolve().parent.parent
    for path in repo_root.rglob("*"):
        if ".git" in path.parts or path.name == ".git":
            continue
        if path.is_symlink():
            target = Path(path.readlink())
            assert not target.is_absolute(), f"{path} -> {target}"
