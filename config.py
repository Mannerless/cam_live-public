"""Configuration settings for the Multi-Camera Pipeline and Active Feed Monitor."""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any

from hardware import detect_audio_source, detect_primary_video_device, env_value

BASE_DIR = Path(__file__).resolve().parent


def _dir_from_env(env_name: str, default: Path) -> Path:
    """Resolve an operational directory from an optional environment override."""
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return default
    return Path(raw).expanduser()


SNAPSHOTS_DIR = _dir_from_env("CAM_SNAPSHOTS_DIR", BASE_DIR / "snapshots")
EVENTS_DIR = _dir_from_env("CAM_EVENTS_DIR", BASE_DIR / "events")
LOGS_DIR = _dir_from_env("CAM_LOGS_DIR", BASE_DIR / "logs")
RECORDINGS_DIR = _dir_from_env("CAM_RECORDINGS_DIR", BASE_DIR / "recordings")

# Ensure all operational directories exist
for directory in (SNAPSHOTS_DIR, EVENTS_DIR, LOGS_DIR, RECORDINGS_DIR):
    directory.mkdir(parents=True, exist_ok=True)


@dataclass
class CameraConfig:
    device_id: str
    name: str
    v4l2_path: str = ""
    width: int = 1280
    height: int = 720
    fps: int = 30
    fourcc: str = "MJPG"
    auto_reconnect: bool = True
    reconnect_interval_sec: float = 2.0


@dataclass
class S24Config:
    name: str = field(default_factory=lambda: env_value("CAM_MOBILE_CAMERA_NAME", "USB Mobile Camera"))
    usb_vendor_id: str = field(default_factory=lambda: env_value("CAM_USB_VENDOR_ID"))
    usb_product_ids: List[str] = field(
        default_factory=lambda: [
            item.strip()
            for item in env_value("CAM_USB_PRODUCT_IDS").split(",")
            if item.strip()
        ]
    )
    preferred_uvc_device: str = field(default_factory=lambda: env_value("CAM_SECONDARY_VIDEO_DEVICE"))
    adb_camera_url: str = field(
        default_factory=lambda: env_value("CAM_ADB_CAMERA_URL", "http://127.0.0.1:8080/shot.jpg")
    )
    adb_forward_ports: List[int] = field(default_factory=lambda: [8080, 4747, 8081])
    width: int = 1280
    height: int = 720
    fps: int = 15
    screencap_poll_interval_sec: float = 0.5


@dataclass
class NightVisionConfig:
    default_mode: str = "OFF"  # OFF, GREEN_PHOSPHOR, THERMAL_IRONBOW, IR_GRAYSCALE, HIGH_GAIN
    auto_engage: bool = True
    low_light_threshold: float = 35.0  # Mean luminance below which night mode is engaged
    clahe_clip_limit: float = 3.0
    clahe_tile_grid_size: tuple = (8, 8)
    gain_multiplier: float = 2.2
    gamma: float = 0.65  # < 1.0 brightens shadows


@dataclass
class MonitorConfig:
    poll_fps: float = 10.0
    motion_var_threshold: float = 24.0
    motion_min_contour_area: int = 800
    motion_score_threshold: float = 0.015  # 1.5% of frame area moving
    presence_persistence_frames: int = 3
    event_cooldown_sec: float = 5.0
    keep_events_max: int = 200
    snapshot_interval_sec: float = 1.0


@dataclass
class WebConfig:
    host: str = os.getenv("CAM_HOST", "0.0.0.0")
    port: int = int(os.getenv("CAM_PORT", "8088"))
    debug: bool = False
    mjpeg_quality: int = 75
    stream_width: int = 854
    stream_height: int = 480


@dataclass
class AudioConfig:
    enabled: bool = True
    device: str = field(default_factory=detect_audio_source)
    fallback_device: str = "default"
    codec: str = "aac"
    bitrate: str = "128k"
    sample_rate: int = 48000
    channels: int = 2
    segment_duration_sec: int = 900
    recordings_dir: Path = RECORDINGS_DIR


@dataclass
class AppConfig:
    laptop_camera: CameraConfig = field(
        default_factory=lambda: CameraConfig(
            device_id="laptop",
            name="Laptop Built-in HD Camera",
            v4l2_path=env_value("CAM_PRIMARY_VIDEO_DEVICE") or detect_primary_video_device(),
            width=1280,
            height=720,
            fps=30,
        )
    )
    s24_camera: S24Config = field(default_factory=S24Config)
    night_vision: NightVisionConfig = field(default_factory=NightVisionConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    web: WebConfig = field(default_factory=WebConfig)
    snapshots_dir: Path = SNAPSHOTS_DIR
    events_dir: Path = EVENTS_DIR
    logs_dir: Path = LOGS_DIR
    recordings_dir: Path = RECORDINGS_DIR
    activity_log_path: Path = LOGS_DIR / "activity.log"
    events_jsonl_path: Path = LOGS_DIR / "events.jsonl"


DEFAULT_CONFIG = AppConfig()

