"""Runtime hardware and environment detection.

Device nodes, USB cameras, and audio sources are discovered on the machine
where the process starts. Optional environment variables can pin a value,
but the repository never stores host-specific identifiers.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple


_VIDEO_NODE_RE = re.compile(r"^video(\d+)$")
_USB_ID_RE = re.compile(r"ID\s+([0-9a-fA-F]{4}):([0-9a-fA-F]{4})")
_MOBILE_USB_HINTS = (
    "android",
    "adb",
    "mtp",
    "phone",
    "galaxy",
    "pixel",
    "xiaomi",
    "oneplus",
    "motorola",
    "samsung",
)


def env_value(name: str, default: str = "") -> str:
    raw = os.getenv(name, "").strip()
    return raw if raw else default


def list_v4l2_nodes() -> List[str]:
    """Return existing /dev/videoN capture nodes, sorted by index."""
    nodes: List[Tuple[int, str]] = []
    dev_dir = Path("/dev")
    if not dev_dir.exists():
        return []
    for path in dev_dir.iterdir():
        match = _VIDEO_NODE_RE.match(path.name)
        if match:
            nodes.append((int(match.group(1)), str(path)))
    return [node for _, node in sorted(nodes)]


def _by_id_targets() -> List[Tuple[str, str]]:
    by_id = Path("/dev/v4l/by-id")
    if not by_id.exists():
        return []
    entries: List[Tuple[str, str]] = []
    for path in sorted(by_id.iterdir()):
        name = path.name.lower()
        if "index1" in name or "meta" in name:
            continue
        try:
            target = str(path.resolve())
        except OSError:
            continue
        entries.append((name, target))
    return entries


def detect_primary_video_device() -> str:
    """Pick the local primary camera from env override or runtime V4L2 scan."""
    override = env_value("CAM_PRIMARY_VIDEO_DEVICE")
    if override:
        return override

    for name, target in _by_id_targets():
        if any(hint in name for hint in ("android", "phone", "galaxy")):
            continue
        if Path(target).exists():
            return target

    nodes = list_v4l2_nodes()
    return nodes[0] if nodes else ""


def detect_secondary_video_device(exclude: Optional[Iterable[str]] = None) -> Optional[str]:
    """Pick a USB/mobile UVC camera that is not the primary local camera."""
    override = env_value("CAM_SECONDARY_VIDEO_DEVICE")
    if override:
        return override

    excluded = {item for item in (exclude or []) if item}
    primary = detect_primary_video_device()
    if primary:
        excluded.add(primary)

    for name, target in _by_id_targets():
        if target in excluded:
            continue
        if any(hint in name for hint in ("android", "samsung", "webcam", "phone", "uvc")):
            return target

    for node in list_v4l2_nodes():
        if node not in excluded and Path(node).exists():
            return node
    return None


def detect_usb_mobile_device() -> Tuple[bool, str, str]:
    """Detect an attached mobile USB device without stored vendor/product IDs."""
    vendor_filter = env_value("CAM_USB_VENDOR_ID").lower()
    product_filters = {
        item.strip().lower()
        for item in env_value("CAM_USB_PRODUCT_IDS").split(",")
        if item.strip()
    }

    try:
        result = subprocess.run(["lsusb"], capture_output=True, text=True, timeout=2)
    except Exception:
        return False, "", ""

    for line in result.stdout.splitlines():
        lowered = line.lower()
        match = _USB_ID_RE.search(line)
        vid = match.group(1).lower() if match else ""
        pid = match.group(2).lower() if match else ""

        if vendor_filter and vid != vendor_filter:
            continue
        if product_filters and pid not in product_filters:
            continue
        if vendor_filter or any(hint in lowered for hint in _MOBILE_USB_HINTS):
            return True, vid, pid or "unknown"
    return False, "", ""


def detect_audio_source() -> str:
    """Resolve the capture source from env override or the host default input."""
    override = env_value("CAM_AUDIO_DEVICE")
    if override:
        return override

    try:
        result = subprocess.run(
            ["pactl", "get-default-source"],
            capture_output=True,
            text=True,
            timeout=1,
        )
        source = result.stdout.strip()
        if result.returncode == 0 and source:
            return source
    except Exception:
        pass

    try:
        result = subprocess.run(
            ["pactl", "list", "sources", "short"],
            capture_output=True,
            text=True,
            timeout=1,
        )
        for line in result.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 2 and not parts[1].endswith(".monitor"):
                return parts[1]
    except Exception:
        pass

    return "default"


def excluded_video_nodes(extra: Optional[Sequence[str]] = None) -> List[str]:
    nodes = [detect_primary_video_device()]
    if extra:
        nodes.extend(extra)
    return [node for node in nodes if node]
