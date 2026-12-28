"""Multi-Camera Capture Pipeline.

Unified abstraction for V4L2 cameras (Laptop webcam, Android 14 UVC Webcam, USB IR cameras)
and ADB-connected Android devices (Galaxy S24+), with automated hotplug and status tracking.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
import subprocess
import threading
import time
from typing import Optional, Tuple, Dict, Any, List
from pathlib import Path

import cv2
import numpy as np

from config import CameraConfig, S24Config
from hardware import (
    detect_primary_video_device,
    detect_secondary_video_device,
    detect_usb_mobile_device,
)
from night_vision import NightVisionProcessor, NightVisionMode


class CameraStatus(str, Enum):
    DISCONNECTED = "DISCONNECTED"
    CONNECTING = "CONNECTING"
    STREAMING = "STREAMING"
    STANDBY_USB_MTP = "STANDBY_USB_MTP"
    STANDBY_ADB_OFF = "STANDBY_ADB_OFF"
    ERROR = "ERROR"


@dataclass
class CameraMetrics:
    camera_id: str
    name: str
    status: CameraStatus
    fps: float = 0.0
    resolution: Tuple[int, int] = (0, 0)
    frame_count: int = 0
    dropped_frames: int = 0
    last_frame_time: float = 0.0
    connection_info: str = ""
    is_low_light: bool = False
    luminance: float = 0.0
    error_message: str = ""


class BaseCameraSource(ABC):
    """Abstract thread-safe camera source providing continuous frame acquisition."""

    def __init__(self, camera_id: str, name: str):
        self.camera_id = camera_id
        self.name = name
        self.metrics = CameraMetrics(camera_id=camera_id, name=name, status=CameraStatus.DISCONNECTED)
        self.night_processor = NightVisionProcessor()

        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_processed: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None

        # Performance calculation helpers
        self._fps_window: List[float] = []
        self._max_fps_window = 20

    @abstractmethod
    def _open_device(self) -> bool:
        """Initializes and opens the camera hardware or stream."""
        pass

    @abstractmethod
    def _read_raw_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Reads one raw frame from the device."""
        pass

    @abstractmethod
    def _close_device(self) -> None:
        """Closes the camera device and cleans up resources."""
        pass

    def start(self) -> None:
        """Starts the background capture loop."""
        if self._running:
            return
        self._running = True
        self.metrics.status = CameraStatus.CONNECTING
        self._worker_thread = threading.Thread(
            target=self._capture_loop, name=f"CapThread-{self.camera_id}", daemon=True
        )
        self._worker_thread.start()

    def stop(self) -> None:
        """Gracefully terminates background capture and releases resources."""
        self._running = False
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=2.0)
        self._close_device()
        with self._lock:
            self.metrics.status = CameraStatus.DISCONNECTED

    def _capture_loop(self) -> None:
        """Continuous frame acquisition thread."""
        while self._running:
            if not self._open_device():
                time.sleep(1.0)
                continue

            last_read = time.time()
            consecutive_errors = 0

            while self._running:
                loop_start = time.time()
                ret, frame = self._read_raw_frame()

                if not ret or frame is None or frame.size == 0:
                    consecutive_errors += 1
                    self.metrics.dropped_frames += 1
                    if consecutive_errors > 30:
                        self.metrics.status = CameraStatus.ERROR
                        self.metrics.error_message = "Excessive consecutive frame read failures"
                        break
                    time.sleep(0.05)
                    continue

                consecutive_errors = 0
                now = time.time()
                elapsed = now - last_read
                last_read = now

                if elapsed > 0:
                    self._fps_window.append(1.0 / elapsed)
                    if len(self._fps_window) > self._max_fps_window:
                        self._fps_window.pop(0)
                    current_fps = sum(self._fps_window) / len(self._fps_window)
                else:
                    current_fps = 0.0

                # Process night vision / IR enhancement if active
                enhanced_frame, nv_metrics = self.night_processor.process(frame)

                with self._lock:
                    self._latest_frame = frame
                    self._latest_frame_processed = enhanced_frame
                    # Preserve STANDBY or special statuses if set by subclass
                    if not (isinstance(self.metrics.status, CameraStatus) and self.metrics.status.value.startswith("STANDBY")):
                        self.metrics.status = CameraStatus.STREAMING
                    self.metrics.fps = round(current_fps, 1)
                    self.metrics.resolution = (frame.shape[1], frame.shape[0])
                    self.metrics.frame_count += 1
                    self.metrics.last_frame_time = now
                    self.metrics.is_low_light = nv_metrics.get("is_low_light", False)
                    self.metrics.luminance = nv_metrics.get("luminance", 0.0)
                    self.metrics.error_message = ""

                # Yield briefly if reading too fast (cap at ~30 FPS to prevent CPU thrashing)
                duration = time.time() - loop_start
                if duration < 0.033:
                    time.sleep(0.033 - duration)

            self._close_device()
            if self._running:
                time.sleep(1.0)

    def get_frame(self, apply_night_vision: bool = True) -> Tuple[bool, Optional[np.ndarray], CameraMetrics]:
        """Returns the most recent frame and current camera metrics."""
        with self._lock:
            frame = self._latest_frame_processed if apply_night_vision else self._latest_frame
            ret = frame is not None
            # Return copy of metrics
            metrics = CameraMetrics(
                camera_id=self.metrics.camera_id,
                name=self.metrics.name,
                status=self.metrics.status,
                fps=self.metrics.fps,
                resolution=self.metrics.resolution,
                frame_count=self.metrics.frame_count,
                dropped_frames=self.metrics.dropped_frames,
                last_frame_time=self.metrics.last_frame_time,
                connection_info=self.metrics.connection_info,
                is_low_light=self.metrics.is_low_light,
                luminance=self.metrics.luminance,
                error_message=self.metrics.error_message,
            )
            return ret, (frame.copy() if ret else None), metrics

    def set_night_mode(self, mode: NightVisionMode) -> None:
        """Sets the Night Vision / IR filter mode."""
        self.night_processor.set_mode(mode)


class V4L2Camera(BaseCameraSource):
    """Direct Linux Video4Linux2 device capture for Laptop Webcam & UVC feeds."""

    def __init__(self, config: CameraConfig):
        super().__init__(camera_id=config.device_id, name=config.name)
        self.config = config
        self._cap: Optional[cv2.VideoCapture] = None

    def _resolve_device_path(self) -> str:
        configured = (self.config.v4l2_path or "").strip()
        if configured and Path(configured).exists():
            return configured
        detected = detect_primary_video_device()
        if detected:
            self.config.v4l2_path = detected
        return detected

    def _open_device(self) -> bool:
        device_path = self._resolve_device_path()
        if not device_path or not Path(device_path).exists():
            with self._lock:
                self.metrics.status = CameraStatus.DISCONNECTED
                self.metrics.connection_info = "No local V4L2 camera detected"
            return False

        with self._lock:
            self.metrics.status = CameraStatus.CONNECTING
            self.metrics.connection_info = f"Opening {device_path}"

        try:
            self._cap = cv2.VideoCapture(device_path, cv2.CAP_V4L2)
            if not self._cap.isOpened():
                with self._lock:
                    self.metrics.status = CameraStatus.ERROR
                    self.metrics.connection_info = f"Failed to open {device_path}"
                return False

            # Set FourCC compression format
            if self.config.fourcc == "MJPG":
                self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc("M", "J", "P", "G"))
            elif self.config.fourcc == "YUYV":
                self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc("Y", "U", "Y", "V"))

            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
            self._cap.set(cv2.CAP_PROP_FPS, self.config.fps)

            actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self._cap.get(cv2.CAP_PROP_FPS)

            with self._lock:
                self.metrics.status = CameraStatus.STREAMING
                self.metrics.connection_info = f"{device_path} ({actual_w}x{actual_h} @ {actual_fps:.0f}fps)"

            return True

        except Exception as e:
            with self._lock:
                self.metrics.status = CameraStatus.ERROR
                self.metrics.error_message = str(e)
            return False

    def _read_raw_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._cap is None or not self._cap.isOpened():
            return False, None
        return self._cap.read()

    def _close_device(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None


class ADBCamera(BaseCameraSource):
    """Samsung Galaxy S24+ USB camera pipeline.

    Supports:
    1. Android 14 UVC Webcam mode (dynamic detection of /dev/video* UVC nodes).
    2. ADB Port-Forwarded stream (IP Webcam, DroidCam, or RTSP/HTTP endpoints).
    3. ADB Direct frame polling (via adb exec-out screencap).
    4. USB MTP standby notification with real-time tactical status generation and hotplug polling.
    """

    def __init__(self, config: S24Config):
        super().__init__(camera_id="s24", name=config.name)
        self.config = config
        self._active_backend: Optional[str] = None  # "uvc", "http", "screencap", or "standby"
        self._uvc_cap: Optional[cv2.VideoCapture] = None
        self._http_cap: Optional[cv2.VideoCapture] = None
        self._pulse_counter = 0
        self._last_probe_time = 0.0
        self._lens_facing: str = "rear"

    def set_lens_facing(self, facing: str) -> None:
        """Sets lens facing orientation ('rear' or 'front')."""
        with self._lock:
            self._lens_facing = "front" if facing.lower() == "front" else "rear"
            tag = "FRONT LENS" if self._lens_facing == "front" else "REAR LENS"
            info = self.metrics.connection_info.split(" [")[0]
            self.metrics.connection_info = f"{info} [{tag}]"
            try:
                if self._check_adb_status()[0]:
                    subprocess.run(["adb", "shell", "input", "keyevent", "27"], capture_output=True, timeout=0.5)
            except Exception:
                pass

    @staticmethod
    def _check_port_open(host: str, port: int, timeout: float = 0.2) -> bool:
        """Fast non-blocking check to determine if an HTTP stream port is listening."""
        import socket
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except Exception:
            return False

    def _ensure_adb_forwarding(self) -> None:
        """Configures ADB port forwarding for common Android camera endpoints."""
        for port in self.config.adb_forward_ports:
            try:
                subprocess.run(
                    ["adb", "forward", f"tcp:{port}", f"tcp:{port}"],
                    capture_output=True,
                    timeout=1.0,
                )
            except Exception:
                pass

    def _check_usb_presence(self) -> Tuple[bool, str, str]:
        """Detect a physically attached mobile USB device at runtime."""
        attached, vid, pid = detect_usb_mobile_device()
        if not attached:
            return False, "", ""
        if self.config.usb_vendor_id and vid and vid != self.config.usb_vendor_id.lower():
            return False, "", ""
        if self.config.usb_product_ids and pid and pid not in {item.lower() for item in self.config.usb_product_ids}:
            return False, "", ""
        return True, vid, pid

    def _find_uvc_device(self) -> Optional[str]:
        """Scan for a USB/mobile UVC node that is not the primary local camera."""
        preferred = (self.config.preferred_uvc_device or "").strip()
        if preferred and Path(preferred).exists():
            return preferred
        return detect_secondary_video_device(exclude=[detect_primary_video_device()])

    def _check_adb_status(self) -> Tuple[bool, str]:
        """Checks adb devices to see if device is connected and authorized."""
        try:
            res = subprocess.run(["adb", "devices", "-l"], capture_output=True, text=True, timeout=2)
            lines = [line.strip() for line in res.stdout.splitlines() if line.strip() and not line.startswith("List of")]
            if lines:
                return True, lines[0]
        except Exception:
            pass
        return False, ""

    def _open_device(self) -> bool:
        # Step 1: Check if UVC mode is active on S24+
        uvc_node = self._find_uvc_device()
        if uvc_node:
            try:
                cap = cv2.VideoCapture(uvc_node, cv2.CAP_V4L2)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc("M", "J", "P", "G"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
                    # Verify read to ensure it's not a metadata node
                    ret, test_frame = cap.read()
                    if ret and test_frame is not None:
                        self._uvc_cap = cap
                        self._active_backend = "uvc"
                        with self._lock:
                            self.metrics.status = CameraStatus.STREAMING
                            self.metrics.connection_info = f"UVC Webcam Mode ({uvc_node})"
                        return True
                    cap.release()
            except Exception:
                pass

        # Step 2: Check if ADB is connected and has forwarded camera ports
        adb_connected, adb_info = self._check_adb_status()
        if adb_connected:
            self._ensure_adb_forwarding()
            for port in self.config.adb_forward_ports:
                if self._check_port_open("127.0.0.1", port):
                    try:
                        cap = cv2.VideoCapture(f"http://127.0.0.1:{port}/video")
                        if cap.isOpened():
                            ret, test_frame = cap.read()
                            if ret and test_frame is not None:
                                self._http_cap = cap
                                self._active_backend = "http"
                                with self._lock:
                                    self.metrics.status = CameraStatus.STREAMING
                                    self.metrics.connection_info = f"ADB Stream (port {port})"
                                return True
                            cap.release()
                    except Exception:
                        pass

            # Direct ADB screencap mode
            self._active_backend = "screencap"
            with self._lock:
                self.metrics.status = CameraStatus.STREAMING
                self.metrics.connection_info = f"ADB Direct Screen/Camera ({adb_info.split()[0]})"
            return True

        # Step 3: Device is plugged in via USB but in MTP or waiting mode
        usb_attached, vid, pid = self._check_usb_presence()
        if usb_attached:
            self._active_backend = "standby"
            with self._lock:
                self.metrics.status = CameraStatus.STANDBY_USB_MTP
                self.metrics.connection_info = f"USB Connected ({vid}:{pid} MTP Mode)"
            return True

        # Not attached at all
        with self._lock:
            self.metrics.status = CameraStatus.DISCONNECTED
            self.metrics.connection_info = "S24+ Not Detected on USB"
        return False

    def probe_and_upgrade(self) -> Optional[str]:
        """Probes for hotplugged UVC or ADB transitions from standby/screencap."""
        if self._active_backend in ("standby", "screencap", None):
            # Check if UVC appeared
            uvc_node = self._find_uvc_device()
            if uvc_node and self._active_backend != "uvc":
                self._close_device()
                if self._open_device() and self._active_backend == "uvc":
                    return "uvc"
            elif self._active_backend == "standby":
                adb_conn, _ = self._check_adb_status()
                if adb_conn:
                    self._close_device()
                    if self._open_device() and self._active_backend in ("http", "screencap"):
                        return self._active_backend
        return None

    def _read_raw_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        now = time.time()

        if self._active_backend == "uvc" and self._uvc_cap:
            ret, frame = self._uvc_cap.read()
            if ret and frame is not None:
                if self._lens_facing == "front":
                    frame = cv2.flip(frame, 1)
                return True, frame
            # UVC disconnected or failed
            return False, None

        elif self._active_backend == "http" and self._http_cap:
            ret, frame = self._http_cap.read()
            if ret and frame is not None:
                if self._lens_facing == "front":
                    frame = cv2.flip(frame, 1)
                return True, frame
            return False, None

        elif self._active_backend == "screencap":
            # Periodically check if UVC or HTTP stream became available
            if now - self._last_probe_time > 4.0:
                self._last_probe_time = now
                if self.probe_and_upgrade() in ("uvc", "http"):
                    return self._read_raw_frame()

            try:
                cmd = ["adb", "exec-out", "screencap", "-p"]
                res = subprocess.run(cmd, capture_output=True, timeout=1.5)
                if res.returncode == 0 and len(res.stdout) > 100:
                    arr = np.frombuffer(res.stdout, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is not None:
                        # Resize to standard height for monitoring
                        h, w = frame.shape[:2]
                        target_h = self.config.height
                        target_w = int(w * (target_h / h))
                        frame = cv2.resize(frame, (target_w, target_h))
                        if self._lens_facing == "front":
                            frame = cv2.flip(frame, 1)
                        time.sleep(self.config.screencap_poll_interval_sec)
                        return True, frame
            except Exception:
                pass
            return False, None

        elif self._active_backend == "standby":
            # Periodically probe for hotplug transitions (Webcam mode or ADB) or unplug
            if now - self._last_probe_time > 1.5:
                self._last_probe_time = now

                # 1. Check if unplugged
                usb_attached, _, _ = self._check_usb_presence()
                if not usb_attached:
                    self._close_device()
                    return False, None

                # 2. Check if user engaged Webcam mode or ADB
                upgraded = self.probe_and_upgrade()
                if upgraded:
                    # Successfully upgraded to live sensor; read immediate frame
                    return self._read_raw_frame()

            # Generate tactical informative status frame
            frame = self._render_standby_frame()
            time.sleep(0.3)
            return True, frame

        return False, None

    def _render_standby_frame(self) -> np.ndarray:
        """Renders an informative real-time HUD standby frame with connection instructions."""
        w, h = self.config.width, self.config.height
        frame = np.zeros((h, w, 3), dtype=np.uint8)

        # Background grid pattern
        grid_color = (25, 30, 40)
        for x in range(0, w, 40):
            cv2.line(frame, (x, 0), (x, h), grid_color, 1)
        for y in range(0, h, 40):
            cv2.line(frame, (0, y), (w, y), grid_color, 1)

        self._pulse_counter = (self._pulse_counter + 1) % 40
        pulse_alpha = 0.5 + 0.5 * np.sin(self._pulse_counter * np.pi / 20.0)
        pulse_color = (int(40 * pulse_alpha), int(160 * pulse_alpha), int(255 * pulse_alpha))

        # Title Card
        cv2.putText(frame, "SAMSUNG GALAXY S24+ // USB DETECTED", (60, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 255), 2)
        cv2.putText(frame, "STATUS: STANDBY (USB MTP MODE)", (60, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.8, pulse_color, 2)

        # Instruction Box
        cv2.rectangle(frame, (50, 190), (w - 50, h - 80), (45, 55, 70), 2)
        cv2.putText(frame, "[HOW TO ENGAGE LIVE VIDEO FEED]:", (80, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        cv2.putText(frame, "1. Android 14 Native UVC Webcam Mode (Zero Latency):", (80, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 230, 120), 2)
        cv2.putText(frame, "   - Pull down notification drawer on your S24+", (100, 325), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        cv2.putText(frame, "   - Tap 'Charging this device via USB' / 'USB Settings'", (100, 355), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        cv2.putText(frame, "   - Select 'Webcam' -> Stream auto-engages instantly on /dev/video*", (100, 385), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        cv2.putText(frame, "2. ADB Camera Stream Mode:", (80, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (100, 200, 255), 2)
        cv2.putText(frame, "   - Enable 'USB Debugging' in Settings -> Developer Options", (100, 475), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        cv2.putText(frame, "   - Accept RSA authorization prompt on phone screen", (100, 505), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        ts = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        cv2.putText(frame, f"POLLING HARDWARE BUS 001 DEV 014 | {ts}", (60, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1)

        return frame

    def _close_device(self) -> None:
        if self._uvc_cap is not None:
            try:
                self._uvc_cap.release()
            except Exception:
                pass
            self._uvc_cap = None

        if self._http_cap is not None:
            try:
                self._http_cap.release()
            except Exception:
                pass
            self._http_cap = None

        self._active_backend = None


class DedicatedIRCamera(BaseCameraSource):
    """Night Vision / IR Camera Pipeline.

    Can bind to a physical second/third camera device node or mirror an existing camera
    with hardware/software IR Night Vision tuning.
    """

    def __init__(self, source_camera: Optional[BaseCameraSource] = None, physical_v4l2_node: Optional[str] = None):
        super().__init__(camera_id="ir", name="Night Vision / IR Feed")
        self.source_camera = source_camera
        self.physical_v4l2_node = physical_v4l2_node
        self._v4l2_cap: Optional[cv2.VideoCapture] = None
        self._last_source_frame_time: float = 0.0
        # Default dedicated IR camera to GREEN_PHOSPHOR or THERMAL_IRONBOW
        self.night_processor.set_mode(NightVisionMode.GREEN_PHOSPHOR)

    def _open_device(self) -> bool:
        if self.physical_v4l2_node and Path(self.physical_v4l2_node).exists():
            try:
                cap = cv2.VideoCapture(self.physical_v4l2_node, cv2.CAP_V4L2)
                if cap.isOpened():
                    self._v4l2_cap = cap
                    with self._lock:
                        self.metrics.status = CameraStatus.STREAMING
                        self.metrics.connection_info = f"Physical IR Node ({self.physical_v4l2_node})"
                    return True
            except Exception:
                pass

        if self.source_camera is not None:
            with self._lock:
                self.metrics.status = CameraStatus.STREAMING
                self.metrics.connection_info = f"Virtual IR Stream (source: {self.source_camera.name})"
            return True

        with self._lock:
            self.metrics.status = CameraStatus.DISCONNECTED
            self.metrics.connection_info = "No physical IR node or parent camera source configured"
        return False

    def _read_raw_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._v4l2_cap and self._v4l2_cap.isOpened():
            return self._v4l2_cap.read()

        if self.source_camera is not None:
            ret, frame, src_metrics = self.source_camera.get_frame(apply_night_vision=False)
            if ret and frame is not None:
                # Frame pacing: if this is the exact same frame, yield briefly to avoid spinning at 100 FPS
                if src_metrics.last_frame_time == self._last_source_frame_time:
                    time.sleep(0.015)
                    return True, frame
                self._last_source_frame_time = src_metrics.last_frame_time
                return True, frame
            time.sleep(0.05)
            return False, None

        return False, None

    def _close_device(self) -> None:
        if self._v4l2_cap is not None:
            try:
                self._v4l2_cap.release()
            except Exception:
                pass
            self._v4l2_cap = None
