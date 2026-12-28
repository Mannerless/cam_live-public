"""Active Feed Monitor and Surveillance Watcher Service.

Continuously polls camera frames, calculates optical metrics (luminance, contrast, sharpness),
executes background subtraction for motion/presence detection, and logs timestamped events.
"""

from dataclasses import dataclass, field, asdict
from enum import Enum
import json
import logging
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np

from config import AppConfig, MonitorConfig, DEFAULT_CONFIG
from capture import BaseCameraSource, CameraMetrics, CameraStatus


class ActivityState(str, Enum):
    IDLE = "IDLE"
    MOTION_TRIGGERED = "MOTION_TRIGGERED"
    ACTIVE_PRESENCE = "ACTIVE_PRESENCE"
    SCENE_CHANGE = "SCENE_CHANGE"


@dataclass
class MotionDetectionResult:
    motion_score: float = 0.0  # Percentage of frame moving (0.0 to 1.0)
    has_motion: bool = False
    has_presence: bool = False
    bounding_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    luminance: float = 0.0
    contrast: float = 0.0
    sharpness: float = 0.0
    is_low_light: bool = False


@dataclass
class ActivityEvent:
    event_id: str
    timestamp: float
    iso_time: str
    camera_id: str
    camera_name: str
    event_type: str  # "MOTION_START", "PRESENCE_DETECTED", "MOTION_END", "LOW_LIGHT_ALERT", "DEVICE_DISCONNECT"
    motion_score: float
    luminance: float
    description: str
    snapshot_path: Optional[str] = None
    bounding_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)


class CameraFeedWatcher:
    """Per-camera motion analysis, presence tracking, and metric calculation engine."""

    def __init__(self, camera: BaseCameraSource, config: MonitorConfig):
        self.camera = camera
        self.config = config
        self.camera_id = camera.camera_id
        self.name = camera.name

        self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=self.config.motion_var_threshold, detectShadows=False
        )
        self._morph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

        self.state = ActivityState.IDLE
        self._consecutive_motion_frames = 0
        self._last_event_time = 0.0
        self._prev_luminance = 0.0
        self._warmup_frames = 15  # Ignore initial MOG2 background initialization frames
        self.latest_result = MotionDetectionResult()

    def analyze_frame(self, frame: np.ndarray) -> Tuple[MotionDetectionResult, Optional[str]]:
        """Processes a single frame for motion, presence, and environmental lighting shifts.

        Returns:
            Tuple of (MotionDetectionResult, event_description_if_triggered)
        """
        if frame is None or frame.size == 0:
            return MotionDetectionResult(), None

        h, w = frame.shape[:2]
        total_pixels = h * w

        # Convert to grayscale for fast analysis
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame

        # Downsample for motion processing efficiency
        scale_w = 400
        scale_h = max(1, int(h * (scale_w / w)))
        small_gray = cv2.resize(gray, (scale_w, scale_h))

        # Optical Metrics
        mean_lum = float(np.mean(small_gray))
        std_lum = float(np.std(small_gray))  # Contrast
        # Laplacian variance measures edge sharpness / focus
        laplacian_var = float(cv2.Laplacian(small_gray, cv2.CV_64F).var())
        is_low_light = mean_lum < 35.0

        # Background Subtraction
        fg_mask = self._bg_subtractor.apply(small_gray)

        # Warmup phase: allow MOG2 to model background without triggering false events on startup
        if self._warmup_frames > 0:
            self._warmup_frames -= 1
            self._prev_luminance = mean_lum
            result = MotionDetectionResult(
                motion_score=0.0,
                has_motion=False,
                has_presence=False,
                bounding_boxes=[],
                luminance=round(mean_lum, 2),
                contrast=round(std_lum, 2),
                sharpness=round(laplacian_var, 2),
                is_low_light=is_low_light,
            )
            self.latest_result = result
            return result, None
        # Clean noise via morphological open + dilate
        fg_clean = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self._morph_kernel)
        fg_clean = cv2.dilate(fg_clean, self._morph_kernel, iterations=2)

        # Count foreground moving pixels
        moving_pixels = cv2.countNonZero(fg_clean)
        motion_score = moving_pixels / (scale_w * scale_h)

        # Detect contours for bounding boxes and presence localization
        contours, _ = cv2.findContours(fg_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        scale_factor_x = w / scale_w
        scale_factor_y = h / scale_h

        bounding_boxes: List[Tuple[int, int, int, int]] = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            # Filter noise
            if area * (scale_factor_x * scale_factor_y) >= self.config.motion_min_contour_area:
                bx, by, bw, bh = cv2.boundingRect(cnt)
                # Scale back to original resolution
                orig_x = int(bx * scale_factor_x)
                orig_y = int(by * scale_factor_y)
                orig_w = int(bw * scale_factor_x)
                orig_h = int(bh * scale_factor_y)
                bounding_boxes.append((orig_x, orig_y, orig_w, orig_h))

        has_motion = motion_score >= self.config.motion_score_threshold and len(bounding_boxes) > 0

        # State transition tracking
        event_triggered: Optional[str] = None
        now = time.time()

        # Check for sudden scene change (lights on/off)
        if abs(mean_lum - self._prev_luminance) > 60.0 and self._prev_luminance > 0:
            event_triggered = f"Sudden illumination shift: luminance changed from {self._prev_luminance:.1f} to {mean_lum:.1f}"
            self.state = ActivityState.SCENE_CHANGE
        self._prev_luminance = mean_lum

        if has_motion:
            self._consecutive_motion_frames += 1
            if self._consecutive_motion_frames >= self.config.presence_persistence_frames:
                has_presence = True
                prev_state = self.state
                self.state = ActivityState.ACTIVE_PRESENCE
                if prev_state != ActivityState.ACTIVE_PRESENCE or (now - self._last_event_time) > self.config.event_cooldown_sec:
                    self._last_event_time = now
                    event_triggered = f"Active presence confirmed on {self.name} (motion: {motion_score * 100:.1f}%, {len(bounding_boxes)} targets)"
            else:
                has_presence = False
                prev_state = self.state
                self.state = ActivityState.MOTION_TRIGGERED
                if prev_state == ActivityState.IDLE or (now - self._last_event_time) > self.config.event_cooldown_sec:
                    self._last_event_time = now
                    event_triggered = f"Motion activity detected on {self.name} (motion: {motion_score * 100:.1f}%)"
        else:
            has_presence = False
            if self._consecutive_motion_frames > 0:
                self._consecutive_motion_frames = max(0, self._consecutive_motion_frames - 1)
            if self._consecutive_motion_frames == 0:
                self.state = ActivityState.IDLE

        result = MotionDetectionResult(
            motion_score=round(motion_score, 4),
            has_motion=has_motion,
            has_presence=has_presence,
            bounding_boxes=bounding_boxes,
            luminance=round(mean_lum, 2),
            contrast=round(std_lum, 2),
            sharpness=round(laplacian_var, 2),
            is_low_light=is_low_light,
        )
        self.latest_result = result
        return result, event_triggered


class ActiveFeedMonitor:
    """System-wide background monitoring service coordinating feeds, alerts, and metrics."""

    def __init__(self, cameras: List[BaseCameraSource], config: AppConfig = DEFAULT_CONFIG):
        self.cameras = {cam.camera_id: cam for cam in cameras}
        self.config = config
        self.watchers = {cam.camera_id: CameraFeedWatcher(cam, config.monitor) for cam in cameras}

        self._running = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        self.recent_events: List[ActivityEvent] = []
        self._setup_logger()

    def _setup_logger(self) -> None:
        self.logger = logging.getLogger("FeedMonitor")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            handler = logging.FileHandler(self.config.activity_log_path)
            formatter = logging.Formatter("[%(asctime)s] %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    def add_camera(self, camera: BaseCameraSource) -> None:
        """Dynamically attaches a new camera source to the active monitor."""
        with self._lock:
            self.cameras[camera.camera_id] = camera
            self.watchers[camera.camera_id] = CameraFeedWatcher(camera, self.config.monitor)
        self.logger.info(f"Attached camera source {camera.camera_id} ({camera.name}) to active watcher")

    def start(self) -> None:
        """Launches the background inspection thread."""
        if self._running:
            return
        self._running = True
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop, name="ActiveFeedMonitorLoop", daemon=True
        )
        self._monitor_thread.start()
        self.logger.info("Active Feed Monitor service started")

    def stop(self) -> None:
        """Terminates monitoring loop."""
        self._running = False
        if self._monitor_thread and self._monitor_thread.is_alive():
            self._monitor_thread.join(timeout=2.0)
        self.logger.info("Active Feed Monitor service stopped")

    def _monitor_loop(self) -> None:
        """Core monitoring loop inspecting each camera feed."""
        poll_interval = 1.0 / self.config.monitor.poll_fps
        last_snapshot_time = 0.0

        while self._running:
            loop_start = time.time()

            with self._lock:
                current_cameras = list(self.cameras.values())

            annotated_frames: Dict[str, np.ndarray] = {}

            for cam in current_cameras:
                cam_id = cam.camera_id
                watcher = self.watchers.get(cam_id)
                if not watcher:
                    continue

                ret, frame, metrics = cam.get_frame(apply_night_vision=True)
                if not ret or frame is None:
                    continue

                # If camera is in standby or not actively streaming, do not run motion analysis
                if metrics.status.value.startswith("STANDBY") or metrics.status != CameraStatus.STREAMING:
                    annotated_frames[cam_id] = frame
                    watcher.state = ActivityState.IDLE
                    continue

                # If virtual IR feed mirrors laptop camera, avoid duplicate event spamming
                is_virtual_ir = (cam_id == "ir" and getattr(cam, "source_camera", None) is not None)

                result, trigger_desc = watcher.analyze_frame(frame)

                # Render real-time HUD annotations
                annotated = self._render_frame_hud(frame, metrics, result, watcher.state)
                annotated_frames[cam_id] = annotated

                # Handle triggered events (suppress duplicate event recording if virtual IR)
                if trigger_desc and not is_virtual_ir:
                    self._record_event(cam, result, trigger_desc, annotated)

            # Periodic saving of latest camera snapshots to disk
            now = time.time()
            if now - last_snapshot_time >= self.config.monitor.snapshot_interval_sec:
                last_snapshot_time = now
                self._save_latest_snapshots(annotated_frames)

            elapsed = time.time() - loop_start
            sleep_time = max(0.01, poll_interval - elapsed)
            time.sleep(sleep_time)

    def _render_frame_hud(
        self,
        frame: np.ndarray,
        metrics: CameraMetrics,
        result: MotionDetectionResult,
        state: ActivityState,
    ) -> np.ndarray:
        """Overlays military/tactical HUD telemetry boxes, motion trackers, and status."""
        out = frame.copy()
        h, w = out.shape[:2]

        # Draw motion bounding boxes
        for bx, by, bw, bh in result.bounding_boxes:
            box_color = (0, 0, 255) if state == ActivityState.ACTIVE_PRESENCE else (0, 220, 255)
            cv2.rectangle(out, (bx, by), (bx + bw, by + bh), box_color, 2)
            # Corner markers for tactical appearance
            clen = min(15, bw // 3, bh // 3)
            cv2.line(out, (bx, by), (bx + clen, by), (255, 255, 255), 2)
            cv2.line(out, (bx, by), (bx, by + clen), (255, 255, 255), 2)

        # Top status bar background
        cv2.rectangle(out, (0, 0), (w, 36), (15, 18, 24), -1)
        cv2.line(out, (0, 36), (w, 36), (40, 50, 65), 1)

        # Status text
        name_txt = f"{metrics.name.upper()} | {metrics.resolution[0]}x{metrics.resolution[1]} @ {metrics.fps:.1f} FPS"
        cv2.putText(out, name_txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 230, 240), 1)

        # State badge
        state_colors = {
            ActivityState.IDLE: (100, 180, 100),
            ActivityState.MOTION_TRIGGERED: (0, 200, 255),
            ActivityState.ACTIVE_PRESENCE: (50, 50, 255),
            ActivityState.SCENE_CHANGE: (255, 150, 50),
        }
        badge_color = state_colors.get(state, (150, 150, 150))
        cv2.putText(out, f"[{state.value}]", (w - 190, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, badge_color, 2)

        # Bottom HUD telemetry
        cv2.rectangle(out, (0, h - 30), (w, h), (15, 18, 24), -1)
        cv2.line(out, (0, h - 30), (w, h - 30), (40, 50, 65), 1)

        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(metrics.last_frame_time))
        bot_txt = (
            f"LUM: {result.luminance:.1f} | CONTRAST: {result.contrast:.1f} | "
            f"SHARP: {result.sharpness:.0f} | MOT: {result.motion_score * 100:.1f}% | {ts}"
        )
        cv2.putText(out, bot_txt, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 190, 200), 1)

        return out

    def _record_event(
        self,
        camera: BaseCameraSource,
        result: MotionDetectionResult,
        description: str,
        frame: np.ndarray,
    ) -> None:
        """Stores structured event in memory, logs to disk, and saves an event snapshot."""
        now = time.time()
        event_id = f"evt_{int(now * 1000)}"
        iso_str = time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now))

        snapshot_filename = f"event_{int(now)}_{camera.camera_id}.jpg"
        snapshot_filepath = self.config.events_dir / snapshot_filename

        try:
            cv2.imwrite(str(snapshot_filepath), frame)
            saved_path_str = str(snapshot_filepath)
        except Exception:
            saved_path_str = None

        event = ActivityEvent(
            event_id=event_id,
            timestamp=now,
            iso_time=iso_str,
            camera_id=camera.camera_id,
            camera_name=camera.name,
            event_type="ACTIVE_PRESENCE" if result.has_presence else "MOTION_START",
            motion_score=result.motion_score,
            luminance=result.luminance,
            description=description,
            snapshot_path=saved_path_str,
            bounding_boxes=result.bounding_boxes,
        )

        with self._lock:
            self.recent_events.append(event)
            if len(self.recent_events) > self.config.monitor.keep_events_max:
                self.recent_events.pop(0)

        # Write to human log
        self.logger.info(f"[{camera.camera_id}] {description}")

        # Append to JSONL log
        try:
            with open(self.config.events_jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(event)) + "\n")
        except Exception as e:
            self.logger.error(f"Failed to append to JSONL log: {e}")

    def _save_latest_snapshots(self, frames: Dict[str, np.ndarray]) -> None:
        """Updates snapshots/<cam_id>_latest.jpg and snapshots/composite_latest.jpg."""
        for cam_id, frame in frames.items():
            out_path = self.config.snapshots_dir / f"{cam_id}_latest.jpg"
            try:
                cv2.imwrite(str(out_path), frame)
            except Exception:
                pass

        # If multiple cameras present, build composite grid
        if len(frames) >= 2:
            try:
                composite = self._build_composite_grid(list(frames.values()))
                if composite is not None:
                    cv2.imwrite(str(self.config.snapshots_dir / "composite_latest.jpg"), composite)
            except Exception:
                pass

    @staticmethod
    def _build_composite_grid(frames: List[np.ndarray]) -> Optional[np.ndarray]:
        """Arranges frames into a side-by-side or 2x2 grid."""
        if not frames:
            return None
        target_w, target_h = 640, 360
        resized = [cv2.resize(f, (target_w, target_h)) for f in frames]
        if len(resized) == 1:
            return resized[0]
        elif len(resized) == 2:
            return np.hstack(resized)
        elif len(resized) == 3:
            # 3 frames: top row 2, bottom row 1 centered
            row1 = np.hstack([resized[0], resized[1]])
            blank = np.zeros_like(resized[2])
            row2 = np.hstack([resized[2], blank])
            return np.vstack([row1, row2])
        else:
            row1 = np.hstack([resized[0], resized[1]])
            row2 = np.hstack([resized[2], resized[3]])
            return np.vstack([row1, row2])

    def get_status_summary(self) -> Dict[str, Any]:
        """Returns comprehensive real-time status dictionary for API and CLI."""
        with self._lock:
            cams_data = {}
            for cam_id, cam in self.cameras.items():
                watcher = self.watchers.get(cam_id)
                res = watcher.latest_result if watcher else MotionDetectionResult()
                m = cam.metrics
                cams_data[cam_id] = {
                    "camera_id": cam_id,
                    "name": cam.name,
                    "status": m.status.value,
                    "fps": m.fps,
                    "resolution": list(m.resolution),
                    "connection_info": m.connection_info,
                    "state": watcher.state.value if watcher else "UNKNOWN",
                    "motion_score": res.motion_score,
                    "has_motion": res.has_motion,
                    "has_presence": res.has_presence,
                    "luminance": res.luminance,
                    "contrast": res.contrast,
                    "sharpness": res.sharpness,
                    "is_low_light": res.is_low_light,
                    "night_vision_mode": cam.night_processor.mode.value,
                    "target_count": len(res.bounding_boxes),
                    "dropped_frames": m.dropped_frames,
                    "frame_count": m.frame_count,
                }

            events_data = [asdict(evt) for evt in reversed(self.recent_events[-20:])]

            return {
                "timestamp": time.time(),
                "cameras": cams_data,
                "recent_events": events_data,
                "total_events": len(self.recent_events),
            }

    def clear_events(self) -> None:
        """Clears all in-memory recent events and resets on-disk event logs."""
        with self._lock:
            self.recent_events.clear()
        try:
            with open(self.config.activity_log_path, "w", encoding="utf-8") as f:
                f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Activity log cleared.\n")
        except Exception:
            pass
        try:
            with open(self.config.events_jsonl_path, "w", encoding="utf-8") as f:
                pass
        except Exception:
            pass
