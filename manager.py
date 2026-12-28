"""Device and Camera Lifecycle Manager.

Coordinates discovery, hotplug detection, graceful restart, and unified
access across Laptop webcam, Samsung Galaxy S24+, and Night Vision / IR feeds.
"""

import logging
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional, Any

from config import AppConfig, DEFAULT_CONFIG
from capture import BaseCameraSource, V4L2Camera, ADBCamera, DedicatedIRCamera
from hardware import detect_primary_video_device, detect_secondary_video_device, list_v4l2_nodes
from monitor import ActiveFeedMonitor
from night_vision import NightVisionMode
from audio_recorder import AudioRecorder


class CameraManager:
    """Central orchestration hub for multi-camera streaming and active monitoring."""

    def __init__(self, config: AppConfig = DEFAULT_CONFIG):
        self.config = config
        self.logger = logging.getLogger("CameraManager")
        self.logger.setLevel(logging.INFO)

        self.cameras: Dict[str, BaseCameraSource] = {}
        self._lock = threading.Lock()
        self._running = False
        self._prober_thread: Optional[threading.Thread] = None

        # Instantiate primary camera sources
        self.laptop_cam = V4L2Camera(self.config.laptop_camera)
        self.s24_cam = ADBCamera(self.config.s24_camera)
        self.ir_cam = DedicatedIRCamera(source_camera=self.laptop_cam)

        self.cameras = {
            self.laptop_cam.camera_id: self.laptop_cam,
            self.s24_cam.camera_id: self.s24_cam,
            self.ir_cam.camera_id: self.ir_cam,
        }

        # Initialize Active Feed Monitor
        self.monitor = ActiveFeedMonitor(list(self.cameras.values()), self.config)

        # Initialize Silent Background Audio Recorder
        self.audio_recorder = AudioRecorder(self.config.audio)

    def start_all(self) -> None:
        """Starts all camera pipelines, monitor service, and hardware watcher."""
        if self._running:
            return
        self._running = True

        self.logger.info("Initializing multi-camera capture pipelines...")
        for cam in self.cameras.values():
            try:
                cam.start()
            except Exception as e:
                self.logger.error(f"Failed to start camera {cam.camera_id}: {e}")

        self.monitor.start()

        if self.config.audio.enabled:
            self.audio_recorder.start()

        self._prober_thread = threading.Thread(
            target=self._hardware_prober_loop, name="HardwareProberLoop", daemon=True
        )
        self._prober_thread.start()
        self.logger.info("CameraManager and prober loop initialized successfully")

    def stop_all(self) -> None:
        """Stops all pipelines cleanly."""
        self._running = False
        if self._prober_thread and self._prober_thread.is_alive():
            self._prober_thread.join(timeout=2.0)

        self.audio_recorder.stop()
        self.monitor.stop()

        for cam in self.cameras.values():
            try:
                cam.stop()
            except Exception as e:
                self.logger.error(f"Error stopping camera {cam.camera_id}: {e}")

        self.logger.info("All camera pipelines and monitor stopped cleanly")

    def rescan_hardware(self) -> Dict[str, Any]:
        """Scans for new camera devices, hotplugged UVC nodes, ADB connectivity, and updates pipelines."""
        changes: List[str] = []
        with self._lock:
            # 1. Probe for S24 transitions (Standby -> UVC / ADB)
            upgraded = self.s24_cam.probe_and_upgrade()
            if upgraded:
                msg = f"S24 upgraded backend to {upgraded}"
                self.logger.info(msg)
                changes.append(msg)

            # 2. Probe remaining V4L2 nodes for a dedicated IR camera
            reserved = {
                detect_primary_video_device(),
                self.laptop_cam.config.v4l2_path,
                detect_secondary_video_device(),
                self.s24_cam.config.preferred_uvc_device,
            }
            for candidate in list_v4l2_nodes():
                if Path(candidate).exists() and candidate not in reserved:
                    if self.ir_cam.physical_v4l2_node != candidate and self.ir_cam.physical_v4l2_node is None:
                        try:
                            import cv2
                            test_cap = cv2.VideoCapture(candidate, cv2.CAP_V4L2)
                            if test_cap.isOpened():
                                ret, _ = test_cap.read()
                                test_cap.release()
                                if ret:
                                    self.ir_cam.physical_v4l2_node = candidate
                                    self.ir_cam.stop()
                                    self.ir_cam.start()
                                    msg = f"Bound physical IR camera to {candidate}"
                                    self.logger.info(msg)
                                    changes.append(msg)
                        except Exception:
                            pass

        return {"status": "ok", "changes": changes}

    def _hardware_prober_loop(self) -> None:
        """Periodic hardware probe detecting hotplugged cameras and S24+ USB mode changes."""
        while self._running:
            try:
                self.rescan_hardware()
            except Exception as e:
                self.logger.warning(f"Prober loop error: {e}")

            time.sleep(2.0)

    def get_camera(self, camera_id: str) -> Optional[BaseCameraSource]:
        with self._lock:
            return self.cameras.get(camera_id)

    def set_night_mode(self, camera_id: str, mode_str: str) -> bool:
        """Adjusts night vision / IR mode for the designated camera."""
        cam = self.get_camera(camera_id)
        if not cam:
            return False
        try:
            mode = NightVisionMode(mode_str)
            cam.set_night_mode(mode)
            self.logger.info(f"Camera {camera_id} night vision mode switched to {mode.value}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to set night mode for {camera_id}: {e}")
            return False

    def set_s24_lens_facing(self, facing: str) -> bool:
        """Sets lens facing for the S24 camera ('rear' or 'front')."""
        if self.s24_cam:
            self.s24_cam.set_lens_facing(facing)
            self.logger.info(f"S24 lens facing switched to {facing}")
            return True
        return False

    def trigger_snapshot(self, camera_id: Optional[str] = None) -> Dict[str, str]:
        """Manually captures and persists an immediate snapshot to the snapshots folder."""
        targets = [self.get_camera(camera_id)] if camera_id else list(self.cameras.values())
        results = {}
        now = int(time.time())

        for cam in targets:
            if not cam:
                continue
            ret, frame, _ = cam.get_frame(apply_night_vision=True)
            if ret and frame is not None:
                filename = f"manual_{cam.camera_id}_{now}.jpg"
                path = self.config.snapshots_dir / filename
                import cv2
                cv2.imwrite(str(path), frame)
                results[cam.camera_id] = str(path)

        return results

    def get_system_status(self) -> Dict[str, Any]:
        """Returns unified monitoring status along with system resource details."""
        mon_status = self.monitor.get_status_summary()

        # Add camera specific backend detail
        if "s24" in mon_status["cameras"]:
            mon_status["cameras"]["s24"]["active_backend"] = self.s24_cam._active_backend

        # Add silent audio recording telemetry
        mon_status["audio"] = self.audio_recorder.get_status()

        return mon_status

    def list_audio_recordings(self) -> List[Dict[str, Any]]:
        """Returns metadata for all persisted audio recordings."""
        return self.audio_recorder.list_recordings()

    def toggle_audio_recording(self) -> bool:
        """Toggles background audio recording on or off."""
        if self.audio_recorder.is_recording():
            return self.audio_recorder.stop()
        else:
            return self.audio_recorder.start()

    def clear_events(self) -> None:
        """Clears all stored activity events from monitor and logs."""
        self.monitor.clear_events()
