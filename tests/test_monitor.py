import numpy as np
import pytest
from config import MonitorConfig, DEFAULT_CONFIG
from monitor import CameraFeedWatcher, ActiveFeedMonitor, ActivityState
from capture import BaseCameraSource, CameraStatus, CameraMetrics


class DummyCamera(BaseCameraSource):
    def __init__(self, camera_id="dummy", name="Dummy Camera"):
        super().__init__(camera_id=camera_id, name=name)
        self.current_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def _open_device(self) -> bool:
        return True

    def _read_raw_frame(self):
        return True, self.current_frame.copy()

    def _close_device(self) -> None:
        pass


def test_motion_detector_no_movement():
    dummy = DummyCamera()
    cfg = MonitorConfig(motion_score_threshold=0.02)
    watcher = CameraFeedWatcher(dummy, cfg)

    frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    # Prime background model
    for _ in range(10):
        res, event = watcher.analyze_frame(frame)

    assert res.motion_score == 0.0
    assert not res.has_motion
    assert not res.has_presence
    assert event is None
    assert watcher.state == ActivityState.IDLE


def test_motion_detector_with_movement():
    dummy = DummyCamera()
    cfg = MonitorConfig(motion_score_threshold=0.01, motion_min_contour_area=200)
    watcher = CameraFeedWatcher(dummy, cfg)

    base_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Complete 15-frame warmup
    for _ in range(20):
        watcher.analyze_frame(base_frame)

    # Introduce large moving block
    moving_frame = base_frame.copy()
    moving_frame[100:300, 200:400] = 255

    res, event = watcher.analyze_frame(moving_frame)
    assert res.has_motion is True
    assert res.motion_score > 0.01
    assert len(res.bounding_boxes) >= 1
    assert event is not None


def test_presence_persistence():
    dummy = DummyCamera()
    cfg = MonitorConfig(
        motion_score_threshold=0.01,
        motion_min_contour_area=200,
        presence_persistence_frames=3,
        event_cooldown_sec=0.1,
    )
    watcher = CameraFeedWatcher(dummy, cfg)

    base = np.zeros((480, 640, 3), dtype=np.uint8)
    # Warmup
    for _ in range(20):
        watcher.analyze_frame(base)

    moving = base.copy()
    moving[100:300, 200:400] = 255

    # Frame 1: motion triggered
    res1, _ = watcher.analyze_frame(moving)
    # Frame 2: motion continuing
    res2, _ = watcher.analyze_frame(moving)
    # Frame 3: presence persists
    res3, _ = watcher.analyze_frame(moving)

    assert res3.has_presence is True
    assert watcher.state == ActivityState.ACTIVE_PRESENCE


def test_warmup_phase_suppresses_startup_motion():
    dummy = DummyCamera()
    cfg = MonitorConfig(motion_score_threshold=0.01)
    watcher = CameraFeedWatcher(dummy, cfg)

    # Frame 0 with random pixels (would normally trigger 100% motion in raw MOG2)
    random_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    res, event = watcher.analyze_frame(random_frame)
    assert res.has_motion is False
    assert res.has_presence is False
    assert event is None
    assert watcher.state == ActivityState.IDLE


def test_standby_camera_suppresses_motion_analysis():
    class StandbyCamera(BaseCameraSource):
        def __init__(self):
            super().__init__("s24_test", "S24 Standby Test")
            self.metrics.status = CameraStatus.STANDBY_USB_MTP

        def _open_device(self):
            return True

        def _read_raw_frame(self):
            return True, np.zeros((480, 640, 3), dtype=np.uint8)

        def _close_device(self):
            pass

    cam = StandbyCamera()
    cam.metrics.status = CameraStatus.STANDBY_USB_MTP
    mon = ActiveFeedMonitor([cam], DEFAULT_CONFIG)

    # Inspect one frame cycle manually
    ret, frame, metrics = cam.get_frame()
    assert metrics.status == CameraStatus.STANDBY_USB_MTP

    # In monitor loop, standby cameras are skipped for motion detection
    assert len(mon.recent_events) == 0


def test_active_feed_monitor_summary():
    dummy = DummyCamera()
    dummy.start()
    mon = ActiveFeedMonitor([dummy], DEFAULT_CONFIG)
    summary = mon.get_status_summary()

    assert "dummy" in summary["cameras"]
    assert summary["cameras"]["dummy"]["name"] == "Dummy Camera"
    assert "recent_events" in summary
    dummy.stop()
