import threading
import time
import numpy as np
import pytest
from night_vision import NightVisionProcessor, NightVisionMode
from capture import BaseCameraSource, CameraStatus, CameraMetrics, DedicatedIRCamera
from monitor import CameraFeedWatcher, ActiveFeedMonitor, ActivityState
from config import MonitorConfig, DEFAULT_CONFIG


def test_corrupted_and_empty_frames():
    proc = NightVisionProcessor()
    # None input
    out, metrics = proc.process(None)
    assert out is None
    assert metrics["luminance"] == 0.0

    # Zero size array
    empty = np.array([])
    out, metrics = proc.process(empty)
    assert out.size == 0


def test_extreme_gamma_and_clahe():
    proc = NightVisionProcessor()
    proc.set_gamma(0.0)  # Boundary test: should clamp without crash
    proc.set_gamma(10.0)
    proc.set_clahe_clip_limit(0.0)  # Should clamp to >= 1.0
    assert proc.clahe_clip_limit >= 1.0

    frame = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    out, metrics = proc.process(frame)
    assert out.shape == frame.shape


def test_rapid_start_stop_cycles():
    class FastCamera(BaseCameraSource):
        def __init__(self):
            super().__init__("fast", "Fast Test")

        def _open_device(self):
            return True

        def _read_raw_frame(self):
            return True, np.zeros((100, 100, 3), dtype=np.uint8)

        def _close_device(self):
            pass

    cam = FastCamera()
    for _ in range(5):
        cam.start()
        time.sleep(0.05)
        cam.stop()
    assert cam.metrics.status == CameraStatus.DISCONNECTED


def test_concurrent_snapshot_stress():
    class StressCamera(BaseCameraSource):
        def __init__(self):
            super().__init__("stress", "Stress Cam")
            self.frame = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)

        def _open_device(self):
            return True

        def _read_raw_frame(self):
            return True, self.frame.copy()

        def _close_device(self):
            pass

    cam = StressCamera()
    cam.start()
    time.sleep(0.1)

    errors = []

    def reader():
        try:
            for _ in range(50):
                ret, f, m = cam.get_frame(apply_night_vision=True)
                assert ret is True
                assert f.shape == (200, 200, 3)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=reader) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    cam.stop()
    assert len(errors) == 0
