import time
import pytest
import numpy as np
from config import CameraConfig, S24Config
from capture import V4L2Camera, ADBCamera, DedicatedIRCamera, CameraStatus
from night_vision import NightVisionMode


def test_adb_camera_standby_frame_generation():
    cfg = S24Config()
    adb_cam = ADBCamera(cfg)
    frame = adb_cam._render_standby_frame()
    assert frame is not None
    assert frame.shape == (cfg.height, cfg.width, 3)
    assert np.mean(frame) > 0  # Frame has rendered text and graphics


def test_dedicated_ir_camera_mirroring():
    # Test that DedicatedIRCamera mirrors source frames and applies NV processing
    class MockSource:
        def __init__(self):
            self.camera_id = "mock"
            self.name = "Mock Parent"

        def get_frame(self, apply_night_vision=False):
            from capture import CameraMetrics, CameraStatus
            m = CameraMetrics(camera_id="mock", name="Mock Parent", status=CameraStatus.STREAMING, last_frame_time=time.time())
            return True, np.full((100, 100, 3), 30, dtype=np.uint8), m

    mock = MockSource()
    ir = DedicatedIRCamera(source_camera=mock)
    ir.night_processor.set_mode(NightVisionMode.GREEN_PHOSPHOR)
    ret, frame = ir._read_raw_frame()
    assert ret is True
    assert frame is not None
    assert frame.shape == (100, 100, 3)


def test_dedicated_ir_camera_frame_pacing():
    from capture import CameraMetrics, CameraStatus
    fixed_time = time.time()

    class MockStaticSource:
        def __init__(self):
            self.camera_id = "mock"
            self.name = "Mock Parent"

        def get_frame(self, apply_night_vision=False):
            m = CameraMetrics(camera_id="mock", name="Mock Parent", status=CameraStatus.STREAMING, last_frame_time=fixed_time)
            return True, np.zeros((100, 100, 3), dtype=np.uint8), m

    mock = MockStaticSource()
    ir = DedicatedIRCamera(source_camera=mock)
    # First frame establishes baseline timestamp
    ret1, f1 = ir._read_raw_frame()
    assert ret1 is True

    # Second read with identical timestamp should hit frame pacing sleep
    start = time.time()
    ret2, f2 = ir._read_raw_frame()
    elapsed = time.time() - start
    assert ret2 is True
    assert elapsed >= 0.01  # Throttled by frame pacing to prevent runaway CPU


def test_adb_camera_dynamic_hotplug_transition():
    cfg = S24Config()
    cam = ADBCamera(cfg)
    cam._active_backend = "standby"

    # Mock finding a UVC device
    cam._find_uvc_device = lambda: "/dev/video2"

    class MockCap:
        def isOpened(self):
            return True
        def set(self, prop, val):
            pass
        def read(self):
            return True, np.ones((720, 1280, 3), dtype=np.uint8)
        def release(self):
            pass

    import cv2
    orig_vc = cv2.VideoCapture
    try:
        cv2.VideoCapture = lambda *args, **kwargs: MockCap()
        upgraded = cam.probe_and_upgrade()
        assert upgraded == "uvc"
        assert cam._active_backend == "uvc"
        assert cam.metrics.status == CameraStatus.STREAMING
    finally:
        cv2.VideoCapture = orig_vc


def test_adb_camera_usb_disconnect():
    cfg = S24Config()
    cam = ADBCamera(cfg)
    cam._active_backend = "standby"
    cam.metrics.status = CameraStatus.STANDBY_USB_MTP

    # Simulate USB unplugged
    cam._check_usb_presence = lambda: (False, "", "")
    cam._last_probe_time = 0.0  # Force probe

    ret, frame = cam._read_raw_frame()
    assert ret is False
    assert frame is None
    assert cam._active_backend is None
