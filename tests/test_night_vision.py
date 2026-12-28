import numpy as np
import pytest
from night_vision import NightVisionProcessor, NightVisionMode


def test_night_vision_initialization():
    processor = NightVisionProcessor()
    assert processor.mode == NightVisionMode.OFF
    assert processor.clahe_clip_limit == 3.0
    assert processor.gamma == 0.65


def test_calculate_luminance():
    # Pure black image
    black = np.zeros((100, 100, 3), dtype=np.uint8)
    assert NightVisionProcessor.calculate_luminance(black) == 0.0

    # Pure white image
    white = np.full((100, 100, 3), 255, dtype=np.uint8)
    assert round(NightVisionProcessor.calculate_luminance(white), 1) == 255.0

    # None or empty
    assert NightVisionProcessor.calculate_luminance(None) == 0.0
    assert NightVisionProcessor.calculate_luminance(np.array([])) == 0.0


def test_all_night_vision_modes():
    processor = NightVisionProcessor()
    test_frame = np.random.randint(10, 80, (240, 320, 3), dtype=np.uint8)

    for mode in NightVisionMode:
        processor.set_mode(mode)
        out, metrics = processor.process(test_frame)
        assert out is not None
        assert out.shape == test_frame.shape
        assert "luminance" in metrics
        assert "is_low_light" in metrics
        assert metrics["active_mode"] == mode.value


def test_auto_engage_night_vision():
    # Dark frame under threshold
    processor = NightVisionProcessor(auto_engage=True, low_light_threshold=40.0)
    dark_frame = np.full((100, 100, 3), 20, dtype=np.uint8)
    out, metrics = processor.process(dark_frame)
    assert metrics["is_low_light"] is True
    assert metrics["active_mode"] == NightVisionMode.GREEN_PHOSPHOR.value
