"""Night Vision and Infrared (IR) visual enhancement engine.

Provides adaptive low-light amplification, CLAHE contrast expansion,
noise suppression, and military/thermal false-color palettes.
"""

from enum import Enum
import cv2
import numpy as np
from typing import Tuple, Dict, Any


class NightVisionMode(str, Enum):
    OFF = "OFF"
    GREEN_PHOSPHOR = "GREEN_PHOSPHOR"
    THERMAL_IRONBOW = "THERMAL_IRONBOW"
    IR_GRAYSCALE = "IR_GRAYSCALE"
    HIGH_GAIN = "HIGH_GAIN"


class NightVisionProcessor:
    """High-performance frame-by-frame night vision and IR enhancement filter."""

    def __init__(
        self,
        mode: NightVisionMode = NightVisionMode.OFF,
        clahe_clip_limit: float = 3.0,
        clahe_grid_size: Tuple[int, int] = (8, 8),
        gain_multiplier: float = 2.2,
        gamma: float = 0.65,
        auto_engage: bool = False,
        low_light_threshold: float = 35.0,
    ):
        self.mode = NightVisionMode(mode)
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_grid_size = clahe_grid_size
        self.gain_multiplier = gain_multiplier
        self.gamma = gamma
        self.auto_engage = auto_engage
        self.low_light_threshold = low_light_threshold

        self._clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit, tileGridSize=self.clahe_grid_size
        )
        self._gamma_lut = self._build_gamma_lut(self.gamma)
        self._green_lut = self._build_green_phosphor_lut()

    @staticmethod
    def _build_gamma_lut(gamma: float) -> np.ndarray:
        """Precomputes an 8-bit gamma lookup table for fast power-law transformation."""
        inv_gamma = 1.0 / max(gamma, 0.05)
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        return table

    @staticmethod
    def _build_green_phosphor_lut() -> np.ndarray:
        """Precomputes a 256-entry BGR lookup table matching P-43 phosphor emission."""
        lut = np.zeros((256, 1, 3), dtype=np.uint8)
        for i in range(256):
            intensity = i / 255.0
            # P-43 phosphor emits strongly at 545nm (green) with minimal blue/red
            blue = int(np.clip(intensity * 35.0, 0, 255))
            green = int(np.clip(intensity * 255.0, 0, 255))
            red = int(np.clip(intensity * 50.0 + (intensity**2) * 40.0, 0, 255))
            lut[i, 0] = [blue, green, red]
        return lut

    def set_mode(self, mode: NightVisionMode) -> None:
        self.mode = NightVisionMode(mode)

    def set_gamma(self, gamma: float) -> None:
        self.gamma = max(gamma, 0.1)
        self._gamma_lut = self._build_gamma_lut(self.gamma)

    def set_clahe_clip_limit(self, clip_limit: float) -> None:
        self.clahe_clip_limit = max(clip_limit, 1.0)
        self._clahe = cv2.createCLAHE(
            clipLimit=self.clahe_clip_limit, tileGridSize=self.clahe_grid_size
        )

    @staticmethod
    def calculate_luminance(frame: np.ndarray) -> float:
        """Calculates perceptual mean scene luminance in [0, 255]."""
        if frame is None or frame.size == 0:
            return 0.0
        if len(frame.shape) == 2:
            return float(np.mean(frame))
        # ITU-R BT.601 luma calculation via dot product on sub-sampled pixels for speed
        step = max(1, frame.shape[0] // 120)
        sample = frame[::step, ::step]
        b, g, r = sample[:, :, 0], sample[:, :, 1], sample[:, :, 2]
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        return float(np.mean(luma))

    def process(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Applies configured night vision / IR enhancement to the input BGR frame.

        Returns:
            Tuple of (enhanced_frame, metrics_dict)
        """
        if frame is None or frame.size == 0:
            return frame, {"luminance": 0.0, "is_low_light": True, "active_mode": self.mode.value}

        luminance = self.calculate_luminance(frame)
        is_low_light = luminance < self.low_light_threshold

        active_mode = self.mode
        if self.auto_engage and active_mode == NightVisionMode.OFF and is_low_light:
            active_mode = NightVisionMode.GREEN_PHOSPHOR

        if active_mode == NightVisionMode.OFF:
            return frame, {
                "luminance": round(luminance, 2),
                "is_low_light": is_low_light,
                "active_mode": active_mode.value,
            }

        enhanced = self._apply_mode_pipeline(frame, active_mode)
        return enhanced, {
            "luminance": round(luminance, 2),
            "is_low_light": is_low_light,
            "active_mode": active_mode.value,
        }

    def _apply_mode_pipeline(self, frame: np.ndarray, mode: NightVisionMode) -> np.ndarray:
        """Executes targeted visual enhancement algorithm based on active mode."""
        # Step 1: Extract intensity and apply noise-filtering
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.copy()

        # Step 2: Apply adaptive CLAHE contrast stretching
        clahe_img = self._clahe.apply(gray)

        # Step 3: Apply Gamma Power-Law transformation to boost shadow detail
        gamma_boosted = cv2.LUT(clahe_img, self._gamma_lut)

        if mode == NightVisionMode.IR_GRAYSCALE:
            # High-dynamic-range monochromatic infrared
            return cv2.cvtColor(gamma_boosted, cv2.COLOR_GRAY2BGR)

        elif mode == NightVisionMode.GREEN_PHOSPHOR:
            # Gen-3 NVG Green Phosphor with high-pass edge crisping
            # Add slight edge emphasis to mimic NVG tube sharpening
            blurred = cv2.GaussianBlur(gamma_boosted, (3, 3), 0)
            unsharp = cv2.addWeighted(gamma_boosted, 1.3, blurred, -0.3, 0)
            # Map through phosphor LUT
            green_bgr = cv2.LUT(cv2.cvtColor(unsharp, cv2.COLOR_GRAY2BGR), self._green_lut)
            return green_bgr

        elif mode == NightVisionMode.THERMAL_IRONBOW:
            # False-color thermal heatmap (Inferno / Ironbow representation)
            # Normalizes thermal gradient and applies perceptual colormap
            ironbow = cv2.applyColorMap(gamma_boosted, cv2.COLORMAP_INFERNO)
            return ironbow

        elif mode == NightVisionMode.HIGH_GAIN:
            # Color-preserving low-light amplification
            # Convert to HSV, boost Value channel with CLAHE & Gamma, preserve Hue/Saturation
            if len(frame.shape) == 3:
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                h, s, v = cv2.split(hsv)
                v_clahe = self._clahe.apply(v)
                v_gamma = cv2.LUT(v_clahe, self._gamma_lut)
                # Boost saturation slightly to prevent washed out color
                s_boost = np.clip(s.astype(np.float32) * 1.25, 0, 255).astype(np.uint8)
                merged = cv2.merge([h, s_boost, v_gamma])
                return cv2.cvtColor(merged, cv2.COLOR_HSV2BGR)
            else:
                return cv2.cvtColor(gamma_boosted, cv2.COLOR_GRAY2BGR)

        return frame
