"""
Project VANTA - OpenCV Visual Anomaly Detector
==============================================
What this module does:
1. Ingests video or still frames from the laptop webcam or uploaded water images.
2. Crops the frame to a defined tank Region of Interest (ROI) to exclude bench background clutter.
3. Detects water color change versus a stored clean reference frame using CIELAB color difference (Delta E).
4. Keeps HSV color masks (dark sheen, algae, chemical dye) as secondary diagnostic checks.
5. Produces three visual views:
   - Clean Reference Frame (stored baseline)
   - Current Frame ROI (live tank observation)
   - Difference Image (CIELAB Delta E heatmap highlighting color shifts)
6. Contains NO machine learning model training (pure deterministic OpenCV vision).
7. Fully compatible with Python 3.14 (proper Optional, Any typing imports).

Why we need it:
Provides an independent optical verification pipeline to cross-check physical water telemetry (Turbidity, TDS, pH).
"""

import os
import time
import threading
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Any, Tuple, List, Dict

CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "config"))
REFERENCE_FRAME_PATH = os.path.join(CONFIG_DIR, "clean_reference.jpg")
DEFAULT_TANK_REFERENCE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "clean reference.jpeg"))

# In-memory cached reference frame and (path, mtime) signature
_REFERENCE_FRAME: Optional[np.ndarray] = None
_REFERENCE_CACHE_SIG: Optional[Tuple[str, float]] = None

# Default Tank Region of Interest (normalized 0.0 to 1.0)
# Default crops 10% off each border to focus directly on tank water
DEFAULT_ROI: Dict[str, float] = {
    "x_pct": 0.10,
    "y_pct": 0.10,
    "w_pct": 0.80,
    "h_pct": 0.80,
}


@dataclass
class DetectionResult:
    """
    What it is: Container holding optical inspection results for one frame.
    Why we need it: Passes visual metrics cleanly to the AI agent and Streamlit dashboard.
    """
    oil_detected: bool = False
    algae_detected: bool = False
    chemical_detected: bool = False
    color_change_detected: bool = False
    coverage_pct: float = 0.0           # Max percentage of ROI covered by any detected anomaly
    lab_coverage_pct: float = 0.0       # CIELAB Delta E color change coverage in ROI
    oil_coverage_pct: float = 0.0       # Frame coverage for dark sheen / dye
    algae_coverage_pct: float = 0.0     # Frame coverage for green / reddish algae
    chemical_coverage_pct: float = 0.0  # Frame coverage for chemical dye
    oil_contours: int = 0
    algae_contours: int = 0
    threats: List[str] = field(default_factory=list)
    annotated_image: Optional[np.ndarray] = None
    reference_image: Optional[np.ndarray] = None  # Reference image inside ROI
    current_crop: Optional[np.ndarray] = None     # Current frame inside ROI
    difference_image: Optional[np.ndarray] = None # CIELAB Delta E difference visualization
    roi_bounds: Tuple[int, int, int, int] = (0, 0, 0, 0) # (x, y, w, h) in pixels


def set_reference_frame(frame: np.ndarray) -> bool:
    """
    What it does: Stores the current camera frame as a custom clean baseline reference frame.
                  Saves a copy to config/clean_reference.jpg.
    Why we need it: Called when the user clicks 'Capture reference' in the UI.
    """
    global _REFERENCE_FRAME, _REFERENCE_CACHE_SIG
    if frame is None or frame.size == 0:
        return False
    _REFERENCE_FRAME = frame.copy()
    os.makedirs(CONFIG_DIR, exist_ok=True)
    try:
        cv2.imwrite(REFERENCE_FRAME_PATH, frame)
        _REFERENCE_CACHE_SIG = (REFERENCE_FRAME_PATH, os.path.getmtime(REFERENCE_FRAME_PATH))
        return True
    except Exception as e:
        print(f"[!] Error saving reference frame: {e}")
        return False


def reset_reference_frame() -> bool:
    """Clears custom runtime reference override, reverting to clean reference.jpeg if present."""
    global _REFERENCE_FRAME, _REFERENCE_CACHE_SIG
    _REFERENCE_FRAME = None
    _REFERENCE_CACHE_SIG = None
    if os.path.exists(REFERENCE_FRAME_PATH):
        try:
            os.remove(REFERENCE_FRAME_PATH)
        except Exception as e:
            print(f"[!] Error deleting reference frame: {e}")
            return False
    return True


def has_custom_reference_frame() -> bool:
    """Returns True when a runtime clean reference override exists in config/clean_reference.jpg."""
    return os.path.exists(REFERENCE_FRAME_PATH)


def has_reference_frame() -> bool:
    """Returns True when either a runtime override or clean reference.jpeg exists on disk."""
    return os.path.exists(REFERENCE_FRAME_PATH) or os.path.exists(DEFAULT_TANK_REFERENCE_PATH)


def get_reference_frame() -> Optional[np.ndarray]:
    """
    What it does: Retrieves the active clean baseline reference frame (runtime override first,
                  then the saved clean reference.jpeg tank photo).
    Why we need it: Used for CIELAB Delta E color difference comparison without stock sample fallbacks.
    """
    global _REFERENCE_FRAME, _REFERENCE_CACHE_SIG
    target_path = None
    if os.path.exists(REFERENCE_FRAME_PATH):
        target_path = REFERENCE_FRAME_PATH
    elif os.path.exists(DEFAULT_TANK_REFERENCE_PATH):
        target_path = DEFAULT_TANK_REFERENCE_PATH

    if target_path is None:
        _REFERENCE_FRAME = None
        _REFERENCE_CACHE_SIG = None
        return None

    try:
        sig = (target_path, os.path.getmtime(target_path))
        if _REFERENCE_FRAME is not None and _REFERENCE_CACHE_SIG == sig:
            return _REFERENCE_FRAME
        img = cv2.imread(target_path)
        if img is not None:
            _REFERENCE_FRAME = img
            _REFERENCE_CACHE_SIG = sig
            return _REFERENCE_FRAME
    except Exception:
        pass

    return None


def crop_to_roi(frame: np.ndarray, roi: Optional[Dict[str, float]] = None) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    What it does: Crops the input frame to the designated tank Region of Interest (ROI).
    Why we need it: Focuses color analysis on the water tank, filtering out bench edges, desk items, and room lighting.
    """
    if roi is None:
        roi = DEFAULT_ROI

    h, w = frame.shape[:2]
    rx = int(roi.get("x_pct", 0.10) * w)
    ry = int(roi.get("y_pct", 0.10) * h)
    rw = int(roi.get("w_pct", 0.80) * w)
    rh = int(roi.get("h_pct", 0.80) * h)

    # Clamp coordinates safely inside frame boundaries even on tiny images
    rx = max(0, min(max(0, w - 1), rx))
    ry = max(0, min(max(0, h - 1), ry))
    rw = max(1, min(w - rx, rw))
    rh = max(1, min(h - ry, rh))

    cropped = frame[ry:ry + rh, rx:rx + rw]
    return cropped, (rx, ry, rw, rh)


def _ensure_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def compute_lab_color_difference(
    current_crop: np.ndarray,
    reference_crop: np.ndarray,
    delta_e_threshold: float = 18.0
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    What it does: Computes CIELAB Delta E color difference between the current ROI and reference ROI.
                  Delta E = sqrt((L_cur - L_ref)^2 + (a_cur - a_ref)^2 + (b_cur - b_ref)^2).
    Why we need it: Lab color space matches human perception of color differences.
                    Separates lightness (L) from color (a, b), accurately detecting dye, sediment, and chemical discoloration.
    Returns:
        (coverage_pct, binary_mask, colored_difference_heatmap)
    """
    current_crop = _ensure_bgr(current_crop)
    reference_crop = _ensure_bgr(reference_crop)
    # Center-crop reference when aspect ratios differ markedly (e.g. portrait phone ref vs landscape webcam)
    h, w = current_crop.shape[:2]
    rh, rw = reference_crop.shape[:2]
    if h > 0 and w > 0 and rh > 0 and rw > 0:
        cur_aspect = w / float(h)
        ref_aspect = rw / float(rh)
        if abs(ref_aspect - cur_aspect) > 0.15:
            if ref_aspect > cur_aspect:
                new_rw = max(1, int(round(rh * cur_aspect)))
                x0 = max(0, (rw - new_rw) // 2)
                reference_crop = reference_crop[:, x0:x0 + new_rw]
            else:
                new_rh = max(1, int(round(rw / cur_aspect)))
                y0 = max(0, (rh - new_rh) // 2)
                reference_crop = reference_crop[y0:y0 + new_rh, :]
    ref_resized = cv2.resize(reference_crop, (w, h))

    # Convert both crops to CIELAB space as 32-bit floats
    cur_lab = cv2.cvtColor(current_crop, cv2.COLOR_BGR2Lab).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_resized, cv2.COLOR_BGR2Lab).astype(np.float32)

    # Compute Euclidean distance in Lab space (Delta E)
    # In OpenCV uint8 BGR2Lab, L is scaled 0-255 (2.55x true CIE L*); rescale to 0-100
    delta_L = (cur_lab[:, :, 0] - ref_lab[:, :, 0]) * (100.0 / 255.0)
    delta_a = cur_lab[:, :, 1] - ref_lab[:, :, 1]
    delta_b = cur_lab[:, :, 2] - ref_lab[:, :, 2]
    delta_e = np.sqrt(delta_L ** 2 + delta_a ** 2 + delta_b ** 2)

    # Threshold for noticeable color anomaly (above camera baseline noise)
    binary_mask = (delta_e > delta_e_threshold).astype(np.uint8) * 255

    # Morphological noise removal
    kernel = np.ones((5, 5), np.uint8)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

    # Calculate percentage of ROI affected
    coverage_pct = (np.sum(binary_mask > 0) / float(binary_mask.size)) * 100.0

    # Build visual difference heatmap (JET colormap) for operator display
    diff_norm = np.clip((delta_e / 60.0) * 255.0, 0, 255).astype(np.uint8)
    diff_heatmap = cv2.applyColorMap(diff_norm, cv2.COLORMAP_JET)

    return round(float(coverage_pct), 1), binary_mask, diff_heatmap


def detect_oil_slick(hsv: np.ndarray, frame: np.ndarray) -> Tuple[List[Any], float, np.ndarray]:
    """
    What it does: Secondary check searching for dark sheen or iridescent rainbow reflections.
    Why we need it: Oil and dark dyes absorb light, appearing as low-brightness regions on water.
    """
    lower_dark = np.array([0, 0, 0])
    upper_dark = np.array([180, 100, 72])
    mask_dark = cv2.inRange(hsv, lower_dark, upper_dark)

    # Narrow rainbow/iridescent band to purple/magenta hues so blue water shadows and green algae are excluded
    lower_rainbow = np.array([125, 95, 40])
    upper_rainbow = np.array([175, 255, 180])
    mask_rainbow = cv2.inRange(hsv, lower_rainbow, upper_rainbow)

    mask = cv2.bitwise_or(mask_dark, mask_rainbow)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = frame.shape[0] * frame.shape[1] * 0.01
    significant = [c for c in contours if cv2.contourArea(c) > min_area]

    coverage = (np.sum(mask > 0) / mask.size) * 100.0
    return significant, coverage, mask


def detect_algal_bloom(hsv: np.ndarray, frame: np.ndarray) -> Tuple[List[Any], float, np.ndarray]:
    """
    What it does: Secondary check searching for green or reddish-brown dinoflagellate algae.
    Why we need it: Algal blooms produce chlorophyll and carotenoid color signatures.
    """
    lower_green = np.array([25, 40, 30])
    upper_green = np.array([90, 255, 200])
    mask_green = cv2.inRange(hsv, lower_green, upper_green)

    lower_red1 = np.array([0, 50, 30])
    upper_red1 = np.array([12, 255, 200])
    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)

    lower_red2 = np.array([165, 50, 30])
    upper_red2 = np.array([180, 255, 200])
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)

    mask = cv2.bitwise_or(mask_green, cv2.bitwise_or(mask_red1, mask_red2))
    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = frame.shape[0] * frame.shape[1] * 0.02
    significant = [c for c in contours if cv2.contourArea(c) > min_area]

    coverage = (np.sum(mask > 0) / mask.size) * 100.0
    return significant, coverage, mask


def detect_chemical(hsv: np.ndarray, frame: np.ndarray) -> Tuple[List[Any], float, np.ndarray]:
    """
    What it does: Secondary check searching for bright unnatural industrial tracer dyes (yellow/magenta).
    Why we need it: Identifies chemical runoff signatures.
    """
    lower_yellow = np.array([15, 80, 80])
    upper_yellow = np.array([35, 255, 255])
    mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)

    lower_purple = np.array([125, 50, 50])
    upper_purple = np.array([165, 255, 255])
    mask_purple = cv2.inRange(hsv, lower_purple, upper_purple)

    mask = cv2.bitwise_or(mask_yellow, mask_purple)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = frame.shape[0] * frame.shape[1] * 0.01
    significant = [c for c in contours if cv2.contourArea(c) > min_area]

    coverage = (np.sum(mask > 0) / mask.size) * 100.0
    return significant, coverage, mask


def analyze_frame(
    frame: np.ndarray,
    roi: Optional[Dict[str, float]] = None,
    reference_frame: Optional[np.ndarray] = None,
    delta_e_threshold: float = 15.0,
) -> DetectionResult:
    """
    What it does: Executes full optical analysis on an incoming water frame:
                  1. Crops the frame to the tank Region of Interest (ROI).
                  2. Compares ROI against the clean reference frame using CIELAB Delta E.
                  3. Runs secondary HSV checks for sheen, algae, and chemical dyes.
                  4. Returns clean reference, current ROI, difference heatmap, and annotated full frame.
    Why we need it: Combines deterministic perceptual color difference with secondary heuristic masks.
    """
    result = DetectionResult()
    ref_full = reference_frame if reference_frame is not None else get_reference_frame()
    has_ref = (ref_full is not None and ref_full.size > 0)

    if frame is None or frame.size == 0:
        if has_ref:
            ref_crop, _ = crop_to_roi(ref_full, roi)
            result.reference_image = ref_crop.copy()
        return result
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    # Step 1: Crop current frame to tank ROI
    cur_crop, (rx, ry, rw, rh) = crop_to_roi(frame, roi)
    result.roi_bounds = (rx, ry, rw, rh)
    result.current_crop = cur_crop.copy()

    # Step 2: Crop reference frame to same ROI
    if has_ref:
        ref_crop, _ = crop_to_roi(ref_full, roi)
        result.reference_image = ref_crop.copy()

        # Step 3: Compute CIELAB Delta E color difference
        lab_cov, lab_mask, diff_heatmap = compute_lab_color_difference(
            cur_crop, ref_crop, delta_e_threshold=delta_e_threshold
        )
        result.lab_coverage_pct = lab_cov
        result.difference_image = diff_heatmap

        if lab_cov > 2.0:
            result.color_change_detected = True
            result.threats.append(f"Tank Water Color Shift ({lab_cov:.1f}% ROI coverage)")
    else:
        # No clean reference frame has been captured yet; skip Delta E comparison
        result.reference_image = None
        result.difference_image = None

    lab_changed = (not has_ref) or (result.lab_coverage_pct > 2.0)

    # Step 4: Secondary HSV checks inside ROI
    annotated = frame.copy()

    # Draw tank ROI box on the full frame
    cv2.rectangle(annotated, (rx, ry), (rx + rw, ry + rh), (255, 200, 0), 2)
    cv2.putText(annotated, "TANK ROI", (rx + 5, ry + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 1)

    if lab_changed:
        hsv_crop = cv2.cvtColor(cur_crop, cv2.COLOR_BGR2HSV)

        # Secondary Check A: Sheen / Dye (higher coverage bar reduces indoor tank shadow false positives)
        oil_contours, oil_cov, _ = detect_oil_slick(hsv_crop, cur_crop)
        if oil_contours and oil_cov > 6.5:
            result.oil_detected = True
            result.oil_coverage_pct = round(oil_cov, 1)
            result.oil_contours = len(oil_contours)
            result.threats.append("Surface Sheen / Dark Dye")
            for c in oil_contours:
                cv2.drawContours(cur_crop, [c], -1, (0, 0, 255), 2)

        # Secondary Check B: Algal bloom
        algae_contours, algae_cov, _ = detect_algal_bloom(hsv_crop, cur_crop)
        if algae_contours and algae_cov > 5.0:
            result.algae_detected = True
            result.algae_coverage_pct = round(algae_cov, 1)
            result.algae_contours = len(algae_contours)
            result.threats.append("Algal Bloom Signature")
            for c in algae_contours:
                cv2.drawContours(cur_crop, [c], -1, (0, 255, 0), 2)

        # Secondary Check C: Chemical dye
        chem_contours, chem_cov, _ = detect_chemical(hsv_crop, cur_crop)
        if chem_contours and chem_cov > 2.0:
            result.chemical_detected = True
            result.chemical_coverage_pct = round(chem_cov, 1)
            result.threats.append("Chemical Dye Discoloration")
            for c in chem_contours:
                cv2.drawContours(cur_crop, [c], -1, (0, 165, 255), 2)

    # Total optical coverage strictly from threshold-passing detections
    result.coverage_pct = round(max(
        result.lab_coverage_pct if result.color_change_detected else 0.0,
        result.oil_coverage_pct,
        result.algae_coverage_pct,
        result.chemical_coverage_pct,
    ), 1)

    # Overlay modified ROI back onto annotated full frame
    annotated[ry:ry + rh, rx:rx + rw] = cur_crop

    # Status banner at top of annotated frame
    if result.threats:
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 36), (0, 0, 180), -1)
        threat_text = ", ".join(result.threats[:2])
        cv2.putText(annotated, f"OPTICAL ANOMALY: {threat_text} ({result.coverage_pct}% ROI)",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    else:
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 36), (0, 120, 0), -1)
        cv2.putText(annotated, f"TANK SURFACE CLEAR (Baseline Delta E: {result.coverage_pct}%)",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    result.annotated_image = annotated
    return result


def _open_camera_capture(camera_index: int) -> Optional[Any]:
    """
    What it does: Opens an OpenCV VideoCapture handle on the requested camera index
                  using DirectShow on Windows first, then the default backend fallback.
    Why we need it: Reused cleanly by single-shot snapshot capture and camera source classes.
    """
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap or not cap.isOpened():
        if cap:
            cap.release()
        cap = cv2.VideoCapture(camera_index)
    if not cap or not cap.isOpened():
        if cap:
            cap.release()
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def capture_snapshot_from_device(camera_index: int = 0) -> Optional[np.ndarray]:
    """
    What it does: Opens the selected camera device once, warms up a few frames for exposure,
                  grabs one still frame, and immediately releases the hardware handle.
    Why we need it: Supports switching between Camera 0 (built-in) and Camera 1/2 (external USB)
                    for single-photo inspection without running continuous live analysis.
    """
    cap = _open_camera_capture(camera_index)
    if cap is None:
        return None
    try:
        frame_out: Optional[np.ndarray] = None
        for _ in range(15):
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                frame_out = frame
        return frame_out.copy() if frame_out is not None else None
    finally:
        cap.release()


class LiveCameraSource:
    """Continuously captures frames from a local webcam in a non-blocking background thread."""

    def __init__(self, camera_index: int = 0):
        self.camera_index = camera_index
        self._stop_event = threading.Event()
        self._stop_event.set()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._last_frame_time: float = 0.0

    def start(self):
        if self._thread and self._thread.is_alive() and not self._stop_event.is_set():
            return
        stop_ev = threading.Event()
        self._stop_event = stop_ev
        self._thread = threading.Thread(target=self._capture_loop, args=(stop_ev,), daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

    def set_index(self, new_index: int):
        if self.camera_index != new_index:
            self.stop()
            self.camera_index = new_index
            with self._lock:
                self._latest_frame = None
                self._last_frame_time = 0.0
            self.start()

    def _capture_loop(self, stop_ev: threading.Event):
        while not stop_ev.is_set():
            cap = _open_camera_capture(self.camera_index)
            if cap is None:
                stop_ev.wait(1.0)
                continue
            try:
                while not stop_ev.is_set():
                    ret, frame = cap.read()
                    if ret and frame is not None and frame.size > 0:
                        with self._lock:
                            self._latest_frame = frame.copy()
                            self._last_frame_time = time.time()
                    stop_ev.wait(0.05)  # ~20 FPS background grab without hogging CPU
            finally:
                cap.release()
                stop_ev.wait(0.2)

    def get_latest_frame(self) -> Tuple[Optional[np.ndarray], bool]:
        with self._lock:
            if self._latest_frame is None or (time.time() - self._last_frame_time > 3.0):
                return None, False
            return self._latest_frame.copy(), True
