"""
Project VANTA - Calibration & Baseline Management Module
========================================================
What this module does:
1. Converts raw sensor voltages into real-world units (Relative Turbidity 0-100 and Temperature-Compensated TDS in ppm).
2. Manages clean-water calibration voltages (clear-water V and cloudy-water V).
3. Records baseline clean-water readings to compute normal mean and standard deviation.
4. Generates dynamic statistical Watch and Alert thresholds from clean-water baseline data.
5. Manages baseline sample history used to train the Isolation Forest Machine Learning model.

Why we need it:
Analog sensors fluctuate with temperature, wire resistance, and lighting.
Calibrating to clean water ensures the system only alerts when there is a real physical or chemical change.
"""

import os
import json
import math
import time
from typing import Dict, Any, Tuple, Optional, List

CONFIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "config"))
CALIBRATION_FILE = os.path.join(CONFIG_DIR, "calibration.json")
BASELINE_FILE = os.path.join(CONFIG_DIR, "baseline.json")
BASELINE_SAMPLES_FILE = os.path.join(CONFIG_DIR, "baseline_samples.json")
DECISION_LOG_FILE = os.path.join(CONFIG_DIR, "decision_log.json")

# Default calibration parameters for DFRobot Gravity sensors & pH probe (DFRobot SEN0161 / PH-4502C)
DEFAULT_CALIBRATION = {
    # Turbidity sensor voltage when immersed in clean clear tap water (typically ~3.8V to 4.2V after divider)
    "turb_v_clear": 4.00,
    # Turbidity sensor voltage when immersed in heavily clouded water (e.g. milk, clay, or dye; typically ~1.5V to 2.2V)
    "turb_v_cloudy": 1.80,
    # Nominal temperature if temperature sensor is offline
    "temp_nominal_c": 25.0,
    # Multiplier for Watch threshold (mean + watch_sigma * std)
    "watch_sigma": 2.0,
    # Multiplier for Alert threshold (mean + alert_sigma * std)
    "alert_sigma": 3.0,
    # pH sensor configuration: PH_DIVIDER_RATIO is 1.0 if output <= 3.3V, 1.5 if 10k/20k divider is added
    "ph_divider_ratio": 1.0,
    # Two-point pH calibration buffer points:
    # Buffer 1 (neutral, e.g. 7.00 or 6.86)
    "ph_cal_point1_ph": 7.00,
    "ph_cal_point1_v": 2.50,
    # Buffer 2 (acidic, e.g. 4.01 or 4.00)
    "ph_cal_point2_ph": 4.00,
    "ph_cal_point2_v": 3.05,
    # Derived slope and offset: pH = slope * (ph_v * ph_divider_ratio) + offset
    "ph_slope": -5.4545,
    "ph_offset": 20.636,
}

# Default baseline values if no calibration has been run yet
DEFAULT_BASELINE = {
    "sample_count": 0,
    "last_updated": "Never",
    "temp_c": {
        "mean": 24.5,
        "std": 0.5,
        "watch": 26.0,
        "alert": 27.5,
        "watch_lower": 23.0,
        "watch_upper": 26.0,
        "alert_lower": 21.5,
        "alert_upper": 27.5,
    },
    "turbidity_relative": {"mean": 2.0, "std": 1.5, "watch": 6.0, "alert": 10.0},
    "tds_ppm": {"mean": 120.0, "std": 15.0, "watch": 160.0, "alert": 200.0},
    "ph_val": {"mean": 7.00, "std": 0.15, "watch": 7.30, "alert": 7.45, "watch_lower": 6.70, "watch_upper": 7.30, "alert_lower": 6.55, "alert_upper": 7.45},
}


def load_calibration_config() -> Dict[str, Any]:
    """
    What it does: Reads calibration voltages (clear and cloudy) from the config folder.
    Why we need it: Allows students to tune clear/cloudy voltages without changing Python code.
    """
    if os.path.exists(CALIBRATION_FILE):
        try:
            with open(CALIBRATION_FILE, "r", encoding="utf-8") as f:
                cfg = json.load(f)
                if isinstance(cfg, dict):
                    merged = DEFAULT_CALIBRATION.copy()
                    for k, v in cfg.items():
                        if v is not None:
                            merged[k] = v
                    return merged
        except Exception as e:
            print(f"[!] Warning loading calibration config: {e}")
    return DEFAULT_CALIBRATION.copy()


def save_calibration_config(config_dict: Dict[str, Any]) -> bool:
    """
    What it does: Writes calibration voltage settings to config/calibration.json.
    Why we need it: Remembers the student's calibrated clear and cloudy voltages across restarts.
    """
    os.makedirs(CONFIG_DIR, exist_ok=True)
    try:
        with open(CALIBRATION_FILE, "w", encoding="utf-8") as f:
            json.dump(config_dict, f, indent=2)
        return True
    except Exception as e:
        print(f"[!] Error saving calibration config: {e}")
        return False


def load_baseline() -> Dict[str, Any]:
    """
    What it does: Reads baseline statistics (mean, std, Watch and Alert limits) from config/baseline.json.
    Why we need it: Provides statistical normal reference baselines to the AI agent and threshold checks.
    """
    if os.path.exists(BASELINE_FILE):
        try:
            with open(BASELINE_FILE, "r", encoding="utf-8") as f:
                base = json.load(f)
                if isinstance(base, dict):
                    merged = DEFAULT_BASELINE.copy()
                    for k, v in base.items():
                        if v is not None:
                            merged[k] = v
                    return merged
        except Exception as e:
            print(f"[!] Warning loading baseline config: {e}")
    return DEFAULT_BASELINE.copy()


def save_baseline(baseline_dict: Dict[str, Any]) -> bool:
    """
    What it does: Writes baseline statistics to config/baseline.json.
    Why we need it: Saves clean-water reference statistics captured by the student.
    """
    os.makedirs(CONFIG_DIR, exist_ok=True)
    try:
        with open(BASELINE_FILE, "w", encoding="utf-8") as f:
            json.dump(baseline_dict, f, indent=2)
        return True
    except Exception as e:
        print(f"[!] Error saving baseline: {e}")
        return False


def load_baseline_samples() -> List[Dict[str, float]]:
    """
    What it does: Loads raw history samples collected during clean-water baseline sweeps.
    Why we need it: Used to train the Isolation Forest Machine Learning model.
                    If fewer than 200 samples exist, ML is disabled.
    """
    if os.path.exists(BASELINE_SAMPLES_FILE):
        try:
            with open(BASELINE_SAMPLES_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data
        except Exception as e:
            print(f"[!] Warning loading baseline samples: {e}")
    return []


def save_baseline_samples(samples: List[Dict[str, float]]) -> bool:
    """
    What it does: Appends or writes clean baseline samples to config/baseline_samples.json.
    Why we need it: Preserves the training dataset for the Isolation Forest ML model.
    """
    os.makedirs(CONFIG_DIR, exist_ok=True)
    try:
        with open(BASELINE_SAMPLES_FILE, "w", encoding="utf-8") as f:
            json.dump(samples, f, indent=2)
        return True
    except Exception as e:
        print(f"[!] Error saving baseline samples: {e}")
        return False


def load_decision_log() -> List[Dict[str, Any]]:
    """
    What it does: Loads persisted human-governance operator decision records from config/decision_log.json.
    Why we need it: Ensures the Last Human Decision audit trail survives browser reloads or app restarts.
    """
    if os.path.exists(DECISION_LOG_FILE):
        try:
            with open(DECISION_LOG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return [x for x in data if isinstance(x, dict)]
        except Exception as e:
            print(f"[!] Warning loading decision log: {e}")
    return []


def save_decision_log(entries: List[Dict[str, Any]]) -> bool:
    """
    What it does: Persists human operator approval/rejection log entries to config/decision_log.json.
    Why we need it: Maintains an auditable compliance record across operational reviews.
    """
    os.makedirs(CONFIG_DIR, exist_ok=True)
    try:
        with open(DECISION_LOG_FILE, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2)
        return True
    except Exception as e:
        print(f"[!] Error saving decision log: {e}")
        return False


def calculate_relative_turbidity(raw_volts: float, v_clear: float = 4.00, v_cloudy: float = 1.80) -> float:
    """
    What it does: Converts raw turbidity sensor voltage into a relative index from 0 to 100.
    Why we need it: The DFRobot analog turbidity sensor outputs a higher voltage in clean water
                    (where light easily shines through) and a lower voltage when cloudy.
                    Students must label this index "relative" (0 = clean, 100 = very cloudy), NOT NTU,
                    because high-precision NTU requires a sealed optical nephelometer laboratory standard.
    """
    if raw_volts <= 0.05:
        return 0.0

    # Ensure clear voltage is higher than cloudy voltage
    if v_clear <= v_cloudy:
        v_clear = v_cloudy + 0.5

    # If voltage is higher than clear calibration, it's 0% cloudy
    if raw_volts >= v_clear:
        return 0.0
    # If voltage drops below the cloudy calibration, it's 100% cloudy
    if raw_volts <= v_cloudy:
        return 100.0

    # Linear interpolation between clear (0%) and cloudy (100%)
    fraction = (v_clear - raw_volts) / (v_clear - v_cloudy)
    relative_idx = fraction * 100.0
    return round(float(max(0.0, min(100.0, relative_idx))), 1)


def calculate_tds_ppm(raw_volts: float, temp_c: float = 25.0) -> Tuple[float, str]:
    """
    What it does: Converts analog TDS voltage into approximate parts-per-million (ppm),
                  compensating for water temperature, based on DFRobot's manufacturer formula.
    Why we need it: Water electrical conductivity rises by ~2% for every degree Celsius rise in temperature.
                    Compensating back to 25 C gives a consistent reading.
                    If the value exceeds 1000 ppm, it flags "OUT OF RANGE".
    """
    if raw_volts <= 0.02:
        return 0.0, "0 approximate ppm"

    # Temperature compensation coefficient: 1 + 0.02 * (T - 25 C)
    temp = temp_c if temp_c > -5.0 else 25.0
    comp_coeff = 1.0 + 0.02 * (temp - 25.0)
    if comp_coeff <= 0.1:
        comp_coeff = 1.0

    v_comp = raw_volts / comp_coeff

    # DFRobot Gravity TDS official formula:
    # tds = (133.42 * v^3 - 255.86 * v^2 + 857.39 * v) * 0.5
    tds = (133.42 * (v_comp ** 3) - 255.86 * (v_comp ** 2) + 857.39 * v_comp) * 0.5
    tds = max(0.0, tds)

    if tds > 1000.0:
        return round(tds, 1), "OUT OF RANGE (>1000 ppm)"

    return round(tds, 1), f"{round(tds, 1)} approximate ppm"


def calculate_ph_calibration_coefficients(v1: float, ph1: float, v2: float, ph2: float) -> Tuple[float, float]:
    """
    What it does: Calculates slope and offset for linear two-point pH calibration.
    Why we need it: Translates analog voltage into pH based on standard buffer solutions (e.g. 7.00 and 4.00).
    """
    if abs(v2 - v1) < 0.001:
        return 0.0, 7.00
    slope = (ph2 - ph1) / (v2 - v1)
    offset = ph1 - (slope * v1)
    return round(slope, 4), round(offset, 4)


def calculate_ph(raw_volts: float, config: Optional[Dict[str, Any]] = None) -> Tuple[float, str, bool]:
    """
    What it does: Converts analog pH sensor voltage into approximate pH using two-point calibration.
                  Applies PH_DIVIDER_RATIO (1.0 if output <= 3.3V, 1.5 if 10k/20k divider is added).
                  Checks whether the calculated pH falls strictly within 0.0 to 14.0.
    Why we need it: Glass electrode probes (DFRobot Gravity / PH-4502C) output analog voltage.
                    Values outside 0 to 14 indicate a fault or disconnected probe.
    Returns:
        (ph_val, ph_status, is_valid)
        e.g. (7.02, "approximate pH", True) or (0.0, "SENSOR FAULT: UNPLUGGED", False)
    """
    if config is None:
        config = load_calibration_config()

    # If voltage is near zero, probe is disconnected / unplugged
    if raw_volts <= 0.05:
        return 0.0, "SENSOR FAULT: UNPLUGGED", False

    divider_ratio = float(config.get("ph_divider_ratio", 1.0))
    # Actual voltage at module before divider
    v_actual = raw_volts * divider_ratio

    slope = float(config.get("ph_slope", -5.4545))
    offset = float(config.get("ph_offset", 20.636))

    # Two-point linear formula: pH = slope * V + offset
    ph_calc = slope * v_actual + offset

    # Physical validity check: standard pH scale is 0.0 to 14.0
    if ph_calc < 0.0 or ph_calc > 14.0:
        return round(float(ph_calc), 2), "FAULT: OUT OF RANGE (0-14)", False

    return round(float(ph_calc), 2), "approximate pH", True


def compute_baseline_stats(samples: List[Dict[str, float]], config: Dict[str, Any]) -> Dict[str, Any]:
    """
    What it does: Takes recorded clean-water samples and computes mean, standard deviation,
                  Watch limits, and Alert limits for each sensor (including pH).
    Why we need it: Dynamically sets alert triggers based on the student's actual water sample,
                    rather than guessing arbitrary fixed thresholds.
    """
    if not samples:
        return DEFAULT_BASELINE.copy()

    n = len(samples)
    w_sig = config.get("watch_sigma", 2.0)
    a_sig = config.get("alert_sigma", 3.0)

    stats = {
        "sample_count": n,
        "last_updated": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    for key in ["temp_c", "turbidity_relative", "tds_ppm", "ph_val"]:
        vals = [
            float(s[key])
            for s in samples
            if isinstance(s, dict)
            and key in s
            and s.get(key) is not None
            and not isinstance(s.get(key), bool)
            and isinstance(s.get(key), (int, float))
            and math.isfinite(float(s[key]))
        ]
        if not vals:
            default_key = DEFAULT_BASELINE.get(key, {"mean": 0.0, "std": 0.0, "watch": 0.0, "alert": 0.0})
            stats[key] = default_key.copy()
            continue

        mean = sum(vals) / len(vals)
        denom = (len(vals) - 1) if len(vals) > 1 else 1
        variance = sum((x - mean) ** 2 for x in vals) / denom
        std = variance ** 0.5
        
        # Enforce minimum std to prevent division by zero in clean static water
        effective_std = max(std, 0.05 if key == "ph_val" else (0.5 if key == "temp_c" else 0.1))

        watch_threshold = round(mean + (w_sig * effective_std), 2)
        alert_threshold = round(mean + (a_sig * effective_std), 2)

        if key in ("ph_val", "temp_c"):
            watch_lower = round(mean - (w_sig * effective_std), 2)
            watch_upper = round(mean + (w_sig * effective_std), 2)
            alert_lower = round(mean - (a_sig * effective_std), 2)
            alert_upper = round(mean + (a_sig * effective_std), 2)
            stats[key] = {
                "mean": round(mean, 2),
                "std": round(std, 2),
                "watch": watch_upper,
                "alert": alert_upper,
                "watch_lower": watch_lower,
                "watch_upper": watch_upper,
                "alert_lower": alert_lower,
                "alert_upper": alert_upper,
            }
        else:
            stats[key] = {
                "mean": round(mean, 2),
                "std": round(std, 2),
                "watch": watch_threshold,
                "alert": alert_threshold,
            }

    return stats
