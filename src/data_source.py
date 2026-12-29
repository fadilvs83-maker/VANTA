"""
Project VANTA - Telemetry Data Source Module
============================================
What this module does:
1. Manages real hardware serial communication with the classic ESP32 DevKit over USB (SerialSource).
2. Runs a background worker thread with automatic reconnection, JSON parsing, and malformed-line rejection.
3. Enforces a 3-second timeout: if the ESP32 stops transmitting, it cleanly reports "NO DATA".
4. Provides an offline bench SimulatorSource covering realistic classroom scenarios:
   - normal (clean water)
   - dye/oil-like (clouded/dark water, turbidity voltage drops)
   - salt (dissolved salts, TDS spikes)
   - clay (heavy particulate turbidity)
   - acid (acidic solution, pH ~4)
   - base (basic/alkaline solution, pH ~9)
   - sensor_fault (disconnected probe test; e.g. pH probe unplugged, ok=0 while others work)
5. Ingests strictly the 4 physical hardware sensors (DS18B20 temperature, Turbidity, TDS, pH).
6. Sensor numbers NEVER originate from OpenCV detections (Fix 1).

Why we need it:
Separates hardware data acquisition from UI and reasoning logic, ensuring reliable streaming.
"""

import os
import sys
import time
import json
import math
import random
import threading
from collections import deque
from dataclasses import dataclass
from typing import Optional, List, Dict, Any, Tuple, Callable

# Ensure local sibling modules can be imported regardless of execution working directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import serial
    import serial.tools.list_ports
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False

from calibration import (
    DEFAULT_CALIBRATION,
    load_calibration_config,
    calculate_relative_turbidity,
    calculate_tds_ppm,
    calculate_ph,
)


@dataclass
class SensorReading:
    """
    What it is: A clean, verified snapshot of readings from the 4 real sensors.
    Why we need it: Standardizes data passed to the UI, Machine Learning model, and AI agent.
    """
    timestamp: float
    temp_c: float                 # Temperature in degrees Celsius from DS18B20
    turb_v: float                 # Turbidity sensor voltage (0.0 to 4.5 V after 1.5x divider)
    tds_v: float                  # TDS sensor voltage (0.0 to 2.3 V from ESP32 GPIO 35)
    ph_v: float                   # pH sensor voltage (0.0 to 3.3 V from ESP32 GPIO 32)
    turbidity_relative: float     # Relative turbidity index (0 = clear water, 100 = very cloudy)
    tds_ppm: float                # Temperature-compensated TDS in approximate ppm
    tds_status: str               # "approximate ppm" or "OUT OF RANGE (>1000 ppm)"
    ph_val: float                 # Approximate pH (0.0 to 14.0) from two-point calibration
    ph_status: str                # "approximate pH" or "FAULT: OUT OF RANGE (0-14)"
    ok_temp: int                  # 1 = healthy probe, 0 = sensor fault / disconnected
    ok_turb: int                  # 1 = healthy GPIO 34 input, 0 = fault / out of bounds
    ok_tds: int                   # 1 = healthy GPIO 35 input, 0 = fault / out of bounds
    ok_ph: int                    # 1 = healthy GPIO 32 input, 0 = fault / probe unplugged
    is_connected: bool            # True if valid telemetry arrived within the last 3.0 seconds
    mode: str                     # "LIVE (ESP32)" or "SIMULATED"


def get_available_com_ports() -> List[str]:
    """
    What it does: Returns a list of active serial COM port names (e.g. ['COM3', 'COM4']).
    Why we need it: Populates the port dropdown in the Streamlit sidebar so users can pick their ESP32.
    """
    if not SERIAL_AVAILABLE:
        return []
    try:
        ports = serial.tools.list_ports.comports()
        return [p.device for p in ports]
    except Exception:
        return []


def get_available_com_ports_detailed() -> List[Tuple[str, str]]:
    """
    Returns [(device, display_label)] with USB-UART hardware descriptions so
    users can tell an ESP32 bridge apart from built-in motherboard ports like COM1.
    """
    if not SERIAL_AVAILABLE:
        return []
    try:
        ports = serial.tools.list_ports.comports()
        out = []
        for p in ports:
            desc = (p.description or "").strip()
            label = f"{p.device} — {desc}" if desc and desc != p.device else p.device
            out.append((p.device, label))
        return out
    except Exception:
        return []


class SerialSource:
    """
    What it does: Manages USB-serial communication with the ESP32 in a non-blocking background thread.
    Why we need it: Reading serial in the main Streamlit thread would freeze the web page.
                    This worker thread constantly listens, keeps the freshest packet,
                    and handles cable disconnects gracefully.
    """

    def __init__(self, port: Optional[str] = None, baud: int = 115200):
        self.port = port
        self.baud = baud
        self._stop_event = threading.Event()
        self._stop_event.set()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()

        # Last parsed packet from the ESP32
        self._last_raw_json: Optional[Dict[str, Any]] = None
        self._last_receive_time: float = 0.0

        # Per-channel median smoothing windows and fault-debounce state
        self._chan_hist: Dict[str, deque] = {
            "temp": deque(maxlen=4),
            "turb": deque(maxlen=4),
            "tds": deque(maxlen=4),
            "ph": deque(maxlen=4),
        }
        self._fault_streak: Dict[str, int] = {"temp": 0, "turb": 0, "tds": 0, "ph": 0}
        self._last_good_v: Dict[str, Optional[float]] = {"temp": None, "turb": None, "tds": None, "ph": None}

    def _reset_stabilizers(self):
        """Clears rolling smoothing and fault-debounce buffers when switching ports or disconnecting."""
        for q in self._chan_hist.values():
            q.clear()
        for k in self._fault_streak:
            self._fault_streak[k] = 0
            self._last_good_v[k] = None

    def start(self):
        """
        What it does: Starts the background listener thread if not already running.
        Why we need it: Initiates serial listening without blocking the Streamlit app.
        """
        if not self._stop_event.is_set() and self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def stop(self):
        """
        What it does: Signals the background listener thread to stop.
        Why we need it: Cleanly closes ports when switching configurations.
        """
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        if self._thread is None or not self._thread.is_alive():
            self._thread = None

    def set_port(self, new_port: Optional[str]):
        """
        What it does: Switches the COM port when the student selects a different port in the UI.
        Why we need it: Allows hot-swapping USB ports without restarting Python.
        """
        if self.port != new_port:
            self.stop()
            self.port = new_port
            with self._lock:
                self._last_raw_json = None
                self._last_receive_time = 0.0
                self._reset_stabilizers()
            if new_port:
                self.start()

    def _stabilize_channel(
        self,
        name: str,
        raw_val: float,
        raw_ok: int,
        is_valid_fn: Callable[[float], bool],
    ) -> Tuple[float, int]:
        """
        What it does: Applies a 4-packet median smoothing window to valid analog voltages
                      and absorbs 1-2 packet transient glitches before latching SENSOR FAULT.
        Why we need it: Breadboard jumper jitter and ESP32 ADC1 mux switching can cause
                        single-packet 0V/spike drops that otherwise flash false SENSOR FAULTs.
        """
        is_ok_now = bool(raw_ok) and math.isfinite(raw_val) and bool(is_valid_fn(raw_val))
        if is_ok_now:
            self._fault_streak[name] = 0
            hist = self._chan_hist[name]
            hist.append(raw_val)
            sorted_vals = sorted(hist)
            mid = len(sorted_vals) // 2
            smoothed = (
                sorted_vals[mid]
                if len(sorted_vals) % 2 == 1
                else (sorted_vals[mid - 1] + sorted_vals[mid]) / 2.0
            )
            self._last_good_v[name] = smoothed
            return round(smoothed, 3), 1

        self._fault_streak[name] += 1
        last_good = self._last_good_v.get(name)
        if last_good is not None and self._fault_streak[name] < 3:
            return round(last_good, 3), 1

        self._chan_hist[name].clear()
        self._last_good_v[name] = None
        return raw_val, 0

    def _ingest_packet(self, parsed: Dict[str, Any], rx_time: float, calib: Optional[Dict[str, Any]] = None):
        """Normalizes, smooths, and debounces an incoming live ESP32 JSON packet."""
        stabilized = dict(parsed)
        ok_raw = parsed.get("ok", [1, 1, 1, 1])
        ok_list = list(ok_raw) if isinstance(ok_raw, list) and len(ok_raw) >= 4 else [0, 0, 0, 0]
        calib_cfg = calib if calib is not None else load_calibration_config()

        def _num_or(key: str, default: float) -> Tuple[float, bool]:
            try:
                val = float(parsed.get(key, default))
                return (val, math.isfinite(val))
            except (TypeError, ValueError):
                return default, False

        def _ph_in_range(v: float) -> bool:
            if not (0.10 <= v <= 3.30):
                return False
            _, _, is_valid = calculate_ph(v, config=calib_cfg)
            return is_valid

        def _temp_in_range(c: float) -> bool:
            return (-5.0 <= c <= 70.0) and (abs(c - (-127.0)) > 0.1) and (abs(c - 85.0) > 0.1)

        temp_c, temp_num = _num_or("temp_c", -127.0)
        raw_temp_ok = int(ok_list[0]) if temp_num and str(ok_list[0]).lstrip("-").isdigit() else 0
        turb_v, turb_num = _num_or("turb_v", 0.0)
        tds_v, tds_num = _num_or("tds_v", 0.0)
        ph_v, ph_num = _num_or("ph_v", 0.0)

        raw_turb_ok = int(ok_list[1]) if turb_num and str(ok_list[1]).lstrip("-").isdigit() else 0
        if raw_turb_ok == 0 and turb_num and 4.45 < turb_v <= 4.90:
            raw_turb_ok = 1
        raw_tds_ok = int(ok_list[2]) if tds_num and str(ok_list[2]).lstrip("-").isdigit() else 0
        raw_ph_ok = int(ok_list[3]) if ph_num and str(ok_list[3]).lstrip("-").isdigit() else 0

        with self._lock:
            temp_s, temp_ok_s = self._stabilize_channel("temp", temp_c, raw_temp_ok, _temp_in_range)
            turb_s, turb_ok_s = self._stabilize_channel("turb", turb_v, raw_turb_ok, lambda v: 0.05 < v <= 4.90)
            tds_s, tds_ok_s = self._stabilize_channel("tds", tds_v, raw_tds_ok, lambda v: v > 0.05)
            ph_s, ph_ok_s = self._stabilize_channel("ph", ph_v, raw_ph_ok, _ph_in_range)

            stabilized["temp_c"] = round(temp_s, 2)
            stabilized["turb_v"] = turb_s
            stabilized["tds_v"] = tds_s
            stabilized["ph_v"] = ph_s
            stabilized["ok"] = [temp_ok_s, turb_ok_s, tds_ok_s, ph_ok_s]

            self._last_raw_json = stabilized
            self._last_receive_time = rx_time

    def _read_loop(self):
        """
        What it does: Internal loop that repeatedly connects, reads JSON lines, and stores the latest reading.
        Why we need it: Automatically reconnects if the USB cable is unplugged and plugged back in.
        """
        while not self._stop_event.is_set():
            if not self.port or not SERIAL_AVAILABLE:
                self._stop_event.wait(0.5)
                continue

            ser = None
            try:
                ser = serial.Serial(self.port, self.baud, timeout=1.0)
                # Flush input buffer on initial connection to discard stale partial bytes
                ser.reset_input_buffer()

                while not self._stop_event.is_set():
                    line_bytes = ser.readline()
                    if not line_bytes:
                        continue

                    line_str = line_bytes.decode("utf-8", errors="ignore").strip()
                    if not line_str or not line_str.startswith("{"):
                        continue

                    try:
                        parsed = json.loads(line_str)
                        if (
                            isinstance(parsed, dict)
                            and "temp_c" in parsed
                            and "turb_v" in parsed
                            and "tds_v" in parsed
                            and "ph_v" in parsed
                        ):
                            self._ingest_packet(parsed, time.time())
                    except json.JSONDecodeError:
                        # Ignore partial or malformed lines from serial noise
                        continue

            except (serial.SerialException, OSError):
                # Connection dropped or port unavailable; invalidate stale cache and attempt reconnect
                with self._lock:
                    self._last_raw_json = None
                    self._reset_stabilizers()
                self._stop_event.wait(1.0)
            finally:
                if ser and ser.is_open:
                    try:
                        ser.close()
                    except Exception:
                        pass
                if not self._stop_event.is_set():
                    self._stop_event.wait(0.5)

    def get_latest_reading(self, calib: Optional[Dict[str, Any]] = None) -> SensorReading:
        """
        What it does: Retrieves the freshest reading from the background thread.
                      Applies calibration formulas (Relative Turbidity, TDS ppm, and Approximate pH).
                      Enforces a 3-second timeout: if nothing arrived in 3 seconds, returns is_connected=False ("NO DATA").
        Why we need it: Called on every Streamlit page rerun to display live data.
        """
        now = time.time()
        with self._lock:
            data = self._last_raw_json
            rx_time = self._last_receive_time

        # Check for 3.5-second communication timeout (tolerates 1s loop + USB serial jitter)
        if data is None or (now - rx_time > 3.5):
            return SensorReading(
                timestamp=now,
                temp_c=0.0,
                turb_v=0.0,
                tds_v=0.0,
                ph_v=0.0,
                turbidity_relative=0.0,
                tds_ppm=0.0,
                tds_status="NO DATA",
                ph_val=7.0,
                ph_status="NO DATA",
                ok_temp=0,
                ok_turb=0,
                ok_tds=0,
                ok_ph=0,
                is_connected=False,
                mode="LIVE (ESP32)"
            )

        if calib is None:
            calib = load_calibration_config()
        v_clear = calib.get("turb_v_clear", 4.00)
        v_cloudy = calib.get("turb_v_cloudy", 1.80)

        ok_raw = data.get("ok", [1, 1, 1, 1])
        ok_list = ok_raw if isinstance(ok_raw, list) else [0, 0, 0, 0]
        try:
            ok_temp = int(ok_list[0]) if len(ok_list) > 0 else 0
            ok_turb = int(ok_list[1]) if len(ok_list) > 1 else 0
            ok_tds = int(ok_list[2]) if len(ok_list) > 2 else 0
            ok_ph = int(ok_list[3]) if len(ok_list) > 3 else 0
        except (TypeError, ValueError):
            ok_temp, ok_turb, ok_tds, ok_ph = 0, 0, 0, 0

        def _safe_float(key: str, default: float, ok_flag: int):
            try:
                val = float(data.get(key, default))
                if not math.isfinite(val):
                    return default, 0
                return val, ok_flag
            except (TypeError, ValueError):
                return default, 0

        temp_c, ok_temp = _safe_float("temp_c", -127.0, ok_temp)
        if temp_c < -5.0 or temp_c > 70.0 or abs(temp_c - (-127.0)) <= 0.1 or abs(temp_c - 85.0) <= 0.1:
            ok_temp = 0
        turb_v, ok_turb = _safe_float("turb_v", 0.0, ok_turb)
        tds_v, ok_tds = _safe_float("tds_v", 0.0, ok_tds)
        ph_v, ok_ph = _safe_float("ph_v", 0.0, ok_ph)

        # Compute relative turbidity (0 = clear, 100 = very cloudy)
        turb_rel = calculate_relative_turbidity(turb_v, v_clear=v_clear, v_cloudy=v_cloudy)
        if turb_v <= 0.05:
            ok_turb = 0
        elif ok_turb == 0 and 4.45 < turb_v <= 4.90:
            # Older ESP32 sketches cap turb_ok at 4.45V; rescue valid 5V clear-water readings in Python
            ok_turb = 1

        # Compute approximate TDS ppm with nominal 25C reference when temp probe is inactive
        tds_val, tds_stat = calculate_tds_ppm(tds_v, temp_c=(temp_c if ok_temp else 25.0))
        if tds_v <= 0.05:
            ok_tds = 0
            tds_val = 0.0
            tds_stat = "SENSOR FAULT: DISCONNECTED"
        elif ok_tds == 0 and tds_val > 1000.0 and tds_v <= 2.45:
            # Saturated high-salinity water (>1000 ppm) near 2.4V is an alertable OUT OF RANGE event, not a loose pin
            ok_tds = 1
        elif ok_tds == 0:
            tds_val = 0.0
            tds_stat = "SENSOR FAULT: DISCONNECTED"

        # Compute approximate pH with two-point calibration
        ph_val, ph_stat, ph_valid = calculate_ph(ph_v, config=calib)
        if not ph_valid or ok_ph == 0:
            ok_ph = 0
            if ph_stat == "approximate pH":
                ph_stat = "SENSOR FAULT: UNPLUGGED"

        return SensorReading(
            timestamp=rx_time,
            temp_c=round(temp_c, 2),
            turb_v=round(turb_v, 2),
            tds_v=round(tds_v, 2),
            ph_v=round(ph_v, 2),
            turbidity_relative=turb_rel,
            tds_ppm=tds_val,
            tds_status=tds_stat,
            ph_val=ph_val,
            ph_status=ph_stat,
            ok_temp=ok_temp,
            ok_turb=ok_turb,
            ok_tds=ok_tds,
            ok_ph=ok_ph,
            is_connected=True,
            mode="LIVE (ESP32)"
        )

    # Convenience alias for unified source interface
    get_reading = get_latest_reading


class SimulatorSource:
    """
    What it does: Generates realistic benchmark telemetry for classroom demonstrations
                  without requiring physical hardware connected.
    Why we need it: Allows operators and testers to explore scenarios (normal water, dye/oil, salt, clay, acid, base, sensor fault)
                    reliably when testing away from the physical tank or bench.
    """

    def __init__(self):
        self.current_scenario = "normal"

    def get_reading(self, scenario: str = "normal", calib: Optional[Dict[str, Any]] = None) -> SensorReading:
        """
        What it does: Produces simulated telemetry matching the 4-sensor hardware profile.
        Why we need it: Generates the SAME 4 sensors only, strictly matching what the ESP32 outputs.
        """
        self.current_scenario = scenario
        now = time.time()
        if calib is None:
            calib = DEFAULT_CALIBRATION.copy()
        v_clear = calib.get("turb_v_clear", 4.00)
        v_cloudy = calib.get("turb_v_cloudy", 1.80)

        if scenario == "dye/oil-like":
            # Clouded, dark dye or oil-like liquid: turbidity voltage drops to ~2.05 V; pH unaffected (~7.0)
            temp_c = round(random.uniform(24.2, 25.4), 2)
            turb_v = round(random.uniform(1.98, 2.25), 2)
            tds_v = round(random.uniform(0.30, 0.45), 2)
            ph_v = round(random.uniform(2.48, 2.52), 2)  # Neutral pH 7.00
            ok_temp, ok_turb, ok_tds, ok_ph = 1, 1, 1, 1

        elif scenario == "salt":
            # Dissolved kitchen salt added: TDS voltage spikes up significantly to ~1.40 V
            temp_c = round(random.uniform(24.5, 25.8), 2)
            turb_v = round(random.uniform(3.82, 3.98), 2)  # water remains clear
            tds_v = round(random.uniform(1.30, 1.60), 2)   # electrical conductivity jumps
            ph_v = round(random.uniform(2.47, 2.53), 2)   # Neutral pH 7.00
            ok_temp, ok_turb, ok_tds, ok_ph = 1, 1, 1, 1

        elif scenario == "clay":
            # Suspended clay or silt particles: heavy turbidity (~80-98% relative variance)
            temp_c = round(random.uniform(24.0, 25.0), 2)
            turb_v = round(random.uniform(1.84, 2.25), 2)
            tds_v = round(random.uniform(0.40, 0.60), 2)
            ph_v = round(random.uniform(2.46, 2.52), 2)
            ok_temp, ok_turb, ok_tds, ok_ph = 1, 1, 1, 1

        elif scenario == "acid":
            # Acidic solution (e.g. vinegar/lemon): pH about 4.0 (voltage rises to ~3.05 V)
            temp_c = round(random.uniform(24.4, 25.2), 2)
            turb_v = round(random.uniform(3.85, 3.98), 2)
            tds_v = round(random.uniform(0.45, 0.60), 2)
            ph_v = round(random.uniform(3.02, 3.08), 2)   # Corresponds to ~pH 4.0
            ok_temp, ok_turb, ok_tds, ok_ph = 1, 1, 1, 1

        elif scenario == "base":
            # Alkaline/basic solution (e.g. baking soda/soap): pH about 9.0 (voltage drops to ~2.13 V)
            temp_c = round(random.uniform(24.4, 25.2), 2)
            turb_v = round(random.uniform(3.84, 3.98), 2)
            tds_v = round(random.uniform(0.55, 0.75), 2)
            ph_v = round(random.uniform(2.10, 2.16), 2)   # Corresponds to ~pH 9.0
            ok_temp, ok_turb, ok_tds, ok_ph = 1, 1, 1, 1

        elif scenario == "thermal":
            # Warm industrial / desalination outfall thermal plume (~32-36 C) with clean water clarity
            temp_c = round(random.uniform(32.0, 36.0), 2)
            turb_v = round(random.uniform(3.86, 3.98), 2)
            tds_v = round(random.uniform(0.32, 0.44), 2)
            ph_v = round(random.uniform(2.48, 2.52), 2)
            ok_temp, ok_turb, ok_tds, ok_ph = 1, 1, 1, 1

        elif scenario == "sensor_fault":
            # Disconnected probe test: pH probe unplugged (0.02V, ok_ph=0), while other sensors work
            temp_c = round(random.uniform(24.3, 24.8), 2)
            turb_v = round(random.uniform(3.88, 3.98), 2)
            tds_v = round(random.uniform(0.30, 0.38), 2)
            ph_v = 0.02  # Unplugged / stuck at ground
            ok_temp, ok_turb, ok_tds, ok_ph = 1, 1, 1, 0

        elif scenario == "compound_stress":
            # Compound edge case: pH probe unplugged while elevated clay turbidity and mild TDS rise occur
            temp_c = round(random.uniform(24.2, 25.0), 2)
            turb_v = round(random.uniform(2.10, 2.40), 2)
            tds_v = round(random.uniform(0.75, 0.95), 2)
            ph_v = 0.02  # Unplugged pH probe
            ok_temp, ok_turb, ok_tds, ok_ph = 1, 1, 1, 0

        else:
            # "normal" clean water baseline (turb <=5.5%, pH ~7.00, TDS ~120 ppm)
            temp_c = round(random.uniform(24.3, 24.9), 2)
            turb_v = round(random.uniform(3.88, 3.98), 2)
            tds_v = round(random.uniform(0.28, 0.38), 2)
            ph_v = round(random.uniform(2.48, 2.52), 2)
            ok_temp, ok_turb, ok_tds, ok_ph = 1, 1, 1, 1

        turb_rel = calculate_relative_turbidity(turb_v, v_clear=v_clear, v_cloudy=v_cloudy)
        tds_val, tds_stat = calculate_tds_ppm(tds_v, temp_c=temp_c)
        ph_val, ph_stat, ph_valid = calculate_ph(ph_v, config=calib)
        if not ph_valid or ok_ph == 0:
            ok_ph = 0
            if ph_stat == "approximate pH":
                ph_stat = "SENSOR FAULT: UNPLUGGED"

        return SensorReading(
            timestamp=now,
            temp_c=temp_c,
            turb_v=turb_v,
            tds_v=tds_v,
            ph_v=ph_v,
            turbidity_relative=turb_rel,
            tds_ppm=tds_val,
            tds_status=tds_stat,
            ph_val=ph_val,
            ph_status=ph_stat,
            ok_temp=ok_temp,
            ok_turb=ok_turb,
            ok_tds=ok_tds,
            ok_ph=ok_ph,
            is_connected=True,
            mode="SIMULATED"
        )
