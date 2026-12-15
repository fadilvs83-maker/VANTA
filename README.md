# Project VANTA — Coastal Desalination Intake Early-Warning System

> **Tatweer Hackathon — Edition 2: Al Dhafra (Track 1: Environment)**  
> **Team VANTA:** Ihsaan Niyas *(Team Leader)* · Advaith Ashok · Aban Nizar · Muhammed Fadil vs

**Project VANTA** (**V**isual & Oceanographic Anomaly Detection for Municipal Water Protection) is a low-cost (`<$100`) early-warning monitoring core built to protect coastal desalination water intakes in **Al Dhafra**.

- **Target Place & Users:** Coastal desalination intake operators and coastal water-safety staff in **Al Dhafra** (e.g., coastal intake infrastructure around Al Mirfa / Shuweihat).
- **Phase 2 AUV Concept Study (Design Vision):** [https://vanta-pl58p7.freebuff.site/](https://vanta-pl58p7.freebuff.site/) *(conceptual 3D CAD study — not claimed as built hardware)*
- **Built & Working Now (This Repository):** Physical ESP32 multi-sensor node + OpenCV surface anomaly detection + deterministic Python risk scoring + Streamlit operator command dashboard.

---

## 1. The Problem in Al Dhafra

Over three-quarters of coastal drinking water depends on desalination plants along a busy Gulf coastline exposed to oil leaks, illegal dumping, sediment plumes, and chemical runoff. Existing early-warning methods rely heavily on periodic manual water sampling or expensive single-point buoys—meaning contamination can reach intake pipes before operators have time to divert water or protect Reverse Osmosis (RO) membranes.

---

## 2. What Is Built & Working Now (Honest Engineering Scope)

To build **the smallest working core that can be physically tested and proven**, Team VANTA separated the **active coastal intake monitoring core** (built in this repository) from the **future mobile AUV roadmap**:

### ✅ Built & Runnable in This Repository
1. **ESP32 Sensor Node (`firmware/vanta_esp32/vanta_esp32.ino`):**
   - Target MCU: Classic **ESP32 DevKit (`ESP-WROOM-32`)** streaming 1 Hz JSON telemetry over USB serial (`115200` baud) with trimmed-mean 50 Hz ripple rejection and per-probe fault flags (`ok`).
   - **Temperature (`GPIO 4` OneWire + 4.7kΩ pull-up):** Waterproof **DS18B20** digital temperature probe tracking thermal plumes (`°C`) and driving live `+2%/°C` TDS temperature compensation.
   - **Turbidity (`GPIO 34`):** DFRobot Gravity analog turbidity probe (`0–100%` relative turbidity index).
   - **TDS (`GPIO 35` + `GPIO 27` isolation switch):** Gravity analog TDS probe (`approximate ppm`, `>1000 ppm` range guard). `GPIO 27` powers TDS **off** during pH reads to eliminate galvanic interference in common water.
   - **pH (`GPIO 32`):** Two-point buffer-calibrated (`pH 4.00` / `7.00`) analog pH probe (`0–14` scale) for acidic/alkaline chemical discharges.
2. **Optical Water Inspection (`src/opencv_detector.py`):**
   - Webcam or uploaded tank photo cropped to a configurable Region of Interest (ROI).
   - **CIELAB $\Delta E$** color-difference heatmap against a captured clean reference frame, plus secondary **HSV** checks for dark oil-like sheen, algae, and chemical dyes.
   - Strictly isolated from physical probe values (OpenCV never fabricates sensor numbers).
3. **Deterministic Risk & ML Engine (`src/vanta_agent.py`, `src/calibration.py`):**
   - Transparent **0–100 Risk Score** (`Turbidity: 25`, `TDS: 20`, `pH: 15`, `Temperature: 15`, `Optical: 15`, `4D Isolation Forest ML: 10`).
   - Automatically excludes faulted probes (`ok = 0`) from scoring and adjusts sensor confidence.
   - Clean-water baseline capture computes Watch/Alert thresholds and retrains the 4-feature Isolation Forest once `200+` clean baseline samples are collected.
4. **Command Center & Human-in-the-Loop Governance (`src/app.py`, `src/vanta_llm.py`):**
   - **Real Data Default + Explicit Demo Mode:** Starts in strictly real `LIVE (ESP32)` USB serial (`NO DATA` standby if silent >3.5s) and real webcam/uploaded frames against [`clean reference.jpeg`](clean%20reference.jpeg). An explicit **Demo mode** toggle under **Hardware connection** (plus the **Examples & demo** tab) demonstrates oil-spill, algal-bloom, thermal-plume, clay, salinity, pH, and probe-fault logic without modifying persistent logs or baselines.
   - **The Last Human Decision:** Zero electrical or software link to valves or actuators. Operators must manually review telemetry and click `[APPROVE SHUTDOWN]` or `[REJECT: FALSE ALARM]`, creating a persistent timestamped audit trail (`config/decision_log.json`).
   - **Orca Co-Pilot:** Optional Google Gemini (or offline rule-based) assistant isolated in an advisory card so AI output can never alter risk scores.

### 🗺️ Future Phase 2 Roadmap (Not Built / Not Claimed)
- Autonomous Underwater Vehicle (AUV) composite pressure hull & vectored brushless thrusters ([3D CAD study](https://vanta-pl58p7.freebuff.site/))
- `ESP32-S3` flight controller, external 16-bit `ADS1115` ADC, 9-axis IMU, hydrostatic depth sensor, DVL navigation, and obstacle-avoidance sonar
- Dedicated oceanographic salinity (PSU) probe and solar offshore docking station

---

## 3. Repository Structure

```text
VANTA/
├── docs/
│   └── milestone3/
│       ├── README.md            # Dec 15 working-core trial notes & 2-reviewer feedback
│       ├── live_tank_test_demo.mp4
│       └── *.jpg                # Benchtop rig & live COM5 dashboard photos
├── firmware/
│   └── vanta_esp32/
│       └── vanta_esp32.ino      # Active ESP32-WROOM-32 telemetry & GPIO 27 isolation firmware
├── src/
│   ├── app.py                   # Streamlit Coastal Defense Command Center dashboard
│   ├── data_source.py           # USB Serial telemetry reader (SerialSource)
│   ├── opencv_detector.py       # Tank ROI crop, CIELAB Delta E & HSV anomaly detector
│   ├── vanta_agent.py           # Deterministic 0-100 risk engine & 4D Isolation Forest
│   ├── calibration.py           # Calibration curves, baseline statistics & JSON persistence
│   └── vanta_llm.py             # Orca Gemini/offline co-pilot (strictly advisory)
├── tools/
│   └── serial_test.py           # Standalone CLI diagnostic for verifying ESP32 wiring
├── config/
│   ├── baseline.json            # Clean-water Watch/Alert statistical thresholds
│   └── calibration.json         # Turbidity & 2-point pH calibration parameters
├── .streamlit/
│   ├── config.toml              # Monochrome dark theme aligned with VANTA design system
│   └── secrets.toml.example     # Template for optional GEMINI_API_KEY
├── clean reference.jpeg         # Saved clean-water tank reference photo for CIELAB Delta E
├── requirements.txt
└── run_dashboard.bat            # Windows launcher
```

---

## 4. Quick Start

### Prerequisites
- Python 3.10+ (verified on Python 3.14)
- Optional: Classic ESP32 DevKit flashed with `firmware/vanta_esp32/vanta_esp32.ino` + USB webcam

### Install & Run
```bash
pip install -r requirements.txt
streamlit run src/app.py
```
On Windows, you can also run `run_dashboard.bat`.

### Optional: Enable Cloud Orca AI Summary
1. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`
2. Add your `GEMINI_API_KEY` (never commit `.streamlit/secrets.toml` — it is ignored by `.gitignore`)
3. Without an API key, Orca automatically runs in verified **Offline Mode**.

### Verify ESP32 Serial Hardware Independently
```bash
python tools/serial_test.py
```

---

## 5. Tatweer Al Dhafra Delivery & Proof Plan (Dec 10 – Dec 19, 2026)

- **Dec 10 (Check-in 2):** Public repository, Al Dhafra implementation plan, and working hardware/software core published.
- **Dec 11–12:** Complete live water-tank calibration (`200+` clean baseline samples) and log controlled contamination trials (vegetable-oil sheen, clay turbidity, high-TDS salt, acid/base shifts, and unplugged-probe fault isolation).
- **Dec 13–15 (Milestone 3 — Submitted):** Conducted live ESP32 benchtop tank tests and collected signed evaluations from **2 external reviewers** (Assistant HOD & 2nd-year BSc student). Evidence, photos, live demo video, and tester findings (including turbidity probe fault quarantine) are documented in [`docs/milestone3/README.md`](docs/milestone3/README.md).
- **Dec 16–19 (Final Submission):** Replace/recalibrate the faulty turbidity module, capture `200+` clean baseline samples to activate the 4D Isolation Forest model, run paired webcam + ESP32 trials, and publish final accuracy/latency benchmarks.

---

## 6. Team VANTA & Transparency Note

| Member | Role |
| :--- | :--- |
| **Ihsaan Niyas** | Team Leader & Founder — Concept architecture & Al Dhafra desalination challenge |
| **Advaith Ashok** | Co-Founder — Systems integration, ethical-risk validation & user-testing coordination |
| **Aban Nizar** | Co-Founder — Benchtop ESP32 rig assembly, probe safety & water-tank trials |
| **Muhammed Fadil vs** | Co-Founder & Lead Software Developer — Calibration pipeline, OpenCV/ML & command dashboard |

*Development Disclosure:* Software in this repository was built using AI coding tools (Antigravity / Gemini) and architected, calibrated, debugged, and physically tested by Team VANTA. Open-sourced for **Tatweer Hackathon — Edition 2: Al Dhafra**.
