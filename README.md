# Project VANTA — Coastal Desalination Intake Early-Warning System

> **Team VANTA:** Ihsaan Niyas *(Team Leader & Founder)* · Advaith Ashok · Aban Nizar · Muhammed Fadil vs  
> **Status:** Active student-led engineering project — Phase 1 benchtop hardware & software core built; Phase 2 AUV in concept & design.

**Project VANTA** (**V**isual & Oceanographic Anomaly Detection for Municipal Water Protection) is a low-cost (`<$100`) early-warning monitoring system built to protect coastal desalination water intakes and marine environments.

| Resource | Link |
| :--- | :--- |
| **Pitch & Live Hardware Demo Video (`3m53s`, 1080p, Google Drive)** | [**Watch `VANTA PITCH.mp4`**](https://drive.google.com/file/d/13dw7crDTX1jS3a0Lc0mtWelbR3F_ttpl/view?usp=drivesdk) |
| **Benchtop Tank Test Clip (`27s`, live ESP32 `COM5` thermal alert)** | [`docs/testing/live_tank_test_demo.mp4`](docs/testing/live_tank_test_demo.mp4) |
| **Field Testing & External Review Notes** | [`docs/testing/README.md`](docs/testing/README.md) |
| **Official Project Website *(org, HOPE 26 & Phase 2 vision)*** | [https://vantaofficial.freebuff.site/](https://vantaofficial.freebuff.site/) |
| **Phase 2 AUV 3D CAD Concept Study *(roadmap only)*** | [https://vanta-pl58p7.freebuff.site/](https://vanta-pl58p7.freebuff.site/) |

---

## 1. The Problem

Coastal drinking water in arid regions relies heavily on desalination intakes along busy shipping lanes exposed to oil leaks, illegal dumping, sediment plumes, thermal discharge, and chemical runoff. Conventional monitoring relies heavily on periodic manual water sampling or costly single-point buoys—leaving intake operators blind between checks until contamination threatens Reverse Osmosis (RO) membranes or forces emergency shutdowns.

- **Target Users:** Coastal desalination intake operators, water-safety staff, and marine environmental monitoring teams.
- **Goal:** Early detection of oil sheens, turbidity spikes, dissolved solids surges, thermal plumes, and pH shifts at intake points, paired with human-verified decision logging to protect drinking-water continuity and nearby marine habitats.

---

## 2. What Is Built & Working Today (Honest Scope)

> **Scope clarity:** Our official site ([`vantaofficial.freebuff.site`](https://vantaofficial.freebuff.site/)) presents VANTA's broader student-led organization, **HOPE 26 Dubai** display/award/demonstration milestones, and long-term **Phase 2 AUV** roadmap. **This repository** holds the **built and bench-tested Phase 1 monitoring core**—it does **not** claim an autonomous submarine hull is already built or marine-deployed.

### ✅ Built & Runnable Core in This Repository
1. **ESP32 4-Probe Sensor Node ([`firmware/vanta_esp32/vanta_esp32.ino`](firmware/vanta_esp32/vanta_esp32.ino)):**
   - Classic **ESP32 DevKit (`ESP-WROOM-32`)** streaming 1 Hz JSON packets over USB serial (`115200` baud) with 25-sample trimmed-mean 50 Hz ripple rejection and per-probe fault flags (`ok`).
   - **Temperature (`GPIO 4`, OneWire + `4.7kΩ` pull-up):** Waterproof **DS18B20** tracking thermal plumes (`°C`) and driving live `+2%/°C` TDS temperature compensation.
   - **Turbidity (`GPIO 34`):** DFRobot Gravity analog turbidity probe (`0–100%` relative index).
   - **TDS (`GPIO 35` + `GPIO 27` isolation switch):** Gravity analog TDS probe (`approximate ppm`, `>1000 ppm` guard). `GPIO 27` switches TDS power **off** while sampling pH to prevent galvanic crosstalk in common water.
   - **pH (`GPIO 32`):** Two-point calibrated (`pH 4.00` / `7.00`) analog pH probe (`0–14` scale).
2. **Optical Water-Surface Inspection ([`src/opencv_detector.py`](src/opencv_detector.py)):**
   - Crops a configurable Tank Region of Interest (ROI) from webcam snapshots or uploaded photos.
   - Computes **CIELAB ΔE** color-difference heatmaps against [`clean reference.jpeg`](clean%20reference.jpeg) plus secondary **HSV** checks for dark/iridescent oil-like sheen, algae, and chemical dye—never fabricating physical probe readings.
3. **Deterministic Risk & Baseline ML Engine ([`src/vanta_agent.py`](src/vanta_agent.py), [`src/calibration.py`](src/calibration.py)):**
   - Explainable **0–100 Risk Score**: `Turbidity 25`, `TDS 20`, `pH 15`, `Temperature 15`, `OpenCV Optical 15`, `4D Isolation Forest ML 10`.
   - Automatic per-channel fault quarantine (`ok=0` / sidebar **Mask** toggles) excludes dead probes and reports `Active Channels Clean (<Channel> Fault Quarantined)` instead of silently treating broken sensors as healthy.
   - Clean-water baseline capture computes Watch/Alert thresholds and enables the **4D Isolation Forest** once `200+` clean packets are recorded. *(Currently `Off (<200)` until full baseline capture completes.)*
4. **Command Center & Human-in-the-Loop Governance ([`src/app.py`](src/app.py), [`src/vanta_llm.py`](src/vanta_llm.py)):**
   - **Real Data Default + Explicit Demo Mode:** Defaults to live `ESP32` serial (`NO DATA` standby if silent `>3.5s`). An explicit **Demo mode** toggle (plus **Examples & demo** tab) demonstrates 9 scenarios (oil spill sheen, algal bloom, clay plume, salinity surge, acid/alkaline discharge, thermal plume, probe fault `ok=0`, and clean baseline) without modifying real logs or baselines.
   - **The Last Human Decision:** Zero electrical or software link to intake valves or actuators. Human operators review telemetry and manually click **Approve shutdown** or **Reject: false alarm**, producing a timestamped audit log (`config/decision_log.json`, CSV export).
   - **Orca Co-Pilot:** Optional Google Gemini REST assistant (or built-in offline engine) strictly isolated from risk scoring.

### 🗺️ Future Phase 2 Roadmap (Not Built / Not Claimed)
- Composite Autonomous Underwater Vehicle (AUV) hull & vectored thrusters ([3D CAD study](https://vanta-pl58p7.freebuff.site/) · [Official Website](https://vantaofficial.freebuff.site/))
- `ESP32-S3` flight controller, external 16-bit `ADS1115` ADC, 9-axis IMU, hydrostatic depth sensor, DVL navigation, and obstacle-avoidance sonar
- Dedicated oceanographic salinity (PSU) probe and solar offshore docking station

---

## 3. Architecture Comparison vs. Existing Approaches

| Capability | Manual Grab Sampling | Commercial Fixed Buoys | Project VANTA (`<$100`) |
| :--- | :--- | :--- | :--- |
| **Sampling cadence** | Periodic / hours apart | Continuous (single depth/point) | **Continuous 1 Hz** telemetry + on-demand optical ROI |
| **Surface + sub-surface sensing** | Visual check only | Usually probes only | **Dual-modality:** 4 ESP32 probes + **OpenCV CIELAB ΔE / HSV** surface vision |
| **Common-water electrical crosstalk** | N/A | Industrial isolated modules | **`GPIO 27` TDS power-gating** during pH reads on low-cost DevKit |
| **Faulty-probe protection** | Manual re-test | Often flagged only on maintenance | **Per-channel `ok=0` fault quarantine** prevents dead sensors from faking healthy water |
| **Decision safety & AI isolation** | Human spreadsheet | Vendor SCADA black box | **Read-only "Last Human Decision"** + zero actuator link + isolated advisory LLM |
| **Hardware cost** | Ongoing lab/staff cost | High capital & service cost | **`~$65–$95` benchtop BOM** (open-source firmware & Python stack) |

---

## 4. Estimated Benchtop BOM (`<$100` USD) & Operations

| Component | Purpose | Approx. Cost (USD) |
| :--- | :--- | :--- |
| Classic ESP32 DevKit (`ESP-WROOM-32`) | 12-bit ADC1 acquisition, GPIO 27 isolation, 115200 baud JSON | `~$7` |
| DS18B20 waterproof probe + `4.7kΩ` pull-up | `GPIO 4` water temperature & TDS `+2%/°C` compensation | `~$3` |
| DFRobot Gravity analog turbidity probe | `GPIO 34` relative turbidity index | `~$12` |
| Gravity analog TDS probe | `GPIO 35` dissolved solids estimate (`ppm`) | `~$15` |
| Analog pH probe (2-pt calibrated) | `GPIO 32` acidic/alkaline shift detection | `~$15–$35` |
| Breadboard, jumper leads & resistors | Benchtop prototype wiring | `~$3` |
| Standard USB webcam | Overhead tank surface optical feed (CIELAB ΔE / HSV) | `~$10–$20` |
| **Total Prototype Hardware** | **Complete dual-modality intake monitor core** | **`~$65–$95`** |

- **Who runs it:** Intake watch engineers, coastal water-safety technicians, or student/campus research labs.
- **Maintenance:** Periodic probe rinsing, 2-point pH buffer calibration (`pH 4.00` / `7.00`), clear/cloudy turbidity calibration (`config/calibration.json`), and clean-water baseline refresh against seasonal coastal drift.
- **Who benefits:** Desalination plant operators (early RO-membrane protection and faster triage), local fisheries, and coastal communities relying on uninterrupted drinking water.

---

## 5. Benchtop Testing & External Review Summary

Full photos, evaluation notes, and demo videos are in [`docs/testing/README.md`](docs/testing/README.md):
- **Live Pitch & Multi-Sensor Demo (`VANTA PITCH.mp4`, `3m53s`, 1080p):** [Watch on Google Drive](https://drive.google.com/file/d/13dw7crDTX1jS3a0Lc0mtWelbR3F_ttpl/view?usp=drivesdk) — showcases the **3D-printed miniature AUV concept model** alongside live ESP32 bench tests in the real Streamlit dashboard: **pH response to vinegar** *(note: `5.04 → 7.25` shows live probe response; 2-point lab buffer calibration polarity/offset refinement remains on our calibration checklist)*, **DS18B20 cold-water drop (`26°C → 22.75°C`) and hot-water rise (`25.3°C+`)**, and **dissolved-salt TDS rise (`32 → 42 → 48 ppm`)** in clear water (`Turbidity 0.00%`).
- **Live tank trial (`COM5`, `45` real packets):** DS18B20 detected **`33.50 °C` (`Alert`, Risk `15.0 / 100`, `Thermal Plume / Temperature Anomaly`)** alongside live **TDS (`96 ppm`)** and **pH (`7.71 pH`)**.
- **External Review (2 Independent Reviewers, 15/12/2026):** Both an **Assistant HOD** and a **2nd-year BSc student** evaluated the rig and independently flagged that **power passed through the turbidity module while it failed to report valid cloudiness readings (`0.0%` flatline)**. In response, VANTA enables per-channel **`Mask turbidity (GPIO 34)`** fault quarantine (`ok_turb=0`) while keeping Temperature, TDS, pH, and OpenCV surface vision active.
- **Upcoming Next Steps:** Replace/recalibrate the defective turbidity probe module, perform full 2-point `pH 4.00 / 7.00` buffer calibration, collect `200+` real clean-water packets to turn on the **4D Isolation Forest ML index**, and run paired live webcam + ESP32 field trials.

*(Signed review PDFs containing personal names and signatures are kept offline for privacy.)*

---

## 6. Quick Start

### Prerequisites
- Python 3.10+ (verified on Python 3.14)
- **No hardware required to explore:** Switch **Connection source -> Demo mode** in the sidebar.
- **Optional live rig:** Classic ESP32 DevKit flashed with [`firmware/vanta_esp32/vanta_esp32.ino`](firmware/vanta_esp32/vanta_esp32.ino) + USB webcam.

### Install & Launch
```bash
git clone https://github.com/fadilvs83-maker/VANTA.git
cd VANTA
pip install -r requirements.txt
streamlit run src/app.py
```
On Windows, you can also double-click `run_dashboard.bat`.

### Suggested 2-Minute Walkthrough
1. Start in default **`Live hardware (ESP32)`** mode to verify strict zero-fake-data behavior (`NO DATA · ESP32 OFFLINE`).
2. Toggle **Connection source -> Demo mode** in the sidebar and try:
   - **Oil spill surface slick** -> dual-modality turbidity + OpenCV `CIELAB ΔE` / HSV alert (`40+` score)
   - **Thermal outfall discharge (~34 °C)** -> `Temperature 15.0/15` in **Feature influence** while **Optical surface clear** explains why surface ΔE stays `0.0%`
   - **High-salinity surge (TDS ~500 ppm)** -> sub-surface detection with clear optical surface
   - **Unplugged probe quarantine (`pH ok=0`)** -> `Active Channels Clean (pH Fault Quarantined)`
3. Click **Approve shutdown** or **Reject: false alarm** inside **The last human decision** and inspect the **Decision audit log** and **Weights & report** tabs.
4. *(Optional)* Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add `GEMINI_API_KEY` for cloud **ORCA AI** summaries (without a key, Orca runs cleanly offline).
5. *(With ESP32 wired)* Verify raw 1 Hz serial JSON directly:
   ```bash
   python tools/serial_test.py
   ```

---

## 7. Repository Structure

```text
VANTA/
├── docs/
│   └── testing/
│       ├── README.md            # Benchtop trial notes & 2-reviewer evaluation summary
│       ├── live_tank_test_demo.mp4
│       └── *.jpg                # Benchtop rig & live COM5 dashboard photos
├── firmware/
│   └── vanta_esp32/
│       └── vanta_esp32.ino      # Active ESP32-WROOM-32 telemetry & GPIO 27 isolation firmware
├── src/
│   ├── app.py                   # Streamlit Coastal Intake Command Center dashboard
│   ├── data_source.py           # USB Serial reader (SerialSource) & explicit Demo SimulatorSource
│   ├── opencv_detector.py       # Tank ROI crop, CIELAB Delta E & HSV anomaly detector
│   ├── vanta_agent.py           # Deterministic 0-100 risk engine & 4D Isolation Forest
│   ├── calibration.py           # Calibration curves, baseline stats & JSON persistence
│   └── vanta_llm.py             # Orca Gemini/offline co-pilot (strictly advisory)
├── tools/
│   └── serial_test.py           # Standalone CLI diagnostic for verifying ESP32 wiring
├── config/
│   ├── baseline.json            # Clean-water Watch/Alert statistical thresholds
│   └── calibration.json         # Turbidity & 2-point pH calibration parameters
├── sample_images/               # Reference & synthetic demo tank images
├── .streamlit/
│   ├── config.toml              # Dark theme aligned with VANTA design system
│   └── secrets.toml.example     # Template for optional GEMINI_API_KEY
├── clean reference.jpeg         # Saved clean-water tank reference for CIELAB Delta E
├── requirements.txt
└── run_dashboard.bat            # Windows launcher
```

---

## 8. Team VANTA & Transparency Note

| Member | Role |
| :--- | :--- |
| **Ihsaan Niyas** | Team Leader & Founder — Concept architecture & coastal desalination challenge |
| **Advaith Ashok** | Co-Founder — Systems integration, ethical-risk validation & user-testing coordination |
| **Aban Nizar** | Co-Founder — Benchtop ESP32 rig assembly, probe safety & water-tank trials |
| **Muhammed Fadil vs** | Co-Founder & Lead Software Developer — Calibration pipeline, OpenCV/ML & command dashboard |

- **External Recognition:** VANTA was displayed, demonstrated, and awarded at **HOPE 26** in Dubai (photos on [`vantaofficial.freebuff.site`](https://vantaofficial.freebuff.site/)).
- **Partnership Status:** No signed government or commercial partnership contracts are claimed.
- **Contact:** `vanta.auv@gmail.com` · Instagram [`@vanta_auv`](https://www.instagram.com/vanta_auv/)
- **Development Disclosure:** Software in this repository was built with AI coding tools (Antigravity / Gemini) and architected, calibrated, debugged, and physically tested by Team VANTA.
