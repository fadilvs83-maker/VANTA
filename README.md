# Project VANTA — Coastal Desalination Intake Early-Warning System

> **Tatweer Hackathon — Edition 2: Al Dhafra (Track 1: Environment — Final Submission)**  
> **Team VANTA:** Ihsaan Niyas *(Team Leader)* · Advaith Ashok · Aban Nizar · Muhammed Fadil vs  
> **Status:** Passed Milestone 3 (15 Dec 2026) · Final Submission (19 Dec 2026)

**Project VANTA** (**V**isual & Oceanographic Anomaly Detection for Municipal Water Protection) is a low-cost (`<$100`) early-warning monitoring MVP designed to protect coastal desalination water intakes in **Al Dhafra**.

| Resource | Link |
| :--- | :--- |
| **Working Core Demo Video (`27s`, live ESP32 `COM5`)** | [`docs/milestone3/live_tank_test_demo.mp4`](docs/milestone3/live_tank_test_demo.mp4) |
| **Milestone 3 Field Trials & 2-Reviewer Evidence** | [`docs/milestone3/README.md`](docs/milestone3/README.md) |
| **Official Project Website *(org, HOPE 26 & Phase 2 vision)*** | [https://vantaofficial.freebuff.site/](https://vantaofficial.freebuff.site/) |
| **Phase 2 AUV 3D CAD Concept Study *(roadmap only)*** | [https://vanta-pl58p7.freebuff.site/](https://vanta-pl58p7.freebuff.site/) |

---

## 1. The Problem & Fit in Al Dhafra

Over three-quarters of coastal drinking water in the region depends on desalination plants along a busy Gulf coastline exposed to oil leaks, illegal dumping, sediment plumes, thermal discharge, and chemical runoff. Conventional monitoring relies heavily on periodic manual water sampling or costly single-point buoys—leaving intake operators blind between checks until contamination threatens Reverse Osmosis (RO) membranes or forces emergency shutdowns.

- **Place & Target Users:** Coastal desalination intake operators and coastal water-safety teams in **Al Dhafra** (e.g., coastal intakes near Al Mirfa and Shuweihat).
- **Track 1 (Environment) Fit:** Early detection of oil sheens, turbidity spikes, dissolved solids surges, thermal plumes, and pH shifts at intake points, paired with human-verified decision logging to protect drinking-water continuity and nearby marine habitats.

---

## 2. What Is Built & Working Today (Honest Scope)

> **Scope clarity:** Our official site ([`vantaofficial.freebuff.site`](https://vantaofficial.freebuff.site/)) presents VANTA's broader student-led organization, **HOPE 26 Dubai** display/award/demonstration milestones, and conservative long-term **Phase 2 AUV** roadmap. **This repository** holds the **built and bench-tested Phase 1 Track 1 MVP**—it does **not** claim an autonomous submarine hull is already built or marine-deployed.

### ✅ Built & Runnable MVP in This Repository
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

## 3. Why VANTA Is Novel (Comparison vs. Existing Approaches)

| Capability | Manual Grab Sampling | Commercial Fixed Buoys | Project VANTA MVP (`<$100`) |
| :--- | :--- | :--- | :--- |
| **Sampling cadence** | Periodic / hours apart | Continuous (single depth/point) | **Continuous 1 Hz** telemetry + on-demand optical ROI |
| **Surface + sub-surface sensing** | Visual check only | Usually probes only | **Dual-modality:** 4 ESP32 probes + **OpenCV CIELAB ΔE / HSV** surface vision |
| **Common-water electrical crosstalk** | N/A | Industrial isolated modules | **`GPIO 27` TDS power-gating** during pH reads on low-cost DevKit |
| **Faulty-probe protection** | Manual re-test | Often flagged only on maintenance | **Per-channel `ok=0` fault quarantine** prevents dead sensors from faking healthy water |
| **Decision safety & AI isolation** | Human spreadsheet | Vendor SCADA black box | **Read-only "Last Human Decision"** + zero actuator link + isolated advisory LLM |
| **Hardware cost** | Ongoing lab/staff cost | High capital & service cost | **`~$65–$95` benchtop BOM** (open-source firmware & Python stack) |

---

## 4. Feasibility, Cost Breakdown & Operations

### Estimated Benchtop MVP Bill of Materials (`<$100` USD)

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

- **Who runs it:** Intake watch engineers / municipal water-safety technicians (or campus/community labs during pilot trials).
- **Maintenance:** Periodic probe rinsing, 2-point pH buffer calibration (`pH 4.00` / `7.00`), clear/cloudy turbidity calibration (`config/calibration.json`), and clean-water baseline refresh against seasonal Gulf drift.
- **Who benefits:** Al Dhafra desalination plant operators (early RO-membrane protection and faster triage), local fisheries, and residents relying on uninterrupted drinking water.

---

## 5. Evidence From Real Users & Changes Since Milestone 3

### Live Benchtop Testing & 2 External Reviewers (Milestone 3 — 15 Dec 2026)
Full photos, observations, and the 27-second live ESP32 `COM5` test video are in [`docs/milestone3/README.md`](docs/milestone3/README.md):
- **Live tank trial (`45` real packets):** DS18B20 detected **`33.50 °C` (`Alert`, Risk `15.0 / 100`, `Thermal Plume / Temperature Anomaly`)** alongside live **TDS (`96 ppm`)** and **pH (`7.71 pH`)**.
- **Tester 1 — Assistant HOD *(signed evaluation report, 15/12/2026)*:** Highlighted real-world marine relevance and caught that **current passed through the turbidity module while it failed to produce valid cloudiness readings**. Recommended verifying all 4 probes individually, running underwater/tank validation, and tying data to marine monitoring workflows.
- **Tester 2 — 2nd-Year BSc Student *(signed review, 15/12/2026)*:** Praised dashboard usability and independently caught the **same turbidity probe flaw** (`0.0%` flatline while powered).
- **Action taken:** Enabled per-channel **`Mask turbidity (GPIO 34)`** fault quarantine (`ok_turb=0`) so dead probes are flagged `Masked` / `Fault Quarantined` rather than reported as healthy `0.0% Normal`, while keeping Temperature, TDS, pH, and OpenCV surface vision active.

*(Signed PDFs containing reviewers' personal names and signatures remain offline for privacy and organizer verification on request.)*

### Changes Since Milestone 3 (Dec 15 → Dec 19, 2026)
1. **Added Official Project Website & Scope Alignment:** Linked [`https://vantaofficial.freebuff.site/`](https://vantaofficial.freebuff.site/) (including **HOPE 26 Dubai** display/award/demonstration gallery, 7-stage roadmap, and contact channels `vanta.auv@gmail.com` / `@vanta_auv`) in both `README.md` and the dashboard **Governance & team** tab ([`src/app.py`](src/app.py)), clearly separating the broader Phase 2 AUV organization from the built Track 1 ESP32/OpenCV MVP in this repo.
2. **Completed Final Submission Documentation:** Added the **Novelty Comparison**, **Estimated BOM (`<$100`) & Operations**, **Al Dhafra Problem/Fit**, and **Judge Try-It Guide** (no-hardware Demo mode + live ESP32 mode) directly to `README.md`.
3. **Open Next Steps (Post-Submission):** Replace/recalibrate the faulty turbidity probe module, collect `200+` real clean-water packets to turn on the **4D Isolation Forest ML index**, and run paired live webcam + ESP32 field trials.

---

## 6. How to Try It (Judges & Reviewers)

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

### Suggested 2-Minute Judge Walkthrough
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
│   └── milestone3/
│       ├── README.md            # Dec 15 live tank trials & 2-reviewer feedback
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

| Member | Role (Tatweer Al Dhafra — Track 1) |
| :--- | :--- |
| **Ihsaan Niyas** | Team Leader & Founder — Concept architecture & Al Dhafra desalination challenge |
| **Advaith Ashok** | Co-Founder — Systems integration, ethical-risk validation & user-testing coordination |
| **Aban Nizar** | Co-Founder — Benchtop ESP32 rig assembly, probe safety & water-tank trials |
| **Muhammed Fadil vs** | Co-Founder & Lead Software Developer — Calibration pipeline, OpenCV/ML & command dashboard |

- **External Recognition:** VANTA was displayed, demonstrated, and awarded at **HOPE 26** in Dubai (photos on [`vantaofficial.freebuff.site`](https://vantaofficial.freebuff.site/)).
- **Partnership Status:** No signed government or commercial Al Dhafra partnership contracts are claimed yet.
- **Contact:** `vanta.auv@gmail.com` · Instagram [`@vanta_auv`](https://www.instagram.com/vanta_auv/)
- **Development Disclosure:** Software in this repository was built with AI coding tools (Antigravity / Gemini) and architected, calibrated, debugged, and physically tested by Team VANTA. Open-sourced for **Tatweer Hackathon — Edition 2: Al Dhafra**.
