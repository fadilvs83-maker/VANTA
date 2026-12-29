# Project VANTA — Benchtop Testing & Evaluation Notes

> **System Scope:** Live ESP32 USB-serial hardware node + Python/OpenCV risk dashboard tested in a physical water tank with **2 external reviewers** (`15 December 2026`). *(The Phase 2 AUV hull concept remains a future roadmap item and is not claimed as built today.)*

---

## 1. Live Demonstration Videos

- **Full Pitch & Live Multi-Sensor Demo (`3m53s`, 1080p, Google Drive):** [**Watch `VANTA PITCH.mp4`**](https://drive.google.com/file/d/13dw7crDTX1jS3a0Lc0mtWelbR3F_ttpl/view?usp=drivesdk)
  - Walks through the 3D-printed miniature AUV concept model alongside live ESP32 bench tests for pH (vinegar response), DS18B20 temperature (cold & hot water), and TDS (dissolved salt in clear water).
- **27-second Benchtop Tank & Live Dashboard Clip:** [`live_tank_test_demo.mp4`](./live_tank_test_demo.mp4) (`5.55 MB`)
  1. Live **ESP32 DevKit (`COM5`, `115200` baud)** streaming `45` real telemetry packets from submerged water probes.
  2. Active **Thermal Plume / Temperature Anomaly** triggered at **`33.50 °C` (`Alert`, Risk `15.0 / 100`)**, alongside live **TDS (`96 ppm`, `Normal`)** and **pH (`7.71 pH`, `Normal`)** readings.
  3. Hardware observation during testing: **Turbidity** remained flat at `0.0%` despite powered probe wiring, matching the exact issue identified independently by both external reviewers below.

---

## 2. Benchtop Hardware & Dashboard Photos

| Benchtop ESP32 Wiring & Tank Rig | Submerged Probe Tank Close-Up |
| :---: | :---: |
| ![ESP32 bench rig](./esp32_bench_rig.jpg) | ![Submerged tank probes](./tank_probes_closeup.jpg) |

| Live Dashboard (`COM5` Connected — Thermal Alert `33.50 °C`) | Full-Screen Overview (`15.0 / 100` Alert) |
| :---: | :---: |
| ![Live dashboard thermal alert](./live_dashboard_thermal_alert.jpg) | ![Live dashboard wide](./live_dashboard_wide.jpg) |

---

## 3. External Review Feedback (2 Independent Reviewers)

For privacy, reviewers are identified by **role** (signed evaluation PDFs are kept offline):

### Reviewer 1 — Assistant HOD *(Formal Evaluation Report, 15/12/2026)*
- **What they tested:** Reviewed the project architecture, multi-sensor calibration, and water-quality monitoring outputs across turbidity, TDS, temperature, and pH.
- **Strengths noted:** Strong environmental problem focus, integrated multi-probe architecture, and clear real-world marine water monitoring relevance.
- **Technical finding & critique:** Observed during initial calibration that **electrical current passed through the turbidity probe, yet it failed to provide valid cloudiness measurements**. Recommended:
  1. Verifying hardware functionality and calibration across all 4 probes individually.
  2. Continuing practical underwater/tank validation.
  3. Mapping collected measurements directly to actionable water-quality monitoring workflows.

### Reviewer 2 — 2nd-Year BSc Student *(Written User Review, 15/12/2026)*
- **What they tested:** Reviewed the benchtop rig and live Streamlit Command Center during calibration trials.
- **Feedback:** Praised the Command Center dashboard clarity, while independently catching the **same turbidity hardware flaw** — electrical current reached the turbidity module (LED lit), creating the illusion of normal operation even though real cloudiness changes did not register.

---

## 4. Engineering Actions & Next Validation Steps

1. **Software fault quarantine over silent bad data:** Instead of trusting a powered-on probe stuck at `0.0%`, VANTA uses per-channel fault isolation (`ok_turb = 0` / **Mask turbidity (GPIO 34)** in the sidebar) so faulty telemetry is flagged `Masked` / `Fault Quarantined` rather than distorting risk confidence (`src/vanta_agent.py`).
2. **Multi-modal safety cross-check:** Even while the physical turbidity probe is isolated, **DS18B20 temperature (`GPIO 4`)**, **TDS (`GPIO 35`)**, **pH (`GPIO 32`)**, and **OpenCV CIELAB ΔE + HSV surface inspection** (`src/opencv_detector.py`) continue monitoring surface discoloration and sub-surface plumes independently.
3. **Upcoming hardware & calibration work:** Replace/re-solder the defective turbidity probe module, perform full 2-point `pH 4.00 / 7.00` buffer calibration (`config/calibration.json`), capture `200+` clean baseline packets to enable the **4D Isolation Forest ML index**, and run paired live webcam + ESP32 field captures.
