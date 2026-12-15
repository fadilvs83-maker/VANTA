# Project VANTA — Milestone 3 Testing & Field Evidence (15 December 2026)

> **Tatweer Hackathon — Edition 2: Al Dhafra (Track 1: Environment)**  
> **Working Core Status:** Live ESP32 USB-serial hardware node + Python/OpenCV risk dashboard tested with **2 external reviewers** in a physical water tank. *(The Phase 2 AUV hull concept remains a future roadmap item and is not claimed as built today.)*

---

## 1. Live Demonstration Video

- **27-second Benchtop Tank & Live Dashboard Video:** [`live_tank_test_demo.mp4`](./live_tank_test_demo.mp4) (`5.55 MB`)

What is shown in the recording:
1. Live **ESP32 DevKit (`COM5`, `115200` baud)** streaming `45` real telemetry packets from submerged water probes in a test tank.
2. Active **Thermal Plume / Temperature Anomaly** triggered at **`33.50 °C` (`Alert`, Risk `15.0 / 100`)**, alongside live **TDS (`96 ppm`, `Normal`)** and **pH (`7.71 pH`, `Normal`)** readings.
3. Hardware observation during testing: **Turbidity** remained flat at `0.0%` despite powered probe wiring, matching the exact issue identified independently by both external reviewers below.

---

## 2. Live Hardware & Dashboard Photos

| Benchtop ESP32 Wiring & Tank Rig | Submerged Probe Tank Close-Up |
| :---: | :---: |
| ![ESP32 bench rig](./esp32_bench_rig.jpg) | ![Submerged tank probes](./tank_probes_closeup.jpg) |

| Live Dashboard (`COM5` Connected — Thermal Alert `33.50 °C`) | Full-Screen Overview (`15.0 / 100` Alert) |
| :---: | :---: |
| ![Live dashboard thermal alert](./live_dashboard_thermal_alert.jpg) | ![Live dashboard wide](./live_dashboard_wide.jpg) |

---

## 3. External User Testing (2 Real Reviewers)

Following Tatweer privacy guidelines, reviewers are identified by **role** (signed evaluation PDFs kept offline for organizer verification):

### Reviewer 1 — Assistant HOD *(Formal Evaluation Report, 15/12/2026)*
- **What they tested:** Inspected project architecture, multi-sensor calibration, and water-quality monitoring outputs across turbidity, TDS, temperature, and pH.
- **Strengths noted:** Strong environmental problem focus, integrated multi-probe architecture, and clear real-world marine water monitoring relevance.
- **Technical finding & critique:** Observed during initial calibration that **electrical current passed through the turbidity probe, yet it failed to provide valid cloudiness measurements**. Recommended:
  1. Verifying hardware functionality and calibration across all 4 probes individually.
  2. Continuing practical underwater/tank validation.
  3. Mapping collected measurements directly to actionable water-quality monitoring workflows.

### Reviewer 2 — 2nd-Year BSc Student *(Written User Review, 15/12/2026)*
- **What they tested:** Reviewed the benchtop rig and live Streamlit Command Center during calibration trials.
- **Feedback:** Praised the Command Center dashboard clarity, while independently catching the **exact same turbidity hardware flaw** — electrical current reached the turbidity module (LED lit), creating the illusion of normal operation even though real cloudiness changes did not register.

---

## 4. What We Learned & Action Taken Before Final Submission

1. **Software fault quarantine over silent bad data:** Instead of trusting a powered-on probe stuck at `0.0%`, VANTA uses per-channel fault isolation (`ok_turb = 0` / **Mask turbidity (GPIO 34)** in the sidebar) so faulty telemetry is flagged `Masked` / `Fault Quarantined` rather than distorting risk confidence (`src/vanta_agent.py`).
2. **Multi-modal safety cross-check:** Even while the physical turbidity probe is isolated, **DS18B20 temperature (`GPIO 4`)**, **TDS (`GPIO 35`)**, **pH (`GPIO 32`)**, and **OpenCV CIELAB ΔE + HSV surface inspection** (`src/opencv_detector.py`) continue monitoring surface discoloration and sub-surface plumes independently.
3. **Hardware fix scheduled for Final Submission (Dec 16–19):** Replace/re-solder the defective turbidity probe module, re-run 2-point clear/cloudy calibration (`config/calibration.json`), capture `200+` clean baseline packets to enable the **4D Isolation Forest ML index**, and capture paired live webcam optical frames alongside ESP32 serial data.
