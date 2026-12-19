"""
Project VANTA - Coastal Defense Command Center Dashboard
========================================================
What this module does:
1. Renders the interactive Streamlit command center dashboard for Project VANTA
   (Tatweer Hackathon — Edition 2: Al Dhafra · Track 1: Environment).
2. Operates safely with explicit connection modes (Live hardware default vs Demo mode):
   - LIVE (ESP32, default): Streams real hardware telemetry from the classic ESP32 over USB serial.
     Shows 'NO DATA' if communication stops for >3.5 seconds, with zero synthetic fallback.
   - DEMO MODE (Hardware connection sidebar toggle): Explicitly runs synthetic bench sensor
     scenarios paired with sample tank imagery while keeping real baseline & audit logs isolated.
   - Optical Feed: Accepts live webcam snapshots or uploaded water photos in Live mode.
3. Strictly preserves physical/optical separation: sensor telemetry NEVER originates from OpenCV.
4. Monitors strictly 4 real physical sensors on the ESP32 bench node:
   - Water Temperature (DS18B20 digital OneWire on GPIO 4, 4.7k pull-up)
   - Relative Turbidity (DFRobot analog on GPIO 34)
   - Approximate TDS in ppm (Gravity analog on GPIO 35 with live temperature compensation)
   - Approximate pH (Analog probe on GPIO 32 with GPIO 27 TDS isolation)
5. Displays transparent feature weights explaining the deterministic Python Risk Score (0-100):
   Turbidity 25, TDS 20, pH 15, Temperature 15, Optical 15, ML 10.
6. Isolates Google Gemini text into a dedicated 'AI summary (advisory only)' card.
   Gemini cannot alter Python-computed scores or municipal advisories.
7. Enforces 'The Last Human Decision': zero physical link to valves or actuators.
   Operators must manually review and click [Approve shutdown] or [Reject: false alarm].
8. Provides non-blocking clean-water baseline capture (30 or 200 live 1Hz ESP32 samples),
   statistical Watch/Alert limits, and retrains the 4-feature Isolation Forest ML model.
"""

import os
import re
import sys
import copy
import html
import time
import json
from collections import deque
from datetime import datetime, timedelta
from typing import Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st

# Ensure local sibling modules can be imported regardless of execution working directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_source import (
    SerialSource,
    SimulatorSource,
    get_available_com_ports_detailed,
    SensorReading,
)
from opencv_detector import (
    analyze_frame,
    DetectionResult,
    set_reference_frame,
    reset_reference_frame,
    has_custom_reference_frame,
    has_reference_frame,
    get_reference_frame,
    capture_snapshot_from_device,
)
from vanta_agent import VantaAIAgent, AgentAssessment
from vanta_llm import (
    chat_with_orca,
    get_ai_summary,
    get_gemini_key_source,
    get_llm_connection_status,
)
from calibration import (
    DEFAULT_BASELINE,
    DEFAULT_CALIBRATION,
    load_calibration_config,
    save_calibration_config,
    load_baseline,
    save_baseline,
    load_baseline_samples,
    save_baseline_samples,
    load_decision_log,
    save_decision_log,
    compute_baseline_stats,
    calculate_ph_calibration_coefficients,
    calculate_tds_ppm,
)

LOGO_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "assets", "vanta_logo.jpg"))
SAMPLE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "sample_images"))

# Shared synthetic bench scenario catalog reused by both Hardware -> Demo mode and Examples tab
SCENARIO_CATALOG = {
    "oil_spill": {
        "short_label": "Oil spill sheen",
        "label": "Oil spill surface slick (non-polar sheen + turbidity)",
        "sim_key": "dye/oil-like",
        "img_file": "oil_spill_slick.jpg",
        "why": "Crude/motor oil is non-polar so pH stays near 7.0. VANTA catches it via turbidity attenuation (GPIO 34) and OpenCV CIELAB Delta E + dark/iridescent HSV sheen detection.",
    },
    "algal_bloom": {
        "short_label": "Algal bloom",
        "label": "Harmful algal bloom (optical surface discoloration)",
        "sim_key": "normal",
        "img_file": "harmful_algal_bloom.jpg",
        "why": "Early surface algal mats shift water color before bulk dissolved solids spike. OpenCV CIELAB Delta E and chlorophyll/red-tide HSV checks elevate risk and flag operator review.",
    },
    "clay_plume": {
        "short_label": "Clay plume",
        "label": "Clay / sediment runoff plume (heavy turbidity)",
        "sim_key": "clay",
        "img_file": "clean_coastal_water.jpg",
        "why": "Suspended particulate matter blocks optical transmittance on GPIO 34 while TDS and pH remain steady.",
    },
    "salt_spike": {
        "short_label": "Salinity surge",
        "label": "High-salinity / dissolved solids surge (TDS spike ~500 ppm)",
        "sim_key": "salt",
        "img_file": "clean_coastal_water.jpg",
        "why": "Dissolved ions leave the water visually clear on camera, demonstrating why sub-surface TDS conductivity (GPIO 35) is essential alongside vision.",
    },
    "acid_spill": {
        "short_label": "Acid discharge",
        "label": "Acidic chemical discharge (pH ~4.0)",
        "sim_key": "acid",
        "img_file": "clean_coastal_water.jpg",
        "why": "Clear industrial acid runoff triggers GPIO 32 pH alert limits while GPIO 27 switches TDS power off to protect pH accuracy.",
    },
    "base_spill": {
        "short_label": "Alkaline discharge",
        "label": "Alkaline chemical discharge (pH ~9.0)",
        "sim_key": "base",
        "img_file": "clean_coastal_water.jpg",
        "why": "Alkaline runoff drives pH above the upper alert band on GPIO 32.",
    },
    "thermal_plume": {
        "short_label": "Thermal plume",
        "label": "Thermal outfall discharge (warm water ~34 °C)",
        "sim_key": "thermal",
        "img_file": "clean_coastal_water.jpg",
        "why": "Warm cooling-water or outfall discharge raises water temperature cleanly on DS18B20 (GPIO 4) while feeding +2%/°C TDS temperature compensation.",
    },
    "sensor_fault": {
        "short_label": "Probe fault (ok=0)",
        "label": "Unplugged probe quarantine (pH ok=0)",
        "sim_key": "sensor_fault",
        "img_file": "clean_coastal_water.jpg",
        "why": "When a probe disconnects, ok_ph=0 excludes that channel from scoring instead of throwing false chemical alarms while keeping Turbidity and TDS active.",
    },
    "clean_water": {
        "short_label": "Clean baseline",
        "label": "Clean coastal baseline (nominal)",
        "sim_key": "normal",
        "img_file": "clean_coastal_water.jpg",
        "why": "All probes and optical surface match clean-water baseline limits (Nominal, 0/100 risk).",
    },
}

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="VANTA // Coastal Intake Command Center",
    page_icon=LOGO_PATH if os.path.exists(LOGO_PATH) else None,
    layout="wide",
    initial_sidebar_state="auto",
)


# ============================================================
# CACHED READ HELPERS & SAFE FORMATTING UTILITIES
# ============================================================
@st.cache_data(ttl=2.0)
def cached_load_calibration():
    return load_calibration_config()


@st.cache_data(ttl=2.0)
def cached_load_baseline():
    return load_baseline()


@st.cache_data(ttl=2.0)
def cached_load_baseline_samples():
    return load_baseline_samples()


def format_safe_html(raw_text: str) -> str:
    """
    Safely HTML-escapes untrusted text (LLM or user input), preserves newlines
    as <br>, and renders simple **bold** and `code` spans cleanly without XSS risk.
    """
    safe = html.escape(str(raw_text or ""))
    safe = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)
    safe = re.sub(r"`([^`]+)`", r"<code>\1</code>", safe)
    safe = safe.replace("\n", "<br>")
    return safe


@st.cache_resource
def get_vanta_agent():
    return VantaAIAgent(station_name="Al Dhafra Intake Bench Rig")


@st.cache_resource
def get_serial_source():
    """Process-wide singleton USB serial reader so browser F5 never locks the COM port."""
    return SerialSource(port=None, baud=115200)


agent = get_vanta_agent()
serial_src = get_serial_source()


def _safe_fragment_rerun():
    """Rerun current fragment when inside a fragment context, else fall back cleanly."""
    try:
        st.rerun(scope="fragment")
    except Exception:
        st.rerun()


# ============================================================
# VANTA DESIGN SYSTEM (Apple HIG + Liquid Glass + Unslop)
# Follows dickwu/apple-design-skill (contrast >=4.5:1, keyboard focus, reduced
# motion/transparency/contrast, concentric radii, system fonts, standard content
# materials vs functional Liquid Glass) with single Ice-Aqua -> Coastal-Cyan accent.
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        --v-ink: #07090c;
        --v-surface-0: #0b0d11;
        --v-surface-1: #101319;
        --v-surface-2: #161a22;
        --v-mid: #aeb6c4;
        --v-muted: #bac2cf;
        --v-silver: #dce2ec;
        --v-paper: #f4f6f8;
        --v-line: rgba(244, 246, 248, 0.14);
        --v-line-strong: rgba(125, 211, 252, 0.34);
        --v-glass-bg: linear-gradient(135deg, rgba(255, 255, 255, 0.11) 0%, rgba(255, 255, 255, 0.025) 42%, rgba(8, 12, 18, 0.42) 100%);
        --v-glass-surface: linear-gradient(135deg, rgba(255, 255, 255, 0.09) 0%, rgba(255, 255, 255, 0.02) 45%, rgba(8, 11, 16, 0.46) 100%), rgba(13, 16, 22, 0.52);
        --v-glass-blur: blur(20px) saturate(145%);
        --v-glass-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.22), inset 0 -1px 0 rgba(255, 255, 255, 0.06), 0 10px 28px rgba(0, 0, 0, 0.36);
        --v-accent-grad: linear-gradient(115deg, #f8fafc 0%, #7dd3fc 48%, #22d3ee 100%);
        --v-accent-bar: linear-gradient(90deg, #7dd3fc 0%, #22d3ee 100%);
        --v-accent-solid: #7dd3fc;
        --v-ok: #4cc38a;
        --v-warn: #d4a349;
        --v-err: #e5484d;
        --v-ease: cubic-bezier(0.32, 0.72, 0, 1);
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stAppDeployButton"] {display: none !important;}
    header[data-testid="stHeader"] {background: transparent;}

    ::selection {
        background: rgba(125, 211, 252, 0.26);
        color: #f8fafc;
    }
    * {
        scrollbar-width: thin;
        scrollbar-color: rgba(255, 255, 255, 0.22) transparent;
    }
    *::-webkit-scrollbar {
        width: 7px;
        height: 7px;
    }
    *::-webkit-scrollbar-track {
        background: transparent;
    }
    *::-webkit-scrollbar-thumb {
        background: rgba(255, 255, 255, 0.20);
        border-radius: 999px;
    }
    *::-webkit-scrollbar-thumb:hover {
        background: rgba(125, 211, 252, 0.38);
    }

    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2.25rem;
        max-width: 1480px;
    }

    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Segoe UI", "Inter", system-ui, sans-serif;
        color: var(--v-paper);
    }

    *:focus-visible {
        outline: 2px solid var(--v-accent-solid) !important;
        outline-offset: 2px;
    }

    /* Obsidian abyssal backdrop from vanta-pl58p7.freebuff.site behind flying particles & Liquid Glass */
    .stApp {
        background-color: #08090c;
        background-image:
            radial-gradient(120% 85% at 50% -10%, #1c1e24 0%, #101216 44%, #08090c 82%),
            radial-gradient(50% 42% at 85% 75%, rgba(125, 211, 252, 0.055) 0%, transparent 72%);
        background-attachment: fixed;
    }
    [data-testid="stAppViewContainer"] {
        background: transparent !important;
        z-index: 1;
    }
    [data-testid="stMain"] {
        background: transparent !important;
        position: relative;
        z-index: 1;
    }

    /* Liquid Glass Navigation Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, rgba(16, 19, 26, 0.62) 0%, rgba(9, 11, 15, 0.72) 100%);
        backdrop-filter: blur(26px) saturate(150%);
        -webkit-backdrop-filter: blur(26px) saturate(150%);
        border-right: 1px solid rgba(255, 255, 255, 0.14);
        box-shadow: inset -1px 0 0 rgba(255, 255, 255, 0.08);
        height: 100vh !important;
        max-height: 100vh !important;
        overflow: hidden !important;
        z-index: 2;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        height: 100% !important;
        max-height: 100vh !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1rem;
    }

    /* Quiet neutral inline code & Liquid Glass alerts/expanders/inputs */
    .stApp code {
        background: rgba(22, 26, 34, 0.72) !important;
        color: var(--v-silver) !important;
        -webkit-text-fill-color: var(--v-silver) !important;
        border: 1px solid rgba(244, 246, 248, 0.14);
        border-radius: 4px;
        padding: 1px 5px;
        font-family: "SF Mono", ui-monospace, "JetBrains Mono", monospace !important;
        font-size: 0.8em;
    }
    .stApp h1 code, .stApp h2 code, .stApp h3 code, .stApp h4 code {
        -webkit-text-fill-color: var(--v-paper) !important;
        color: var(--v-paper) !important;
    }
    [data-testid="stAlert"] {
        background: var(--v-glass-surface) !important;
        backdrop-filter: var(--v-glass-blur);
        -webkit-backdrop-filter: var(--v-glass-blur);
        color: var(--v-paper) !important;
        border: 1px solid rgba(255, 255, 255, 0.15) !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.18);
        border-radius: 12px !important;
    }
    [data-testid="stExpander"] details {
        background: var(--v-glass-surface) !important;
        backdrop-filter: var(--v-glass-blur);
        -webkit-backdrop-filter: var(--v-glass-blur);
        border: 1px solid rgba(255, 255, 255, 0.14) !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.16);
        border-radius: 12px !important;
    }
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-testid="stChatInput"] > div {
        background: rgba(16, 20, 28, 0.56) !important;
        backdrop-filter: blur(14px) saturate(140%);
        -webkit-backdrop-filter: blur(14px) saturate(140%);
        border-color: rgba(255, 255, 255, 0.16) !important;
    }
    [data-testid="stProgressBar"] > div > div {
        background-color: #1c212b !important;
    }
    [data-testid="stProgressBar"] > div > div > div > div {
        background: var(--v-accent-bar) !important;
    }

    /* Section & sidebar headings stay crisp monochrome paper-white (unslop: reserve color accent for hero title + readings) */
    h1:not(.vanta-hero-title), h2, h3, h4,
    [data-testid="stMarkdownContainer"] h2,
    [data-testid="stMarkdownContainer"] h3,
    [data-testid="stMarkdownContainer"] h4 {
        font-weight: 500 !important;
        letter-spacing: -0.015em;
        color: var(--v-paper) !important;
        -webkit-text-fill-color: var(--v-paper) !important;
        background: none !important;
    }

    /* Tabular numeric discipline */
    [data-testid="stMetricValue"],
    .v-mono {
        font-family: "SF Mono", ui-monospace, "JetBrains Mono", monospace;
        font-variant-numeric: tabular-nums;
    }

    /* Liquid Glass Stat Cards */
    [data-testid="stMetric"] {
        background: var(--v-glass-surface);
        backdrop-filter: var(--v-glass-blur);
        -webkit-backdrop-filter: var(--v-glass-blur);
        border: 1px solid rgba(255, 255, 255, 0.15);
        box-shadow: var(--v-glass-shadow);
        border-radius: 14px;
        padding: 16px;
        transition: border-color 150ms var(--v-ease);
    }
    [data-testid="stMetric"]:hover {
        border-color: var(--v-line-strong);
    }
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] > div {
        font-weight: 600;
        font-size: 1.375rem !important;
        line-height: 1.15;
        color: #7dd3fc;
        background: var(--v-accent-grad);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        width: fit-content;
    }
    [data-testid="stMetricLabel"] {
        color: var(--v-muted);
        font-weight: 500;
        font-size: 0.8125rem !important;
        letter-spacing: 0;
        text-transform: none;
    }

    /* Liquid Glass Bordered Containers */
    [data-testid="stVerticalBlockBorderWrapper"] > div {
        border-color: rgba(255, 255, 255, 0.15) !important;
        border-radius: 14px !important;
        background: var(--v-glass-surface) !important;
        backdrop-filter: var(--v-glass-blur);
        -webkit-backdrop-filter: var(--v-glass-blur);
        box-shadow: var(--v-glass-shadow);
    }

    /* Liquid Glass Buttons (Functional Control Layer, >=36px hit height) */
    .stButton > button {
        min-height: 36px;
        border-radius: 10px;
        font-weight: 500;
        font-size: 0.875rem;
        border: 1px solid rgba(255, 255, 255, 0.16);
        background: var(--v-glass-bg);
        backdrop-filter: blur(14px) saturate(140%);
        -webkit-backdrop-filter: blur(14px) saturate(140%);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.20), inset 0 -1px 0 rgba(255, 255, 255, 0.04);
        color: var(--v-paper);
        transition: background-color 150ms var(--v-ease), border-color 150ms var(--v-ease), transform 120ms var(--v-ease);
    }
    .stButton > button:hover {
        border-color: rgba(125, 211, 252, 0.45);
        background: linear-gradient(135deg, rgba(125, 211, 252, 0.14) 0%, rgba(255, 255, 255, 0.04) 55%, rgba(8, 12, 18, 0.45) 100%);
    }
    .stButton > button:active {
        transform: scale(0.985);
    }
    .stButton > button[kind="primary"] {
        background: var(--v-accent-grad);
        color: #061018;
        border: 1px solid rgba(224, 247, 250, 0.65);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.55), 0 6px 18px rgba(14, 165, 233, 0.18);
        font-weight: 600;
    }
    .stButton > button[kind="primary"]:hover {
        filter: brightness(1.06);
        color: #061018;
    }

    /* Liquid Glass Hero Command Card */
    .vanta-hero {
        background: var(--v-glass-surface);
        backdrop-filter: blur(22px) saturate(150%);
        -webkit-backdrop-filter: blur(22px) saturate(150%);
        border: 1px solid rgba(255, 255, 255, 0.17);
        box-shadow: var(--v-glass-shadow);
        border-radius: 16px;
        padding: 18px 22px;
        margin-bottom: 12px;
    }
    .vanta-hero-grid {
        display: grid;
        grid-template-columns: minmax(0, 1fr) auto;
        align-items: center;
        gap: 16px;
    }
    .vanta-hero-right {
        text-align: right;
        display: flex;
        flex-direction: column;
        align-items: flex-end;
    }
    h1.vanta-hero-title {
        font-size: 1.5rem !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em;
        margin: 0;
        line-height: 1.2;
        color: #7dd3fc !important;
        background: var(--v-accent-grad) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
        background-clip: text !important;
        display: inline-block;
    }
    .vanta-hero-sub {
        color: var(--v-silver);
        font-size: 0.78rem;
        margin-top: 6px;
        line-height: 1.45;
        font-family: "SF Mono", ui-monospace, "JetBrains Mono", monospace;
    }

    /* Signature 6px live status dot */
    .v-dot {
        display: inline-block;
        width: 6px;
        height: 6px;
        border-radius: 999px;
        margin-right: 6px;
        vertical-align: middle;
    }
    .v-dot--ok   { background: var(--v-ok); }
    .v-dot--warn { background: var(--v-warn); }
    .v-dot--err  { background: var(--v-err); }
    .v-dot--idle { background: transparent; border: 1.25px solid var(--v-muted); }

    /* Liquid Glass Status Pill & Concentric Channel Chips */
    .v-status-tag {
        display: inline-flex;
        align-items: center;
        background: var(--v-glass-bg);
        backdrop-filter: blur(14px) saturate(140%);
        -webkit-backdrop-filter: blur(14px) saturate(140%);
        color: var(--v-paper);
        border: 1px solid rgba(255, 255, 255, 0.18);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.24);
        padding: 6px 12px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 500;
        font-family: "SF Mono", ui-monospace, "JetBrains Mono", monospace;
    }
    .channel-matrix {
        display: inline-flex;
        gap: 4px;
        flex-wrap: wrap;
        margin-top: 8px;
        justify-content: flex-end;
        background: rgba(16, 20, 28, 0.45);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 10px;
        padding: 3px 4px;
    }
    .ch-chip {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.10);
        color: var(--v-silver);
        padding: 3px 8px;
        border-radius: 7px;
        font-size: 0.75rem;
        font-weight: 500;
        font-family: "SF Mono", ui-monospace, "JetBrains Mono", monospace;
    }

    /* Liquid Glass System State Banners (Full perimeter semantic tint — zero one-sided stripe bars) */
    .v-banner {
        background: var(--v-glass-surface);
        backdrop-filter: var(--v-glass-blur);
        -webkit-backdrop-filter: var(--v-glass-blur);
        border: 1px solid rgba(255, 255, 255, 0.15);
        box-shadow: var(--v-glass-shadow);
        border-radius: 12px;
        padding: 11px 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        font-size: 0.875rem;
        font-weight: 500;
        color: var(--v-paper);
        margin-bottom: 16px;
    }
    .v-banner--ok {
        border-color: rgba(76, 195, 138, 0.34);
        background: linear-gradient(135deg, rgba(76, 195, 138, 0.08) 0%, rgba(13, 16, 22, 0.56) 100%);
    }
    .v-banner--warn {
        border-color: rgba(212, 163, 73, 0.38);
        background: linear-gradient(135deg, rgba(212, 163, 73, 0.09) 0%, rgba(13, 16, 22, 0.56) 100%);
    }
    .v-banner--err {
        border-color: rgba(229, 72, 77, 0.42);
        background: linear-gradient(135deg, rgba(229, 72, 77, 0.10) 0%, rgba(13, 16, 22, 0.56) 100%);
    }
    .v-banner--idle {
        border-color: rgba(255, 255, 255, 0.15);
    }
    .v-banner-meta {
        font-family: "SF Mono", ui-monospace, "JetBrains Mono", monospace;
        font-size: 0.75rem;
        color: var(--v-muted);
    }

    /* Liquid Glass Telemetry Card with Integrated Individual Graph */
    .v-sensor-state,
    .v-sensor-card {
        background: var(--v-glass-surface);
        backdrop-filter: var(--v-glass-blur);
        -webkit-backdrop-filter: var(--v-glass-blur);
        border: 1px solid rgba(255, 255, 255, 0.15);
        box-shadow: var(--v-glass-shadow);
        border-radius: 14px;
        padding: 12px 13px 10px 13px;
        margin-bottom: 10px;
        overflow: hidden;
        transition: border-color 150ms var(--v-ease);
    }
    .v-sensor-card:hover {
        border-color: var(--v-line-strong);
    }
    .v-sensor-state--err,
    .v-sensor-card--err {
        border-color: rgba(229, 72, 77, 0.42);
        background: linear-gradient(135deg, rgba(229, 72, 77, 0.08) 0%, rgba(13, 16, 22, 0.58) 100%);
    }
    .v-sensor-card--warn {
        border-color: rgba(212, 163, 73, 0.38);
        background: linear-gradient(135deg, rgba(212, 163, 73, 0.07) 0%, rgba(13, 16, 22, 0.58) 100%);
    }
    .v-sensor-card--ok {
        border-color: rgba(76, 195, 138, 0.28);
    }
    .v-sensor-state--idle,
    .v-sensor-card--idle {
        border-color: rgba(255, 255, 255, 0.14);
    }
    .v-card-head {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 8px;
        margin-bottom: 8px;
    }
    .v-sensor-title {
        font-size: 0.78rem;
        font-weight: 500;
        color: var(--v-muted);
        margin: 0 0 2px 0;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }
    .v-sensor-val {
        font-family: "SF Mono", ui-monospace, "JetBrains Mono", monospace;
        font-variant-numeric: tabular-nums;
        font-size: 1.06rem;
        font-weight: 600;
        line-height: 1.15;
        white-space: nowrap;
        color: #7dd3fc;
        background: var(--v-accent-grad);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        width: fit-content;
        margin: 0;
    }
    .v-sensor-val--idle {
        background: none;
        -webkit-text-fill-color: var(--v-silver);
        color: var(--v-silver);
    }
    .v-sensor-val--err {
        background: none;
        -webkit-text-fill-color: #e5484d;
        color: #e5484d;
    }
    .v-card-meta {
        text-align: right;
        flex-shrink: 0;
    }
    .v-card-pill {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        font-family: "SF Mono", ui-monospace, "JetBrains Mono", monospace;
        font-size: 0.67rem;
        font-weight: 500;
        padding: 2px 6px;
        white-space: nowrap;
        border-radius: 999px;
        border: 1px solid rgba(255, 255, 255, 0.14);
        background: rgba(255, 255, 255, 0.05);
        color: var(--v-silver);
    }
    .v-card-pill--ok { border-color: rgba(76, 195, 138, 0.35); color: #8be0b8; }
    .v-card-pill--warn { border-color: rgba(212, 163, 73, 0.40); color: #f1c66d; }
    .v-card-pill--err { border-color: rgba(229, 72, 77, 0.45); color: #ff8e92; }
    .v-plot-box {
        background: rgba(7, 9, 13, 0.46);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 6px 8px 4px 8px;
        margin-bottom: 6px;
        white-space: nowrap;
    }
    .v-plot-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 6px;
        white-space: nowrap;
        font-family: "SF Mono", ui-monospace, "JetBrains Mono", monospace;
        font-size: 0.64rem;
        color: var(--v-mid);
        margin-bottom: 2px;
    }
    .v-sensor-sub {
        font-size: 0.69rem;
        color: var(--v-muted);
        font-family: "SF Mono", ui-monospace, "JetBrains Mono", monospace;
        line-height: 1.3;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    /* Liquid Glass Optical Empty State Placeholder */
    .v-empty-box {
        background: rgba(13, 16, 22, 0.42);
        backdrop-filter: blur(14px) saturate(135%);
        -webkit-backdrop-filter: blur(14px) saturate(135%);
        border: 1px dashed rgba(255, 255, 255, 0.18);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.10);
        border-radius: 10px;
        min-height: 82px;
        padding: 10px 6px;
        display: flex;
        align-items: center;
        justify-content: center;
        text-align: center;
        color: var(--v-muted);
        font-size: 0.75rem;
        font-family: "SF Mono", ui-monospace, "JetBrains Mono", monospace;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    /* Liquid Glass AI Summary Callout */
    .ai-summary-card {
        background: var(--v-glass-surface);
        backdrop-filter: var(--v-glass-blur);
        -webkit-backdrop-filter: var(--v-glass-blur);
        border: 1px solid rgba(255, 255, 255, 0.18);
        box-shadow: var(--v-glass-shadow);
        border-radius: 12px;
        padding: 16px 20px;
        margin: 8px 0 4px 0;
    }

    /* Flush Split Band: Feature Influence + Python Advisory underneath top overview */
    .v-split-band {
        display: grid;
        grid-template-columns: minmax(0, 2.58fr) minmax(0, 1.02fr);
        gap: 16px;
        align-items: stretch;
        margin: 4px 0 14px 0;
    }
    .v-influence-card,
    .v-advisory-card,
    .v-opt-card {
        background: var(--v-glass-surface);
        backdrop-filter: var(--v-glass-blur);
        -webkit-backdrop-filter: var(--v-glass-blur);
        border: 1px solid rgba(255, 255, 255, 0.15);
        box-shadow: var(--v-glass-shadow);
        border-radius: 14px;
        padding: 14px 16px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .v-opt-card {
        padding: 12px 14px;
        min-height: 112px;
        margin-top: 4px;
    }
    .v-advisory-card--ok, .v-opt-card--ok     { border-color: rgba(76, 195, 138, 0.34); background: linear-gradient(135deg, rgba(76, 195, 138, 0.07) 0%, rgba(13, 16, 22, 0.56) 100%); }
    .v-advisory-card--warn, .v-opt-card--warn { border-color: rgba(212, 163, 73, 0.38); background: linear-gradient(135deg, rgba(212, 163, 73, 0.08) 0%, rgba(13, 16, 22, 0.56) 100%); }
    .v-advisory-card--err, .v-opt-card--err   { border-color: rgba(229, 72, 77, 0.42); background: linear-gradient(135deg, rgba(229, 72, 77, 0.09) 0%, rgba(13, 16, 22, 0.56) 100%); }
    .v-opt-body {
        font-size: 0.79rem;
        line-height: 1.42;
        color: var(--v-silver);
        margin: 0 0 8px 0;
    }
    .v-band-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 10px;
        margin-bottom: 10px;
    }
    .v-band-title {
        font-size: 0.9rem;
        font-weight: 600;
        color: var(--v-paper);
        letter-spacing: -0.01em;
    }
    .v-band-sub {
        font-family: "SF Mono", ui-monospace, "JetBrains Mono", monospace;
        font-size: 0.72rem;
        color: var(--v-muted);
    }
    .v-influence-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 10px 14px;
    }
    .v-inf-item {
        background: rgba(7, 9, 13, 0.38);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 8px 10px;
    }
    .v-inf-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 6px;
        font-family: "SF Mono", ui-monospace, "JetBrains Mono", monospace;
        font-size: 0.72rem;
        color: var(--v-silver);
        margin-bottom: 6px;
        white-space: nowrap;
    }
    .v-inf-pts {
        color: var(--v-muted);
        font-variant-numeric: tabular-nums;
    }
    .v-inf-track {
        height: 6px;
        border-radius: 999px;
        background: #1a202b;
        overflow: hidden;
    }
    .v-inf-fill {
        height: 100%;
        border-radius: 999px;
        background: var(--v-accent-bar);
    }
    .v-advisory-body {
        font-size: 0.85rem;
        line-height: 1.5;
        color: var(--v-paper);
        margin: 0 0 10px 0;
    }

    /* Liquid Glass OODA Pipeline Flow Ribbon */
    .ooda-ribbon {
        background: rgba(14, 17, 24, 0.50);
        backdrop-filter: blur(16px) saturate(140%);
        -webkit-backdrop-filter: blur(16px) saturate(140%);
        border: 1px solid rgba(255, 255, 255, 0.14);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.16);
        border-radius: 10px;
        padding: 10px 12px;
        margin-bottom: 16px;
        font-size: 0.75rem;
        font-family: "SF Mono", ui-monospace, "JetBrains Mono", monospace;
        color: var(--v-silver);
        display: grid;
        grid-template-columns: repeat(5, minmax(0, 1fr));
        gap: 8px;
        text-align: center;
    }
    .ooda-step {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-radius: 6px;
        padding: 6px 8px;
    }

    /* Grouped Liquid Glass Tab Bar (concentric radii: 14px outer - 4px padding = 10px inner) */
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background: var(--v-glass-bg);
        backdrop-filter: blur(20px) saturate(145%);
        -webkit-backdrop-filter: blur(20px) saturate(145%);
        padding: 4px;
        border-radius: 14px;
        border: 1px solid rgba(255, 255, 255, 0.14);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.18);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        min-height: 36px;
        padding: 8px 14px;
        font-weight: 500;
        font-size: 0.875rem;
        color: var(--v-muted);
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(125, 211, 252, 0.18) 0%, rgba(255, 255, 255, 0.08) 100%) !important;
        color: #f4f6f8 !important;
        border: 1px solid rgba(125, 211, 252, 0.35);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.28);
    }

    @media (prefers-reduced-transparency: reduce) {
        section[data-testid="stSidebar"],
        .stTabs [data-baseweb="tab-list"],
        .stButton > button,
        .vanta-hero,
        .v-status-tag,
        .channel-matrix,
        [data-testid="stMetric"],
        [data-testid="stVerticalBlockBorderWrapper"] > div,
        [data-testid="stExpander"] details,
        [data-testid="stAlert"],
        .v-banner,
        .v-sensor-state,
        .v-empty-box,
        .ai-summary-card,
        .v-influence-card,
        .v-advisory-card,
        .v-opt-card,
        .v-inf-item,
        .ooda-ribbon,
        .chat-bubble-user,
        .chat-bubble-agent,
        .team-card {
            backdrop-filter: none !important;
            -webkit-backdrop-filter: none !important;
            background: #111318 !important;
        }
    }
    @media (prefers-reduced-motion: reduce) {
        .stButton > button,
        [data-testid="stMetric"] {
            transition: none !important;
        }
        .stButton > button:active {
            transform: none !important;
        }
    }
    @media (max-width: 960px) {
        .vanta-hero-grid {
            grid-template-columns: 1fr;
            align-items: flex-start;
        }
        .vanta-hero-right {
            text-align: left;
            align-items: flex-start;
        }
        .channel-matrix {
            justify-content: flex-start;
        }
        .ooda-ribbon {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        .v-split-band {
            grid-template-columns: 1fr;
        }
        .v-influence-grid {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
    }
    @media (max-width: 768px) {
        .block-container {
            padding-top: 0.85rem;
            padding-left: 0.9rem;
            padding-right: 0.9rem;
        }
        .vanta-hero {
            padding: 14px 16px;
        }
        h1.vanta-hero-title {
            font-size: 1.3rem !important;
        }
        section[data-testid="stSidebar"][aria-expanded="true"] {
            position: fixed !important;
            left: 0;
            top: 0;
            max-width: 85vw !important;
            z-index: 99999 !important;
            box-shadow: 0 20px 50px rgba(0, 0, 0, 0.72);
        }
        [data-testid="stMain"] {
            min-width: 0 !important;
            width: 100% !important;
        }
    }

    @media (prefers-contrast: more) {
        section[data-testid="stSidebar"],
        .stTabs [data-baseweb="tab-list"],
        .stButton > button,
        .vanta-hero,
        .v-status-tag,
        .channel-matrix,
        [data-testid="stMetric"],
        [data-testid="stVerticalBlockBorderWrapper"] > div,
        [data-testid="stExpander"] details,
        [data-testid="stAlert"],
        .v-banner,
        .v-sensor-state,
        .v-sensor-card,
        .v-plot-box,
        .ai-summary-card,
        .v-influence-card,
        .v-advisory-card,
        .v-opt-card,
        .v-inf-item,
        .ooda-ribbon,
        .chat-bubble-user,
        .chat-bubble-agent,
        .team-card {
            backdrop-filter: none !important;
            -webkit-backdrop-filter: none !important;
            background: #0d0f14 !important;
            border-color: rgba(244, 246, 248, 0.45) !important;
            border-width: 1.5px !important;
        }
    }

    /* Liquid Glass Chat Bubbles */
    .chat-bubble-user {
        background: linear-gradient(135deg, rgba(125, 211, 252, 0.14) 0%, rgba(22, 26, 34, 0.65) 100%);
        backdrop-filter: blur(16px) saturate(140%);
        -webkit-backdrop-filter: blur(16px) saturate(140%);
        color: var(--v-paper);
        padding: 12px 16px;
        border-radius: 14px 14px 4px 14px;
        margin: 8px 0;
        max-width: 84%;
        margin-left: auto;
        border: 1px solid rgba(125, 211, 252, 0.28);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.20);
        font-size: 0.875rem;
        line-height: 1.5;
    }
    .chat-bubble-agent {
        background: var(--v-glass-surface);
        backdrop-filter: blur(16px) saturate(140%);
        -webkit-backdrop-filter: blur(16px) saturate(140%);
        color: var(--v-paper);
        padding: 12px 16px;
        border-radius: 14px 14px 14px 4px;
        margin: 8px 0;
        max-width: 90%;
        border: 1px solid rgba(255, 255, 255, 0.15);
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.16);
        font-size: 0.875rem;
        line-height: 1.55;
    }
    .chat-bubble-agent code {
        background: rgba(22, 26, 34, 0.72);
        color: var(--v-silver);
        padding: 2px 6px;
        border-radius: 4px;
        font-family: "SF Mono", ui-monospace, "JetBrains Mono", monospace;
        font-size: 0.8125rem;
    }
    .chat-sender {
        font-family: "SF Mono", ui-monospace, "JetBrains Mono", monospace;
        font-size: 0.75rem;
        color: var(--v-muted);
        margin-bottom: 4px;
        display: block;
    }
    .orca-typing {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        min-height: 18px;
        color: var(--v-silver);
    }
    .orca-typing-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: var(--v-accent-solid);
        display: inline-block;
        animation: orcaBounce 1.1s infinite ease-in-out both;
    }
    .orca-typing-dot:nth-child(2) { animation-delay: 0.16s; }
    .orca-typing-dot:nth-child(3) { animation-delay: 0.32s; }
    @keyframes orcaBounce {
        0%, 80%, 100% { transform: scale(0.72); opacity: 0.35; }
        40% { transform: scale(1.05); opacity: 1.0; }
    }
    @media (prefers-reduced-motion: reduce) {
        .orca-typing-dot {
            animation: none;
            opacity: 0.85;
        }
    }

    /* Liquid Glass Team Cards */
    .team-card {
        background: var(--v-glass-surface);
        backdrop-filter: var(--v-glass-blur);
        -webkit-backdrop-filter: var(--v-glass-blur);
        border: 1px solid rgba(255, 255, 255, 0.15);
        box-shadow: var(--v-glass-shadow);
        border-radius: 14px;
        padding: 16px;
        height: 100%;
    }
    .team-name {
        font-size: 1rem;
        font-weight: 500;
        color: var(--v-paper);
        margin-bottom: 2px;
    }
    .team-role {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.75rem;
        font-weight: 400;
        color: var(--v-silver);
        margin-bottom: 8px;
    }
    .team-desc {
        font-size: 0.8125rem;
        color: var(--v-muted);
        line-height: 1.5;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# PERSISTENT SESSION STATE INITIALIZATION
# ============================================================
if "decision_log" not in st.session_state:
    st.session_state.decision_log = load_decision_log()
if "uploaded_image" not in st.session_state:
    st.session_state.uploaded_image = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {"role": "assistant", "content": "Orca ready. Monitoring live ESP32 serial telemetry and optical captures."}
    ]
if "baseline_recording" not in st.session_state:
    st.session_state.baseline_recording = False
if "baseline_target_n" not in st.session_state:
    st.session_state.baseline_target_n = 30
if "baseline_buffer" not in st.session_state:
    st.session_state.baseline_buffer = []
if "baseline_last_ts" not in st.session_state:
    st.session_state.baseline_last_ts = None
if "baseline_start_time" not in st.session_state:
    st.session_state.baseline_start_time = 0.0
if "baseline_error" not in st.session_state:
    st.session_state.baseline_error = ""
if "cached_ai_summary" not in st.session_state:
    st.session_state.cached_ai_summary = ""
if "cached_ai_summary_key" not in st.session_state:
    st.session_state.cached_ai_summary_key = None
if "cached_ai_summary_ts" not in st.session_state:
    st.session_state.cached_ai_summary_ts = 0.0
if "telemetry_history" not in st.session_state:
    st.session_state.telemetry_history = deque(maxlen=45)
if "last_hist_ts" not in st.session_state:
    st.session_state.last_hist_ts = None
if "snapshot_image" not in st.session_state:
    st.session_state.snapshot_image = None
if "snapshot_source_label" not in st.session_state:
    st.session_state.snapshot_source_label = ""
if "upload_clear_count" not in st.session_state:
    st.session_state.upload_clear_count = 0
if "latest_reading" not in st.session_state:
    st.session_state.latest_reading = None
if "latest_detection" not in st.session_state:
    st.session_state.latest_detection = None
if "latest_assessment" not in st.session_state:
    st.session_state.latest_assessment = None
if "demo_decision_log" not in st.session_state:
    st.session_state.demo_decision_log = []
if "demo_sample_nonce" not in st.session_state:
    st.session_state.demo_sample_nonce = 0
if "demo_current_reading" not in st.session_state:
    st.session_state.demo_current_reading = None
if "demo_current_sig" not in st.session_state:
    st.session_state.demo_current_sig = None
if "last_hw_mode_sig" not in st.session_state:
    st.session_state.last_hw_mode_sig = None


# ============================================================
# SIDEBAR CONTROLS (STRICTLY REAL HARDWARE & REAL FRAMES)
# ============================================================
with st.sidebar:
    c_logo, c_brand = st.columns([1, 2.3])
    with c_logo:
        if os.path.exists(LOGO_PATH):
            st.image(LOGO_PATH, width=64)
    with c_brand:
        st.markdown("### Team VANTA")
        st.caption("Tatweer Al Dhafra · Track 1: Environment")

    st.divider()

    # --- Hardware Connection (Live ESP32 or Explicit Demo Mode) ---
    st.subheader("Hardware connection")
    hardware_mode = st.radio(
        "Connection source",
        ["Live hardware (ESP32)", "Demo mode"],
        index=0,
        key="hardware_mode_radio",
        help="Defaults strictly to live ESP32 serial data. Switch to Demo mode to run simulated bench scenarios without hardware.",
    )
    is_demo_mode = hardware_mode == "Demo mode"

    if not is_demo_mode:
        st.caption("USB serial stream from classic ESP32 DevKit")
        detailed_ports = get_available_com_ports_detailed()
        port_desc_map = {"Select ESP32 port...": "Select ESP32 port..."}
        for dev, lbl in detailed_ports:
            port_desc_map[dev] = lbl

        port_options = ["Select ESP32 port..."] + [dev for dev, _ in detailed_ports]
        usb_hints = ("cp210", "ch340", "ch910", "ftdi", "usb", "uart", "esp32", "silicon", "wch")
        default_port_idx = 0
        for idx, (dev, lbl) in enumerate(detailed_ports, start=1):
            if any(h in lbl.lower() for h in usb_hints):
                default_port_idx = idx
                break

        selected_port = st.selectbox(
            "Serial port",
            port_options,
            index=default_port_idx,
            format_func=lambda dev: port_desc_map.get(dev, dev),
        )
        if st.button("Refresh serial ports", help="Rescan connected USB serial ports", width="stretch"):
            st.rerun()

        if selected_port and selected_port != "Select ESP32 port...":
            serial_src.set_port(selected_port)
            st.caption(f"Listening on `{selected_port}` at 115200 baud")
        else:
            serial_src.set_port(None)
            st.caption("Connect ESP32 over USB and pick its COM port")

        demo_scenario_key = "oil_spill"
        demo_pair_optical = False
    else:
        serial_src.set_port(None)
        st.caption("Synthetic bench simulator · Real baselines & audit logs stay isolated")
        demo_scenario_key = st.selectbox(
            "Demo scenario",
            list(SCENARIO_CATALOG.keys()),
            format_func=lambda k: SCENARIO_CATALOG[k]["label"],
            key="demo_scenario_select",
        )
        demo_pair_optical = st.toggle(
            "Pair sample tank image",
            value=True,
            key="demo_pair_optical_toggle",
            help="Pairs matching sample_images/ photo & clean coastal reference unless you capture or upload a real frame.",
        )
        if st.button("Stream new demo packet", width="stretch", help="Generates a fresh synthetic packet into the telemetry stream"):
            st.session_state.demo_sample_nonce += 1
            st.session_state.demo_current_reading = None
            st.rerun()
        st.caption(SCENARIO_CATALOG[demo_scenario_key]["why"])

    auto_refresh = st.toggle("Auto-refresh stream (1.5s)", value=False)

    current_hw_sig = (hardware_mode, demo_scenario_key if is_demo_mode else "")
    if st.session_state.get("last_hw_mode_sig") != current_hw_sig:
        if st.session_state.get("last_hw_mode_sig") is not None:
            st.session_state.telemetry_history.clear()
            st.session_state.last_hist_ts = None
            st.session_state.cached_ai_summary = ""
            st.session_state.cached_ai_summary_key = None
            st.session_state.demo_current_reading = None
            st.session_state.demo_current_sig = None
        if is_demo_mode:
            st.session_state.baseline_recording = False
        st.session_state.last_hw_mode_sig = current_hw_sig

    st.divider()

    # --- Optical Camera Feed (Real Captures Only) ---
    st.subheader("Optical feed")
    mirror_camera = False
    camera_option = st.radio(
        "Camera source",
        [
            "Webcam snapshot",
            "Upload water photo",
        ],
        index=0,
        label_visibility="collapsed",
    )

    if camera_option == "Upload water photo":
        uploaded = st.file_uploader(
            "Upload water image (JPG or PNG)",
            type=["jpg", "png", "jpeg"],
            key=f"water_uploader_{st.session_state.upload_clear_count}",
        )
        if uploaded is not None:
            st.session_state.uploaded_image = uploaded.getvalue()
        mirror_camera = st.toggle("Mirror horizontal", value=False, key="mirror_upload_img")
    else:
        cam_feed = st.selectbox(
            "Camera device",
            [0, 1, 2, "browser"],
            index=0,
            format_func=lambda idx: {
                0: "0 — Built-in webcam",
                1: "1 — External USB camera",
                2: "2 — Secondary camera",
                "browser": "Browser camera widget",
            }.get(idx, f"Camera {idx}"),
            key="snapshot_cam_feed",
        )
        mirror_camera = st.toggle("Mirror snapshot", value=False, key="mirror_snap_cam")
        if cam_feed == "browser":
            if mirror_camera:
                st.markdown(
                    "<style>[data-testid='stCameraInput'] video { transform: scaleX(-1); }</style>",
                    unsafe_allow_html=True,
                )
            cam_shot = st.camera_input(
                "Capture water frame",
                key=f"water_cam_input_{st.session_state.upload_clear_count}",
            )
            if cam_shot is not None:
                st.session_state.snapshot_image = cam_shot.getvalue()
                st.session_state.snapshot_source_label = "Browser camera"
        else:
            if st.button(f"Capture snapshot (Camera {cam_feed})", width="stretch", type="primary"):
                snap_bgr = capture_snapshot_from_device(int(cam_feed))
                if snap_bgr is not None:
                    ok_enc, enc_buf = cv2.imencode(".jpg", snap_bgr)
                    if ok_enc:
                        st.session_state.snapshot_image = enc_buf.tobytes()
                        st.session_state.snapshot_source_label = f"Camera {cam_feed}"
                        st.toast(f"Captured snapshot from Camera {cam_feed}")
                        st.rerun()
                else:
                    st.error(f"Camera {cam_feed} unavailable or returned no frame")

    with st.expander("Tank ROI crop & threshold", expanded=False):
        st.slider("Left offset (X %)", 0.0, 0.40, 0.10, 0.02, key="roi_x")
        st.slider("Top offset (Y %)", 0.0, 0.40, 0.10, 0.02, key="roi_y")
        st.slider("Box width (%)", 0.20, 1.00, 0.80, 0.02, key="roi_w")
        st.slider("Box height (%)", 0.20, 1.00, 0.80, 0.02, key="roi_h")
        st.slider(
            "CIELAB Delta E threshold",
            10.0,
            45.0,
            15.0,
            1.0,
            key="delta_e_thresh",
            help="Lower catches faint dyes; raise if indoor glare adds background noise.",
        )

    st.divider()

    # --- Sensor Calibration Expander ---
    with st.expander("Sensor calibration", expanded=False):
        cal_cfg = cached_load_calibration().copy()
        curr_clear = float(cal_cfg.get("turb_v_clear", 4.00))
        curr_cloudy = float(cal_cfg.get("turb_v_cloudy", 1.80))
        st.caption(f"Clear ref: {curr_clear:.2f} V · Cloudy ref: {curr_cloudy:.2f} V")

        cal_r = serial_src.get_latest_reading(calib=cal_cfg)
        calib_pin_interval = 1.5 if auto_refresh else None

        @st.fragment(run_every=calib_pin_interval)
        def _render_sidebar_live_pins():
            live_pin_r = serial_src.get_latest_reading(calib=cached_load_calibration())
            if live_pin_r.is_connected:
                temp_pin_str = f"{live_pin_r.temp_c:.1f} °C" if live_pin_r.ok_temp else "FAULT"
                st.caption(
                    f"Live pins · Temp {temp_pin_str} · Turb {live_pin_r.turb_v:.2f} V · "
                    f"TDS {live_pin_r.tds_v:.2f} V · pH {live_pin_r.ph_v:.2f} V"
                )
            else:
                st.caption("Live pins · Awaiting ESP32 telemetry")

        _render_sidebar_live_pins()

        if st.button(
            "Set clear turbidity from live V",
            width="stretch",
            help="Set current live ESP32 voltage as 0% clean reference",
        ):
            if mask_turb:
                st.error("Unmask Turbidity (GPIO 34) before calibrating from live hardware")
            elif cal_r.is_connected and cal_r.turb_v > 0.25:
                cal_cfg["turb_v_clear"] = round(float(cal_r.turb_v), 2)
                if cal_cfg["turb_v_clear"] <= curr_cloudy + 0.10:
                    cal_cfg["turb_v_cloudy"] = round(max(0.10, cal_cfg["turb_v_clear"] - 0.50), 2)
                    st.session_state["turb_cloudy_v_input"] = cal_cfg["turb_v_cloudy"]
                save_calibration_config(cal_cfg)
                cached_load_calibration.clear()
                st.toast(f"Clear turbidity calibrated to {cal_r.turb_v:.2f} V")
                st.rerun()
            else:
                st.error(f"Cannot calibrate clear V: ESP32 disconnected or voltage ({cal_r.turb_v:.2f} V) <= 0.25 V")

        if "sync_turb_cloudy_v" in st.session_state:
            st.session_state["turb_cloudy_v_input"] = min(4.20, max(0.10, float(st.session_state.pop("sync_turb_cloudy_v"))))
        elif "turb_cloudy_v_input" not in st.session_state:
            st.session_state.turb_cloudy_v_input = min(4.20, max(0.10, float(curr_cloudy)))
        v_cloudy = st.number_input(
            "Cloudy turbidity ref (V)",
            min_value=0.10,
            max_value=4.20,
            step=0.05,
            format="%.2f",
            key="turb_cloudy_v_input",
        )
        c_cld1, c_cld2 = st.columns(2)
        with c_cld1:
            if st.button("Save cloudy V", width="stretch"):
                if v_cloudy < float(curr_clear) - 0.15:
                    cal_cfg["turb_v_cloudy"] = round(float(v_cloudy), 2)
                    save_calibration_config(cal_cfg)
                    cached_load_calibration.clear()
                    st.toast(f"Cloudy reference saved ({v_cloudy:.2f} V)")
                    st.rerun()
                else:
                    st.error(f"Cloudy reference must be at least 0.15 V below Clear ref ({curr_clear:.2f} V)")
        with c_cld2:
            if st.button("Use live cloudy V", width="stretch"):
                if mask_turb:
                    st.error("Unmask Turbidity (GPIO 34) before calibrating from live hardware")
                elif cal_r.is_connected and 0.10 <= cal_r.turb_v < float(curr_clear) - 0.15:
                    cal_cfg["turb_v_cloudy"] = round(float(cal_r.turb_v), 2)
                    st.session_state["sync_turb_cloudy_v"] = cal_cfg["turb_v_cloudy"]
                    save_calibration_config(cal_cfg)
                    cached_load_calibration.clear()
                    st.toast(f"Cloudy turbidity calibrated to {cal_r.turb_v:.2f} V")
                    st.rerun()
                else:
                    st.error(f"Live voltage ({cal_r.turb_v:.2f} V) must be valid and below Clear ref ({curr_clear:.2f} V)")

        st.divider()
        st.caption("Two-point pH buffer calibration")
        if "ph_buf7_v_input" not in st.session_state:
            st.session_state.ph_buf7_v_input = min(3.30, max(0.10, float(cal_cfg.get("ph_cal_point1_v", 2.50))))
        if "ph_buf4_v_input" not in st.session_state:
            st.session_state.ph_buf4_v_input = min(3.30, max(0.10, float(cal_cfg.get("ph_cal_point2_v", 3.05))))

        c_phcap1, c_phcap2 = st.columns(2)
        with c_phcap1:
            if st.button("Read pH 7 V", width="stretch"):
                if mask_ph:
                    st.error("Unmask pH (GPIO 32) before calibrating")
                elif cal_r.is_connected and 0.10 <= cal_r.ph_v <= 3.30:
                    st.session_state.ph_buf7_v_input = round(float(cal_r.ph_v), 2)
                    st.toast(f"Captured pH 7.00 voltage: {cal_r.ph_v:.2f} V")
                    st.rerun()
                else:
                    st.error("ESP32 disconnected or pH voltage outside 0.10–3.30 V")
        with c_phcap2:
            if st.button("Read pH 4 V", width="stretch"):
                if mask_ph:
                    st.error("Unmask pH (GPIO 32) before calibrating")
                elif cal_r.is_connected and 0.10 <= cal_r.ph_v <= 3.30:
                    st.session_state.ph_buf4_v_input = round(float(cal_r.ph_v), 2)
                    st.toast(f"Captured pH 4.00 voltage: {cal_r.ph_v:.2f} V")
                    st.rerun()
                else:
                    st.error("ESP32 disconnected or pH voltage outside 0.10–3.30 V")

        v_buf7 = st.number_input(
            "pH 7.00 buffer (V)",
            min_value=0.10,
            max_value=3.30,
            step=0.01,
            format="%.2f",
            key="ph_buf7_v_input",
        )
        v_buf4 = st.number_input(
            "pH 4.00 buffer (V)",
            min_value=0.10,
            max_value=3.30,
            step=0.01,
            format="%.2f",
            key="ph_buf4_v_input",
        )
        if st.button("Apply pH calibration", width="stretch"):
            if abs(v_buf7 - v_buf4) < 0.05:
                st.error("Buffer voltages must differ by at least 0.05 V")
            else:
                slope, offset = calculate_ph_calibration_coefficients(v_buf7, 7.00, v_buf4, 4.00)
                cal_cfg["ph_cal_point1_v"] = round(float(v_buf7), 3)
                cal_cfg["ph_cal_point2_v"] = round(float(v_buf4), 3)
                cal_cfg["ph_slope"] = round(float(slope), 4)
                cal_cfg["ph_offset"] = round(float(offset), 4)
                save_calibration_config(cal_cfg)
                cached_load_calibration.clear()
                st.toast(f"pH calibrated (slope {slope:.3f}, offset {offset:.3f})")
                st.rerun()

    st.divider()

    # --- Clean-Water Baseline & ML Training (Live ESP32 Only) ---
    with st.expander("Baseline & ML training", expanded=True):
        samples_history = cached_load_baseline_samples()
        n_samples = len(samples_history)

        st.markdown(f"**ML samples: {n_samples}/200**")
        st.progress(min(1.0, n_samples / 200.0))
        if n_samples >= 200:
            st.caption(f"Isolation Forest active ({n_samples} live samples)")
        else:
            st.caption(f"Isolation Forest inactive ({n_samples}/200 samples)")

        base_info = cached_load_baseline()
        st.caption(f"Last updated: {base_info.get('last_updated', 'Never')}")

        if is_demo_mode:
            st.caption("Live baseline capture disabled in Demo mode")

        live_ml_200 = st.toggle(
            "Collect 200 live samples (~3.5m)",
            value=False,
            key="live_ml_200_toggle",
            disabled=st.session_state.baseline_recording or is_demo_mode,
            help="30s sets statistical Watch/Alert thresholds. 200 samples also enables 4D Isolation Forest ML.",
        )

        live_target_label = "200s + ML" if live_ml_200 else "30s"
        if st.button(f"Capture live baseline ({live_target_label})", width="stretch", disabled=st.session_state.baseline_recording or is_demo_mode):
            st.session_state.baseline_recording = True
            st.session_state.baseline_target_n = 200 if live_ml_200 else 30
            st.session_state.baseline_buffer = []
            st.session_state.baseline_last_ts = None
            st.session_state.baseline_start_time = time.time()
            st.session_state.baseline_error = ""
            st.rerun()
        if st.button("Reset baseline", help="Clear baseline sample bank and threshold stats", width="stretch", disabled=st.session_state.baseline_recording):
            save_baseline_samples([])
            save_baseline(DEFAULT_BASELINE.copy())
            cached_load_baseline.clear()
            cached_load_baseline_samples.clear()
            agent.reload_ml_model()
            st.toast("Baseline sample bank cleared (0/200)")
            st.rerun()

    st.divider()

    # --- Unwired Pin Mask (no fake voltage injection) ---
    st.subheader("Unwired pin mask")
    st.caption("Quarantine open pins when testing partial hardware")
    mask_temp = st.toggle(
        "Mask temperature (GPIO 4)",
        value=False,
        help="Sets ok_temp=0 and excludes DS18B20 GPIO 4 from scoring (TDS falls back to 25°C nominal).",
    )
    mask_ph = st.toggle(
        "Mask pH (GPIO 32)",
        value=False,
        help="Sets ok_ph=0 and excludes GPIO 32 from scoring when no pH probe is attached.",
    )
    mask_tds = st.toggle(
        "Mask TDS (GPIO 35)",
        value=False,
        help="Sets ok_tds=0 and excludes GPIO 35 from scoring when no TDS probe is attached.",
    )
    mask_turb = st.toggle(
        "Mask turbidity (GPIO 34)",
        value=False,
        help="Sets ok_turb=0 and excludes GPIO 34 from scoring when testing without turbidity.",
    )

    st.divider()
    st.caption(f"Orca mode: {get_llm_connection_status()}")
    st.caption(f"Key source: {get_gemini_key_source()}")

    if st.button("Clear optical captures", width="stretch"):
        st.session_state.uploaded_image = None
        st.session_state.snapshot_image = None
        st.session_state.snapshot_source_label = ""
        st.session_state.latest_detection = None
        st.session_state.cached_ai_summary = ""
        st.session_state.cached_ai_summary_key = None
        st.session_state.upload_clear_count += 1
        st.rerun()


# ============================================================
# DATA ACQUISITION HELPERS (STRICTLY REAL INPUTS)
# ============================================================
def get_camera_frame(cam_opt: str, mirror: bool = False) -> Optional[np.ndarray]:
    """
    Ingests a real visual frame from uploaded image bytes or webcam snapshot bytes.
    Returns None when no real image has been captured or uploaded yet.
    """
    img_bytes = None
    if cam_opt == "Upload water photo":
        img_bytes = st.session_state.get("uploaded_image")
    elif cam_opt == "Webcam snapshot":
        img_bytes = st.session_state.get("snapshot_image")

    if img_bytes is not None:
        file_bytes = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if img is not None:
            if mirror:
                img = cv2.flip(img, 1)
            return img

    return None


def _get_roi_dict() -> dict:
    return {
        "x_pct": float(st.session_state.get("roi_x", 0.10)),
        "y_pct": float(st.session_state.get("roi_y", 0.10)),
        "w_pct": float(st.session_state.get("roi_w", 0.80)),
        "h_pct": float(st.session_state.get("roi_h", 0.80)),
    }


def _render_sensor_graph_card(
    card_id: str,
    title: str,
    value_str: str,
    status_label: str,
    status_kind: str,
    series: list,
    y_min: float,
    y_max: float,
    unit_suffix: str,
    footer_text: str,
    watch_levels: Optional[list] = None,
    alert_levels: Optional[list] = None,
    empty_note: str = "Awaiting stream",
):
    """
    Renders a single Liquid Glass telemetry card combining the live readout,
    status badge, and an individual rolling SVG waveform graph with threshold lines.
    """
    stroke_map = {
        "ok": "#7dd3fc",
        "warn": "#d4a349",
        "err": "#e5484d",
        "idle": "#64748b",
    }
    dot_cls = {
        "ok": "v-dot--ok",
        "warn": "v-dot--warn",
        "err": "v-dot--err",
        "idle": "v-dot--idle",
    }.get(status_kind, "v-dot--idle")
    card_cls = f"v-sensor-card v-sensor-card--{status_kind}"
    val_cls = "v-sensor-val"
    if status_kind == "idle":
        val_cls = "v-sensor-val v-sensor-val--idle"
    elif status_kind == "err" and not series:
        val_cls = "v-sensor-val v-sensor-val--err"
    pill_cls = f"v-card-pill v-card-pill--{status_kind}" if status_kind in ("ok", "warn", "err") else "v-card-pill"

    stroke_color = stroke_map.get(status_kind, "#7dd3fc")
    clean_pts = [float(v) for v in (series or []) if v is not None and np.isfinite(float(v))]

    w_px, h_px = 280.0, 62.0
    pad_l, pad_r = 4.0, 274.0
    pad_t, pad_b = 7.0, 55.0

    span = y_max - y_min
    if span <= 1e-6:
        span = 1.0

    def _y_pos(val: float) -> float:
        norm = max(0.0, min(1.0, (val - y_min) / span))
        return round(pad_b - norm * (pad_b - pad_t), 2)

    guide_svg = []
    if clean_pts:
        # Mid grid line + threshold bands only when plotting live or demo points
        mid_y = round((pad_t + pad_b) * 0.5, 2)
        guide_svg.append(f'<line x1="{pad_l}" y1="{mid_y}" x2="{pad_r}" y2="{mid_y}" stroke="rgba(255,255,255,0.06)" stroke-width="1"/>')

        for wv in (watch_levels or []):
            wy = _y_pos(float(wv))
            guide_svg.append(
                f'<line x1="{pad_l}" y1="{wy}" x2="{pad_r}" y2="{wy}" '
                f'stroke="rgba(212,163,73,0.48)" stroke-width="1" stroke-dasharray="3 3"/>'
            )
        for av in (alert_levels or []):
            ay = _y_pos(float(av))
            guide_svg.append(
                f'<line x1="{pad_l}" y1="{ay}" x2="{pad_r}" y2="{ay}" '
                f'stroke="rgba(229,72,77,0.58)" stroke-width="1.15" stroke-dasharray="4 2"/>'
            )

    trace_svg = []
    grad_id = f"vgrad_{card_id}"
    if not clean_pts:
        trace_svg.append(
            f'<text x="140" y="41" text-anchor="middle" fill="#9da5b4" '
            f'font-family="JetBrains Mono, monospace" font-size="10">{html.escape(empty_note)}</text>'
        )
        pkt_label = "0 pkts"
    elif len(clean_pts) == 1:
        y0 = _y_pos(clean_pts[0])
        trace_svg.append(
            f'<polygon points="{pad_l},{y0} {pad_r},{y0} {pad_r},{pad_b} {pad_l},{pad_b}" fill="url(#{grad_id})"/>'
        )
        trace_svg.append(
            f'<line x1="{pad_l}" y1="{y0}" x2="{pad_r}" y2="{y0}" stroke="{stroke_color}" stroke-width="2" stroke-linecap="round"/>'
        )
        trace_svg.append(
            f'<circle cx="{pad_r}" cy="{y0}" r="5.5" fill="{stroke_color}" opacity="0.22"/>'
            f'<circle cx="{pad_r}" cy="{y0}" r="3.2" fill="{stroke_color}" stroke="#08090c" stroke-width="1.2"/>'
        )
        pkt_label = "1 pkt"
    else:
        n_pts = len(clean_pts)
        coords = []
        for idx, v in enumerate(clean_pts):
            xp = round(pad_l + (idx / float(n_pts - 1)) * (pad_r - pad_l), 2)
            yp = _y_pos(v)
            coords.append((xp, yp))
        poly_pts = " ".join(f"{x},{y}" for x, y in coords)
        area_pts = f"{coords[0][0]},{pad_b} " + poly_pts + f" {coords[-1][0]},{pad_b}"
        trace_svg.append(f'<polygon points="{area_pts}" fill="url(#{grad_id})"/>')
        trace_svg.append(
            f'<polyline fill="none" stroke="{stroke_color}" stroke-width="2" '
            f'stroke-linejoin="round" stroke-linecap="round" points="{poly_pts}"/>'
        )
        lx, ly = coords[-1]
        trace_svg.append(
            f'<circle cx="{lx}" cy="{ly}" r="5.5" fill="{stroke_color}" opacity="0.22"/>'
            f'<circle cx="{lx}" cy="{ly}" r="3.2" fill="{stroke_color}" stroke="#08090c" stroke-width="1.2"/>'
        )
        pkt_label = f"{n_pts} pkts"

    range_str = f"{y_min:g}–{y_max:g}{unit_suffix}".strip()
    svg_markup = (
        f'<svg viewBox="0 0 {int(w_px)} {int(h_px)}" width="100%" height="{int(h_px)}" '
        f'style="display:block; overflow:visible;" role="img" aria-label="{html.escape(title)} graph">'
        f'<defs>'
        f'<linearGradient id="{grad_id}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{stroke_color}" stop-opacity="0.28"/>'
        f'<stop offset="100%" stop-color="{stroke_color}" stop-opacity="0.01"/>'
        f'</linearGradient>'
        f'</defs>'
        + "".join(guide_svg)
        + "".join(trace_svg)
        + "</svg>"
    )

    card_html = (
        f'<div class="{card_cls}">'
        f'<div class="v-card-head">'
        f'<div style="min-width:0; flex:1;">'
        f'<div class="v-sensor-title">{html.escape(title)}</div>'
        f'<div class="{val_cls}">{html.escape(value_str)}</div>'
        f'</div>'
        f'<div class="v-card-meta">'
        f'<span class="{pill_cls}"><span class="v-dot {dot_cls}" style="margin-right:2px;"></span>{html.escape(status_label)}</span>'
        f'</div>'
        f'</div>'
        f'<div class="v-plot-box">'
        f'<div class="v-plot-top"><span>{html.escape(range_str)}</span><span>{html.escape(pkt_label)}</span></div>'
        f'{svg_markup}'
        f'</div>'
        f'<div class="v-sensor-sub">{html.escape(footer_text)}</div>'
        f'</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


def _render_optical_status_card(
    reading: SensorReading,
    detection: DetectionResult,
    assessment: AgentAssessment,
    base: dict,
    delta_e_thresh: float,
    has_optical_frame: bool,
    is_demo_mode: bool,
):
    """
    Renders a unified Liquid Glass status panel inside Optical surface inspection
    tailored to the active mode (Standby, Optical anomaly, Sub-surface alert, Fault, or Nominal)
    so the center column always stays informative and visually aligned with adjacent columns.
    """
    cov_pct = float(detection.coverage_pct or 0.0)
    card_cls = "v-opt-card"
    pill_cls = "v-card-pill"
    dot_cls = "v-dot--idle"
    pill_label = "Standby"
    title = "Optical analysis"

    if has_optical_frame and detection.threats:
        card_cls = "v-opt-card v-opt-card--err"
        pill_cls = "v-card-pill v-card-pill--err"
        dot_cls = "v-dot--err"
        pill_label = "Alert"
        title = "Optical anomaly"
        threat_lines = "<br>".join(f"&bull; {html.escape(str(t))}" for t in detection.threats)
        body_html = f'<p class="v-opt-body">{threat_lines}</p>'
        footer = f"ROI affected {cov_pct:.1f}% · ΔE thresh {delta_e_thresh:.0f}"
    elif not has_optical_frame:
        if is_demo_mode:
            msg = "Sample tank frame pairing is paused — enable Pair sample tank image or capture/upload a frame to inspect ROI vision."
        elif reading.is_connected:
            msg = "ESP32 probes active without optical imagery — capture a webcam frame or upload a water photo to pair CIELAB ΔE checks."
        else:
            msg = "Awaiting webcam snapshot or uploaded tank photo to run CIELAB ΔE color shift and HSV surface sheen inspection."
        body_html = f'<p class="v-opt-body">{html.escape(msg)}</p>'
        footer = f"Standby · ΔE thresh {delta_e_thresh:.0f}"
    else:
        triggers = []
        faults = []
        if reading.is_connected:
            t_b = base.get("temp_c", {})
            t_mean = float(t_b.get("mean", 24.5))
            tw_u = float(t_b.get("watch_upper", t_b.get("watch", 26.0)))
            tw_l = float(t_b.get("watch_lower", t_mean - max(0.5, tw_u - t_mean)))
            if not reading.ok_temp:
                faults.append("Temp ok=0")
            elif reading.temp_c >= tw_u or reading.temp_c <= tw_l:
                triggers.append(f"Temp {reading.temp_c:.1f}°C")

            if not reading.ok_turb:
                faults.append("Turb ok=0")
            elif reading.turbidity_relative >= float(base.get("turbidity_relative", {}).get("watch", 10.0)):
                triggers.append(f"Turbidity {reading.turbidity_relative:.1f}%")

            if not reading.ok_tds:
                faults.append("TDS ok=0")
            elif reading.tds_ppm >= float(base.get("tds_ppm", {}).get("watch", 200.0)):
                triggers.append(f"TDS {reading.tds_ppm:.0f} ppm")

            ph_b = base.get("ph_val", {})
            if not reading.ok_ph:
                faults.append("pH ok=0")
            elif reading.ph_val <= float(ph_b.get("watch_lower", 6.70)) or reading.ph_val >= float(ph_b.get("watch_upper", 7.30)):
                triggers.append(f"pH {reading.ph_val:.2f}")

        lvl = str(assessment.threat_level or "NO DATA").upper()
        if triggers:
            card_cls = "v-opt-card v-opt-card--warn"
            pill_cls = "v-card-pill v-card-pill--warn"
            dot_cls = "v-dot--warn"
            pill_label = "Surface clear"
            title = "Optical surface clear"
            body_html = (
                f'<p class="v-opt-body">Tank ROI matches clean reference ({cov_pct:.1f}% ΔE). '
                f'Sub-surface deviation ({html.escape(", ".join(triggers))}) causes no surface sheen and is caught by ESP32 probes.</p>'
            )
            footer = f"{lvl.title()} mode · ROI ΔE {cov_pct:.1f}% · ΔE thresh {delta_e_thresh:.0f}"
        elif faults:
            card_cls = "v-opt-card v-opt-card--warn"
            pill_cls = "v-card-pill v-card-pill--warn"
            dot_cls = "v-dot--warn"
            pill_label = "Surface clear"
            title = "Optical surface clear"
            body_html = (
                f'<p class="v-opt-body">Tank ROI matches clean reference ({cov_pct:.1f}% ΔE). '
                f'Quarantined channel ({html.escape(", ".join(faults))}) excluded safely while vision & active probes monitor intake.</p>'
            )
            footer = f"Fault isolation · ROI ΔE {cov_pct:.1f}% · ΔE thresh {delta_e_thresh:.0f}"
        elif reading.is_connected:
            card_cls = "v-opt-card v-opt-card--ok"
            pill_cls = "v-card-pill v-card-pill--ok"
            dot_cls = "v-dot--ok"
            pill_label = "Clear"
            title = "Optical surface clear"
            body_html = (
                f'<p class="v-opt-body">Tank ROI matches clean coastal reference ({cov_pct:.1f}% ΔE). '
                f'Zero oil sheen, surface film, or algal discoloration detected.</p>'
            )
            footer = f"Nominal · ROI ΔE {cov_pct:.1f}% · ΔE thresh {delta_e_thresh:.0f}"
        else:
            pill_cls = "v-card-pill v-card-pill--ok"
            dot_cls = "v-dot--ok"
            pill_label = "Clear"
            title = "Optical surface clear"
            body_html = (
                f'<p class="v-opt-body">Captured ROI matches clean reference ({cov_pct:.1f}% ΔE). '
                f'Connect ESP32 serial telemetry to verify sub-surface temperature, turbidity, TDS, and pH.</p>'
            )
            footer = f"Optical-only · ROI ΔE {cov_pct:.1f}% · ΔE thresh {delta_e_thresh:.0f}"

    st.markdown(
        f'<div class="{card_cls}">'
        f'<div>'
        f'<div class="v-band-head" style="margin-bottom:6px;">'
        f'<span class="v-band-title">{html.escape(title)}</span>'
        f'<span class="{pill_cls}"><span class="v-dot {dot_cls}" style="margin-right:2px;"></span>{html.escape(pill_label)}</span>'
        f'</div>'
        f'{body_html}'
        f'</div>'
        f'<div class="v-band-sub">{html.escape(footer)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def _render_influence_and_advisory_band(assessment: AgentAssessment):
    """
    Renders Feature Influence (6 deterministic weights in a compact 3x2 grid)
    flush alongside Python Advisory beneath the top telemetry/optical/risk overview.
    """
    short_map = {
        "Turbidity": "Turbidity",
        "TDS": "TDS",
        "pH": "pH",
        "Temperature": "Temperature",
        "OpenCV": "OpenCV",
        "Isolation": "ML index",
    }
    items_html = []
    for w in (assessment.weights_table or []):
        f_name = str(w.get("Feature", "")).strip()
        raw_pts = str(w.get("Points Awarded", "0.0 pts")).replace("pts", "").strip()
        raw_max = str(w.get("Max Weight", "10.0 pts")).replace("pts", "").strip()
        try:
            f_pts = float(raw_pts)
        except (ValueError, TypeError):
            f_pts = 0.0
        try:
            f_max = float(raw_max)
        except (ValueError, TypeError):
            f_max = 10.0
        pct = min(100.0, max(0.0, (f_pts / f_max) * 100.0)) if f_max > 0 else 0.0
        first_tok = f_name.split()[0] if f_name else "Sensor"
        short_n = short_map.get(first_tok, first_tok)
        items_html.append(
            f'<div class="v-inf-item">'
            f'<div class="v-inf-top"><span>{html.escape(short_n)}</span><span class="v-inf-pts">{f_pts:.1f}/{f_max:.0f}</span></div>'
            f'<div class="v-inf-track"><div class="v-inf-fill" style="width:{pct:.1f}%;"></div></div>'
            f'</div>'
        )

    lvl = str(assessment.threat_level or "NO DATA").upper()
    adv_kind = "err" if lvl in ("CRITICAL", "ALERT", "SENSOR FAULT") else ("warn" if lvl == "WATCH" else ("ok" if lvl == "NOMINAL" else "idle"))
    adv_card_cls = f"v-advisory-card v-advisory-card--{adv_kind}" if adv_kind in ("ok", "warn", "err") else "v-advisory-card"
    pill_cls = f"v-card-pill v-card-pill--{adv_kind}" if adv_kind in ("ok", "warn", "err") else "v-card-pill"
    dot_cls = f"v-dot--{adv_kind}" if adv_kind in ("ok", "warn", "err") else "v-dot--idle"
    gate_text = "Operator approval required" if assessment.requires_human_decision else "Standby · Zero actuator link"

    band_html = (
        '<div class="v-split-band">'
        '<div class="v-influence-card">'
        '<div class="v-band-head">'
        '<span class="v-band-title">Feature influence</span>'
        '<span class="v-band-sub">Deterministic 100-pt weighting</span>'
        '</div>'
        f'<div class="v-influence-grid">{"".join(items_html)}</div>'
        '</div>'
        f'<div class="{adv_card_cls}">'
        '<div>'
        '<div class="v-band-head">'
        '<span class="v-band-title">Python advisory</span>'
        f'<span class="{pill_cls}"><span class="v-dot {dot_cls}" style="margin-right:2px;"></span>{html.escape(lvl.title())}</span>'
        '</div>'
        f'<p class="v-advisory-body">{html.escape(assessment.recommended_action)}</p>'
        '</div>'
        f'<div class="v-band-sub">{html.escape(gate_text)}</div>'
        '</div>'
        '</div>'
    )
    st.markdown(band_html, unsafe_allow_html=True)


# ============================================================
# NON-BLOCKING LIVE BASELINE CAPTURE FRAGMENT
# ============================================================
@st.fragment(run_every=timedelta(milliseconds=450), key="live_baseline_sampler")
def render_live_baseline_collector():
    target_samples = int(st.session_state.get("baseline_target_n", 30))
    max_wait_sec = max(45.0, float(target_samples) * 1.4)
    calib_cfg = cached_load_calibration()
    r = serial_src.get_latest_reading(calib=calib_cfg)

    if mask_temp:
        r.ok_temp = 0
    if mask_ph:
        r.ok_ph = 0
    if mask_tds:
        r.ok_tds = 0
    if mask_turb:
        r.ok_turb = 0

    healthy_cnt = int(r.ok_temp) + int(r.ok_turb) + int(r.ok_tds) + int(r.ok_ph)
    masked_notes = []
    if not r.ok_temp:
        masked_notes.append("Temp skipped")
    if not r.ok_turb:
        masked_notes.append("Turbidity skipped")
    if not r.ok_tds:
        masked_notes.append("TDS skipped")
    if not r.ok_ph:
        masked_notes.append("pH skipped")

    if r.is_connected and healthy_cnt >= 1:
        if r.timestamp != st.session_state.baseline_last_ts:
            st.session_state.baseline_last_ts = r.timestamp
            st.session_state.baseline_buffer.append({
                "temp_c": r.temp_c if r.ok_temp else None,
                "turbidity_relative": r.turbidity_relative if r.ok_turb else None,
                "tds_ppm": r.tds_ppm if r.ok_tds else None,
                "ph_val": r.ph_val if r.ok_ph else None,
                "timestamp": r.timestamp,
            })

    collected = st.session_state.baseline_buffer
    elapsed = time.time() - st.session_state.baseline_start_time

    with st.container(border=True):
        c_prog, c_cancel = st.columns([4.5, 1])
        with c_prog:
            st.markdown(f"#### Live baseline capture — {len(collected)}/{target_samples} packets")
            st.progress(min(1.0, len(collected) / float(target_samples)))
            st.caption(f"Sampling 1 Hz verified packets from ESP32 ({elapsed:.1f}s / {max_wait_sec:.0f}s max)")
            if masked_notes:
                st.caption(f"Excluded channels: {', '.join(masked_notes)}")
        with c_cancel:
            st.write("")
            if st.button("Cancel", width="stretch"):
                st.session_state.baseline_recording = False
                st.session_state.baseline_buffer = []
                st.rerun()

    if len(collected) >= target_samples or elapsed >= max_wait_sec:
        if len(collected) >= 10:
            new_stats = compute_baseline_stats(collected, calib_cfg)
            prev_base = cached_load_baseline()
            for ch_key in ["temp_c", "turbidity_relative", "tds_ppm", "ph_val"]:
                if not any(s.get(ch_key) is not None for s in collected):
                    new_stats[ch_key] = prev_base.get(ch_key, DEFAULT_BASELINE[ch_key]).copy()
            save_baseline(new_stats)

            ml_ready_rows = [
                {
                    "temp_c": float(s["temp_c"]),
                    "turbidity_relative": float(s["turbidity_relative"]),
                    "tds_ppm": float(s["tds_ppm"]),
                    "ph_val": float(s["ph_val"]),
                    "timestamp": s["timestamp"],
                }
                for s in collected
                if (
                    s.get("temp_c") is not None
                    and s.get("turbidity_relative") is not None
                    and s.get("tds_ppm") is not None
                    and s.get("ph_val") is not None
                )
            ]
            all_samples = list(cached_load_baseline_samples())
            if ml_ready_rows:
                all_samples.extend(ml_ready_rows)
                all_samples = all_samples[-600:]
                save_baseline_samples(all_samples)
            cached_load_baseline.clear()
            cached_load_baseline_samples.clear()
            agent.reload_ml_model()
            st.session_state.baseline_recording = False
            if ml_ready_rows:
                st.toast(f"Live baseline saved (+{len(collected)} stats, +{len(ml_ready_rows)} ML rows)")
            else:
                st.toast(f"Live baseline saved for active probes ({len(collected)} packets)")
            st.rerun()
        else:
            st.session_state.baseline_recording = False
            st.session_state.baseline_error = f"Live baseline failed: fewer than 10 clean packets received within {max_wait_sec:.0f}s"
            st.rerun()


if st.session_state.baseline_recording and not is_demo_mode:
    render_live_baseline_collector()

if st.session_state.get("baseline_error"):
    st.error(st.session_state.baseline_error)
    st.session_state.baseline_error = ""


def _acquire_active_inputs(record_history: bool = False) -> dict:
    """
    Collects telemetry, optical frame, CIELAB/HSV analysis, and deterministic Python risk assessment
    for whichever connection mode is active (Live ESP32 hardware vs explicit Demo mode).
    """
    custom_roi = _get_roi_dict()
    delta_e_thresh = float(st.session_state.get("delta_e_thresh", 15.0))
    frame = get_camera_frame(camera_option, mirror=mirror_camera)
    demo_cfg = None
    demo_ref_bgr = None
    using_demo_sample_img = False

    if is_demo_mode:
        demo_cfg = SCENARIO_CATALOG[demo_scenario_key]
        calib_cfg = DEFAULT_CALIBRATION.copy()
        base = DEFAULT_BASELINE.copy()

        if frame is None and demo_pair_optical:
            ex_ref_path = os.path.join(SAMPLE_DIR, "clean_coastal_water.jpg")
            ex_img_path = os.path.join(SAMPLE_DIR, demo_cfg["img_file"])
            if os.path.exists(ex_ref_path):
                demo_ref_bgr = cv2.imread(ex_ref_path)
            if os.path.exists(ex_img_path):
                frame = cv2.imread(ex_img_path)
                using_demo_sample_img = frame is not None

        demo_sig = (demo_scenario_key, int(st.session_state.get("demo_sample_nonce", 0)))
        if record_history and auto_refresh:
            reading = SimulatorSource().get_reading(scenario=demo_cfg["sim_key"], calib=calib_cfg)
            st.session_state.demo_current_reading = reading
            st.session_state.demo_current_sig = demo_sig
        else:
            cached_demo = st.session_state.get("demo_current_reading")
            if cached_demo is None or st.session_state.get("demo_current_sig") != demo_sig:
                cached_demo = SimulatorSource().get_reading(scenario=demo_cfg["sim_key"], calib=calib_cfg)
                st.session_state.demo_current_reading = cached_demo
                st.session_state.demo_current_sig = demo_sig
            reading = cached_demo
    else:
        calib_cfg = cached_load_calibration()
        base = cached_load_baseline()
        reading = serial_src.get_latest_reading(calib=calib_cfg)

    # Apply unwired pin masks cleanly on a shallow copy without mutating cached readings
    if mask_temp or mask_ph or mask_tds or mask_turb:
        reading = copy.copy(reading)
        if mask_temp:
            reading.ok_temp = 0
            if reading.ok_tds and reading.is_connected:
                tds_fallback, tds_stat_fallback = calculate_tds_ppm(
                    reading.tds_v,
                    temp_c=float(calib_cfg.get("temp_nominal_c", 25.0)),
                )
                reading.tds_ppm = tds_fallback
                reading.tds_status = tds_stat_fallback
        if mask_ph:
            reading.ok_ph = 0
            reading.ph_status = "MASKED (UNWIRED PIN)"
        if mask_tds:
            reading.ok_tds = 0
            reading.tds_status = "MASKED (UNWIRED PIN)"
        if mask_turb:
            reading.ok_turb = 0

    detection: DetectionResult = analyze_frame(
        frame,
        roi=custom_roi,
        reference_frame=demo_ref_bgr,
        delta_e_threshold=delta_e_thresh,
    )
    has_optical_frame = detection.current_crop is not None

    if record_history and reading.is_connected and (reading.timestamp != st.session_state.get("last_hist_ts")):
        st.session_state.last_hist_ts = reading.timestamp
        st.session_state.telemetry_history.append({
            "Temperature (°C)": reading.temp_c if reading.ok_temp else None,
            "Turbidity (%)": reading.turbidity_relative if reading.ok_turb else None,
            "TDS (ppm)": reading.tds_ppm if reading.ok_tds else None,
            "pH": reading.ph_val if reading.ok_ph else None,
        })

    assessment: AgentAssessment = agent.analyze_mission(
        reading, detection, baseline=base, calib=calib_cfg
    )
    return {
        "calib_cfg": calib_cfg,
        "base": base,
        "custom_roi": custom_roi,
        "delta_e_thresh": delta_e_thresh,
        "frame": frame,
        "detection": detection,
        "has_optical_frame": has_optical_frame,
        "reading": reading,
        "assessment": assessment,
        "demo_cfg": demo_cfg,
        "demo_ref_bgr": demo_ref_bgr,
        "using_demo_sample_img": using_demo_sample_img,
    }


# ============================================================
# SECTION A: NON-BLOCKING LIVE MONITORING DASHBOARD FRAGMENT
# ============================================================
loop_interval = 1.5 if (auto_refresh and not st.session_state.baseline_recording) else None


@st.fragment(run_every=loop_interval)
def render_live_monitoring_dashboard():
    active = _acquire_active_inputs(record_history=True)
    calib_cfg = active["calib_cfg"]
    base = active["base"]
    custom_roi = active["custom_roi"]
    delta_e_thresh = active["delta_e_thresh"]
    frame = active["frame"]
    detection = active["detection"]
    has_optical_frame = active["has_optical_frame"]
    reading = active["reading"]
    assessment = active["assessment"]
    demo_cfg = active["demo_cfg"]
    demo_ref_bgr = active["demo_ref_bgr"]
    using_demo_sample_img = active["using_demo_sample_img"]

    st.session_state.latest_reading = reading
    st.session_state.latest_detection = detection
    st.session_state.latest_assessment = assessment

    # --- Hero Header Card (status conveyed via shape + label, not color alone) ---
    def _chip(label: str, state: str) -> str:
        glyph, glyph_color = {
            "ok": ("●", "#4cc38a"),
            "err": ("✕", "#e5484d"),
            "idle": ("○", "#aeb5c2"),
        }.get(state, ("○", "#aeb5c2"))
        return f'<span class="ch-chip"><span aria-hidden="true" style="color:{glyph_color};">{glyph}</span><span>{label}</span></span>'

    if is_demo_mode:
        healthy_channels = int(reading.ok_temp) + int(reading.ok_turb) + int(reading.ok_tds) + int(reading.ok_ph)
        tmp_state = "ok" if reading.ok_temp else "err"
        trb_state = "ok" if reading.ok_turb else "err"
        tds_state = "ok" if reading.ok_tds else "err"
        ph_state = "ok" if reading.ok_ph else "err"
        conf_label = f"Demo simulation · {healthy_channels}/4 virtual probes"
        live_tag = (
            f'<span class="v-status-tag">'
            f'<span class="v-dot v-dot--warn"></span>'
            f'DEMO · {html.escape(demo_cfg["short_label"].upper())}'
            f'</span>'
        )
    elif reading.is_connected:
        healthy_channels = int(reading.ok_temp) + int(reading.ok_turb) + int(reading.ok_tds) + int(reading.ok_ph)
        tmp_state = "ok" if reading.ok_temp else "err"
        trb_state = "ok" if reading.ok_turb else "err"
        tds_state = "ok" if reading.ok_tds else "err"
        ph_state = "ok" if reading.ok_ph else "err"
        system_confidence = int((healthy_channels / 4.0) * 100)
        conf_label = f"Channel health {system_confidence}% ({healthy_channels}/4 probes)"
        live_tag = '<span class="v-status-tag"><span class="v-dot v-dot--ok"></span>LIVE · ESP32</span>'
    else:
        tmp_state = trb_state = tds_state = ph_state = "idle"
        conf_label = "Serial link standby · 0/4 probes"
        live_tag = '<span class="v-status-tag"><span class="v-dot v-dot--idle"></span>NO DATA · ESP32 OFFLINE</span>'

    cam_state = "ok" if has_optical_frame else "idle"
    chips_html = "".join([
        _chip("TMP", tmp_state),
        _chip("TRB", trb_state),
        _chip("TDS", tds_state),
        _chip("pH", ph_state),
        _chip("CAM", cam_state),
    ])

    st.markdown(f"""
    <div class="vanta-hero">
        <div class="vanta-hero-grid">
            <div>
                <h1 class="vanta-hero-title">Project VANTA — Coastal Intake Monitor</h1>
                <div class="vanta-hero-sub">Tatweer Al Dhafra · Track 1: Environment · Team VANTA · ESP32 [GPIO 4 / 34 / 35 / 32] · OpenCV CIELAB · 4D Isolation Forest</div>
            </div>
            <div class="vanta-hero-right">
                <div>{live_tag}</div>
                <div class="channel-matrix">{chips_html}</div>
                <div class="v-mono" style="margin-top:6px; font-size:0.75rem; color:#bac2cf;">
                    {conf_label}
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # --- Main Status Banner ---
    if is_demo_mode:
        offline_suffix = f" · Demo mode ({html.escape(demo_cfg['short_label'])})"
    elif not reading.is_connected:
        offline_suffix = " · ESP32 offline (optical-only)"
    else:
        offline_suffix = ""

    if assessment.threat_level == "CRITICAL":
        st.markdown(
            f'<div class="v-banner v-banner--err">'
            f'<span><span class="v-dot v-dot--err"></span>Critical advisory — Risk {assessment.risk_score}/100 · {html.escape(assessment.primary_threat)}{offline_suffix}</span>'
            f'<span class="v-banner-meta">No actuator link · Human approval required</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    elif assessment.threat_level in ["ALERT", "WATCH"]:
        st.markdown(
            f'<div class="v-banner v-banner--warn">'
            f'<span><span class="v-dot v-dot--warn"></span>{assessment.threat_level.title()} advisory — Risk {assessment.risk_score}/100 · {html.escape(assessment.primary_threat)}{offline_suffix}</span>'
            f'<span class="v-banner-meta">No actuator link · Human review</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    elif not reading.is_connected:
        idle_msg = (
            "Optical frame analyzed · Connect ESP32 via USB serial or enable Demo mode for telemetry"
            if has_optical_frame
            else "Standby — connect ESP32 via USB serial, or switch Connection source to Demo mode"
        )
        st.markdown(
            f'<div class="v-banner v-banner--idle">'
            f'<span><span class="v-dot v-dot--idle"></span>{idle_msg}</span>'
            f'<span class="v-banner-meta">Valves physically isolated</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    elif is_demo_mode:
        st.markdown(
            f'<div class="v-banner v-banner--warn">'
            f'<span><span class="v-dot v-dot--warn"></span>Demo nominal — {html.escape(assessment.primary_threat)} ({html.escape(demo_cfg["short_label"])})</span>'
            f'<span class="v-banner-meta">Demo mode · Out-of-band monitor</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="v-banner v-banner--ok">'
            '<span><span class="v-dot v-dot--ok"></span>Nominal — live telemetry matches clean-water baseline</span>'
            '<span class="v-banner-meta">Standby · Out-of-band monitor</span>'
            '</div>',
            unsafe_allow_html=True,
        )

    # --- Balanced 3-Column Live Telemetry & Fusion Grid (2x2 Telemetry + Optical + Risk) ---
    col_telemetry, col_optical, col_assessment = st.columns([1.46, 1.12, 1.02])

    # COLUMN 1: 4 REAL PHYSICAL SENSORS IN A COMPACT 2x2 GRAPH GRID
    with col_telemetry:
        st.subheader("Physical telemetry")
        hist_list = list(st.session_state.telemetry_history)

        def _hist_series(col_key: str) -> list:
            return [row[col_key] for row in hist_list if row.get(col_key) is not None]

        row1_c1, row1_c2 = st.columns(2)
        row2_c1, row2_c2 = st.columns(2)

        with row1_c1:
            # 1. Turbidity (GPIO 34)
            turb_base = base.get("turbidity_relative", {})
            turb_w = float(turb_base.get("watch", 10.0))
            turb_a = float(turb_base.get("alert", 25.0))
            turb_series = _hist_series("Turbidity (%)")
            if not reading.is_connected:
                _render_sensor_graph_card(
                    "turb", "Turbidity (34)", "No data", "Offline", "idle",
                    [], 0.0, max(100.0, turb_a * 1.2), "%",
                    "Awaiting ESP32 stream",
                    watch_levels=[turb_w], alert_levels=[turb_a], empty_note="Awaiting ESP32",
                )
            elif reading.ok_turb == 0:
                src_prefix = "Demo" if is_demo_mode else "Live"
                turb_detail = (
                    "Masked (GPIO 34 unwired)"
                    if mask_turb
                    else f"{src_prefix} {reading.turb_v:.2f} V (check wiring)"
                )
                _render_sensor_graph_card(
                    "turb", "Turbidity (34)", "Masked" if mask_turb else "Fault",
                    "Masked" if mask_turb else "Fault", "err",
                    [], 0.0, max(100.0, turb_a * 1.2), "%",
                    turb_detail,
                    watch_levels=[turb_w], alert_levels=[turb_a],
                    empty_note="Masked" if mask_turb else "Probe fault",
                )
            else:
                t_val = reading.turbidity_relative
                t_tag, t_kind = ("Alert", "err") if t_val >= turb_a else (("Watch", "warn") if t_val >= turb_w else ("Normal", "ok"))
                t_series = turb_series or [t_val]
                t_ymax = round(min(105.0, max(turb_a * 1.35, max(t_series) * 1.15, 30.0)), 1)
                _render_sensor_graph_card(
                    "turb", "Turbidity (34)", f"{t_val:.1f}%", t_tag, t_kind,
                    t_series, 0.0, t_ymax, "%",
                    f"{reading.turb_v:.2f}V · W {turb_w:.0f}% · A {turb_a:.0f}%",
                    watch_levels=[turb_w], alert_levels=[turb_a],
                )

        with row1_c2:
            # 2. TDS (GPIO 35)
            tds_base = base.get("tds_ppm", {})
            tds_w = float(tds_base.get("watch", 200.0))
            tds_a = float(tds_base.get("alert", 350.0))
            tds_series = _hist_series("TDS (ppm)")
            if not reading.is_connected:
                _render_sensor_graph_card(
                    "tds", "TDS (35)", "No data", "Offline", "idle",
                    [], 0.0, max(tds_a * 1.3, 400.0), "ppm",
                    "Awaiting ESP32 stream",
                    watch_levels=[tds_w], alert_levels=[tds_a], empty_note="Awaiting ESP32",
                )
            elif reading.ok_tds == 0:
                src_prefix = "Demo" if is_demo_mode else "Live"
                tds_detail = (
                    "Masked (GPIO 35 unwired)"
                    if mask_tds
                    else f"{src_prefix} {reading.tds_v:.2f} V ({reading.tds_status})"
                )
                _render_sensor_graph_card(
                    "tds", "TDS (35)", "Masked" if mask_tds else "Fault",
                    "Masked" if mask_tds else "Fault", "err",
                    [], 0.0, max(tds_a * 1.3, 400.0), "ppm",
                    tds_detail,
                    watch_levels=[tds_w], alert_levels=[tds_a],
                    empty_note="Masked" if mask_tds else "Probe fault",
                )
            else:
                tds_val = reading.tds_ppm
                if tds_val > 1000.0:
                    tds_tag, tds_kind = ">1000", "err"
                elif tds_val >= tds_a:
                    tds_tag, tds_kind = "Alert", "err"
                elif tds_val >= tds_w:
                    tds_tag, tds_kind = "Watch", "warn"
                else:
                    tds_tag, tds_kind = "Normal", "ok"
                d_series = tds_series or [tds_val]
                d_ymax = round(max(tds_a * 1.35, max(d_series) * 1.15, 250.0), 0)
                _render_sensor_graph_card(
                    "tds", "TDS (35)", f"{tds_val:.0f} ppm", tds_tag, tds_kind,
                    d_series, 0.0, d_ymax, "ppm",
                    f"{reading.tds_v:.2f}V · W {tds_w:.0f} · A {tds_a:.0f}",
                    watch_levels=[tds_w], alert_levels=[tds_a],
                )

        with row2_c1:
            # 3. Approximate pH (GPIO 32)
            ph_base = base.get("ph_val", {})
            ph_mean = float(ph_base.get("mean", 7.00))
            w_u = float(ph_base.get("watch_upper", 7.30))
            w_l = float(ph_base.get("watch_lower", 6.70))
            a_u = float(ph_base.get("alert_upper", 7.45))
            a_l = float(ph_base.get("alert_lower", 6.55))
            ph_series = _hist_series("pH")
            if not reading.is_connected:
                _render_sensor_graph_card(
                    "ph", "pH (32)", "No data", "Offline", "idle",
                    [], max(0.0, a_l - 0.8), min(14.0, a_u + 0.8), "pH",
                    "Awaiting ESP32 stream",
                    watch_levels=[w_l, w_u], alert_levels=[a_l, a_u], empty_note="Awaiting ESP32",
                )
            elif reading.ok_ph == 0:
                src_prefix = "Demo" if is_demo_mode else "Live"
                ph_detail = (
                    "Masked (GPIO 32 unwired)"
                    if mask_ph
                    else f"{src_prefix} {reading.ph_v:.2f} V ({reading.ph_status})"
                )
                _render_sensor_graph_card(
                    "ph", "pH (32)", "Masked" if mask_ph else "Fault",
                    "Masked" if mask_ph else "Fault", "err",
                    [], max(0.0, a_l - 0.8), min(14.0, a_u + 0.8), "pH",
                    ph_detail,
                    watch_levels=[w_l, w_u], alert_levels=[a_l, a_u],
                    empty_note="Masked" if mask_ph else "Probe fault",
                )
            else:
                ph_val = reading.ph_val
                if ph_val < 0.0 or ph_val > 14.0 or "FAULT" in reading.ph_status:
                    ph_tag, ph_kind = "Fault", "err"
                elif ph_val >= a_u or ph_val <= a_l:
                    ph_tag, ph_kind = "Alert", "err"
                elif ph_val >= w_u or ph_val <= w_l:
                    ph_tag, ph_kind = "Watch", "warn"
                else:
                    ph_tag, ph_kind = "Normal", "ok"
                p_series = ph_series or [ph_val]
                p_ymin = round(max(0.0, min(a_l - 0.8, min(p_series) - 0.5)), 1)
                p_ymax = round(min(14.0, max(a_u + 0.8, max(p_series) + 0.5)), 1)
                _render_sensor_graph_card(
                    "ph", "pH (32)", f"{ph_val:.2f} pH", ph_tag, ph_kind,
                    p_series, p_ymin, p_ymax, "pH",
                    f"{reading.ph_v:.2f}V · W {w_l:.1f}–{w_u:.1f} · A {a_l:.1f}–{a_u:.1f}",
                    watch_levels=[w_l, w_u], alert_levels=[a_l, a_u],
                )

        with row2_c2:
            # 4. Water Temperature (DS18B20 GPIO 4)
            temp_base = base.get("temp_c", {})
            t_mean = float(temp_base.get("mean", 24.5))
            tw_u = float(temp_base.get("watch_upper", temp_base.get("watch", 26.0)))
            tw_l = float(temp_base.get("watch_lower", t_mean - max(0.5, tw_u - t_mean)))
            ta_u = float(temp_base.get("alert_upper", temp_base.get("alert", 27.5)))
            ta_l = float(temp_base.get("alert_lower", t_mean - max(1.0, ta_u - t_mean)))
            temp_series = _hist_series("Temperature (°C)")
            if not reading.is_connected:
                _render_sensor_graph_card(
                    "temp", "Temp (4)", "No data", "Offline", "idle",
                    [], round(ta_l - 1.5, 1), round(ta_u + 1.5, 1), "°C",
                    "Awaiting DS18B20 stream",
                    watch_levels=[tw_l, tw_u], alert_levels=[ta_l, ta_u], empty_note="Awaiting ESP32",
                )
            elif reading.ok_temp == 0:
                src_prefix = "Demo" if is_demo_mode else "Live"
                temp_detail = (
                    "Masked (TDS uses 25°C ref)"
                    if mask_temp
                    else f"{src_prefix} {reading.temp_c:.1f}°C (check 4.7kΩ pull-up)"
                )
                _render_sensor_graph_card(
                    "temp", "Temp (4)", "Masked" if mask_temp else "Fault",
                    "Masked" if mask_temp else "Fault", "err",
                    [], round(ta_l - 1.5, 1), round(ta_u + 1.5, 1), "°C",
                    temp_detail,
                    watch_levels=[tw_l, tw_u], alert_levels=[ta_l, ta_u],
                    empty_note="Masked" if mask_temp else "Probe fault",
                )
            else:
                t_c = reading.temp_c
                temp_tag, temp_kind = ("Alert", "err") if (t_c >= ta_u or t_c <= ta_l) else (("Watch", "warn") if (t_c >= tw_u or t_c <= tw_l) else ("Normal", "ok"))
                c_series = temp_series or [t_c]
                c_ymin = round(min(ta_l - 1.5, min(c_series) - 1.0), 1)
                c_ymax = round(max(ta_u + 1.5, max(c_series) + 1.0), 1)
                _render_sensor_graph_card(
                    "temp", "Temp (4)", f"{t_c:.2f} °C", temp_tag, temp_kind,
                    c_series, c_ymin, c_ymax, "°C",
                    f"1-Wire · W {tw_l:.1f}–{tw_u:.1f} · A {ta_l:.1f}–{ta_u:.1f}",
                    watch_levels=[tw_l, tw_u], alert_levels=[ta_l, ta_u],
                )

    # COLUMN 2: OPENCV OPTICAL STREAM & ROI INSPECTOR (Primary Visual Moment)
    with col_optical:
        st.subheader("Optical surface inspection")

        c_ref1, c_ref2 = st.columns([1.6, 1])
        with c_ref1:
            if st.button(
                "Capture reference",
                width="stretch",
                disabled=(not has_optical_frame) or using_demo_sample_img,
                help="Save current real frame as clean tank baseline inside ROI (disabled for synthetic demo photos)",
            ):
                if frame is not None and set_reference_frame(frame):
                    st.toast("Clean reference saved to config/clean_reference.jpg")
                    _safe_fragment_rerun()
                else:
                    st.error("Could not save clean reference frame")
        with c_ref2:
            if st.button(
                "Reset ref",
                width="stretch",
                disabled=not has_custom_reference_frame(),
                help="Remove custom live capture override and revert to clean reference.jpeg",
            ):
                reset_reference_frame()
                st.toast("Reverted to saved clean reference")
                _safe_fragment_rerun()

        if not has_optical_frame:
            if is_demo_mode:
                st.caption("Enable 'Pair sample tank image' or capture/upload a frame in the sidebar to inspect vision")
            elif camera_option == "Upload water photo":
                st.caption("Upload a real water photo in the sidebar to run optical inspection")
            else:
                st.caption("Capture a live webcam snapshot in the sidebar to run optical inspection")
        elif using_demo_sample_img:
            st.caption(f"Demo tank image: `{demo_cfg['img_file']}` vs `clean_coastal_water.jpg`")
        else:
            if camera_option == "Webcam snapshot":
                src_lbl = st.session_state.get("snapshot_source_label") or "Webcam"
                st.caption(f"Active snapshot source: {src_lbl}")
            if not has_reference_frame():
                st.caption("No clean tank reference captured yet — capture one above to enable CIELAB Delta E comparison")
            else:
                ref_full_tmp = demo_ref_bgr if demo_ref_bgr is not None else get_reference_frame()
                if frame is not None and ref_full_tmp is not None:
                    cur_ar = frame.shape[1] / max(1.0, float(frame.shape[0]))
                    ref_ar = ref_full_tmp.shape[1] / max(1.0, float(ref_full_tmp.shape[0]))
                    if abs(cur_ar - ref_ar) > 0.15:
                        st.caption("Aspect ratio differs from saved reference — center-cropped for comparison. Click Capture reference from this camera for exact framing.")

        col_v1, col_v2, col_v3 = st.columns(3)
        with col_v1:
            if detection.reference_image is not None:
                st.image(cv2.cvtColor(detection.reference_image, cv2.COLOR_BGR2RGB), caption="Clean reference", width="stretch")
            else:
                st.markdown('<div class="v-empty-box">No ref</div>', unsafe_allow_html=True)
        with col_v2:
            if detection.current_crop is not None:
                st.image(cv2.cvtColor(detection.current_crop, cv2.COLOR_BGR2RGB), caption="Current ROI", width="stretch")
            else:
                st.markdown('<div class="v-empty-box">No frame</div>', unsafe_allow_html=True)
        with col_v3:
            if detection.difference_image is not None:
                st.image(cv2.cvtColor(detection.difference_image, cv2.COLOR_BGR2RGB), caption="CIELAB Delta E", width="stretch")
            else:
                st.markdown('<div class="v-empty-box">No diff</div>', unsafe_allow_html=True)

        _render_optical_status_card(
            reading=reading,
            detection=detection,
            assessment=assessment,
            base=base,
            delta_e_thresh=delta_e_thresh,
            has_optical_frame=has_optical_frame,
            is_demo_mode=is_demo_mode,
        )

    # COLUMN 3: ORCA AI RISK ENGINE
    with col_assessment:
        st.subheader("Risk assessment")

        r_score = assessment.risk_score
        if assessment.threat_level == "NO DATA":
            st.metric(label="Composite risk score", value="— / 100", border=True)
            st.caption("Awaiting live sensor or optical input")
        else:
            st.metric(
                label="Composite risk score",
                value=f"{r_score:.1f} / 100",
                border=True,
            )
            st.caption(f"Level: {assessment.threat_level.title()}")

        needle_pos = min(98.5, max(1.5, float(r_score)))
        fill_color = (
            "#e5484d" if assessment.threat_level in ("CRITICAL", "ALERT")
            else ("#d4a349" if assessment.threat_level == "WATCH"
                  else ("#4cc38a" if reading.is_connected or has_optical_frame else "#555555"))
        )
        st.markdown(f"""
        <div style="margin: 12px 0 16px 0;">
            <div style="position: relative; height: 8px; border-radius: 4px; background: #1a1a1a; border: 1px solid rgba(244,244,244,0.10); overflow: visible;">
                <div style="width: {max(0.0, min(100.0, float(r_score))):.1f}%; height: 100%; background: {fill_color}; border-radius: 3px;"></div>
                <div style="position: absolute; top: -3px; bottom: -3px; left: 25%; width: 1px; background: rgba(244,244,244,0.22);"></div>
                <div style="position: absolute; top: -3px; bottom: -3px; left: 45%; width: 1px; background: rgba(244,244,244,0.22);"></div>
                <div style="position: absolute; top: -3px; bottom: -3px; left: 70%; width: 1px; background: rgba(244,244,244,0.22);"></div>
                <div style="position: absolute; top: -4px; bottom: -4px; left: {needle_pos}%; width: 3px; background: #f4f4f4; border-radius: 2px; transform: translateX(-50%);"></div>
            </div>
            <div class="v-mono" style="display: flex; justify-content: space-between; font-size: 0.75rem; color: #9da5b4; margin-top: 6px; gap: 4px;">
                <span>0</span>
                <span>25</span>
                <span>45</span>
                <span>70</span>
                <span>100</span>
            </div>
            <div class="v-mono" style="font-size: 0.75rem; color: #9da5b4; margin-top: 2px;">
                Watch 25+ · Alert 45+ · Critical 70+
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"**Classification:** `{assessment.primary_threat}`")
        st.markdown(f"**Isolation Forest:** `{assessment.ml_status}`")
        if assessment.ml_anomaly_score >= 0:
            st.caption(f"{getattr(agent, 'ml_dim', 4)}D anomaly index: {assessment.ml_anomaly_score:.1f}%")

    # --- Flush Lower Band: Feature Influence & Python Advisory directly underneath ---
    _render_influence_and_advisory_band(assessment)

    # --- Separate Isolated Card: AI Summary (Advisory Only) ---
    col_sum_title, col_sum_btn = st.columns([7.5, 2.5])
    with col_sum_title:
        st.markdown("#### AI summary (advisory only)")
    with col_sum_btn:
        force_refresh_summary = st.button("Refresh summary", width="stretch")

    current_summary_key = (
        is_demo_mode,
        demo_scenario_key if is_demo_mode else "",
        reading.is_connected,
        has_optical_frame,
        assessment.threat_level,
        assessment.primary_threat,
        tuple(detection.threats or ()),
        reading.ok_temp,
        reading.ok_turb,
        reading.ok_tds,
        reading.ok_ph,
    )
    now_ts = time.time()
    cooldown_ok = (now_ts - st.session_state.get("cached_ai_summary_ts", 0.0)) >= 20.0

    if not reading.is_connected and not has_optical_frame:
        ai_text = "Awaiting live ESP32 serial telemetry and optical water capture. No synthetic readings are shown."
    elif (
        force_refresh_summary
        or not st.session_state.get("cached_ai_summary")
        or (st.session_state.get("cached_ai_summary_key") != current_summary_key and cooldown_ok)
    ):
        with st.spinner("Updating summary..."):
            try:
                ai_text = get_ai_summary(reading, assessment, detection)
            except Exception:
                ai_text = (
                    f"Water status is {assessment.threat_level} "
                    f"(Risk score {assessment.risk_score}/100). {assessment.recommended_action}"
                )
            st.session_state.cached_ai_summary = ai_text
            st.session_state.cached_ai_summary_key = current_summary_key
            st.session_state.cached_ai_summary_ts = now_ts
    else:
        ai_text = st.session_state.cached_ai_summary

    safe_summary_html = format_safe_html(ai_text)
    st.markdown(f"""
    <div class="ai-summary-card">
        <p style="margin:0 0 8px 0; font-size:0.875rem; color:#f4f4f4; font-weight:400; line-height:1.55;">
            {safe_summary_html}
        </p>
        <div class="v-mono" style="font-size:0.75rem; color:#9da5b4;">
            Advisory text only — cannot modify Python risk scores or intake advisories
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ============================================================
    # SECTION B: HUMAN GOVERNANCE GATE (THE LAST HUMAN DECISION)
    # ============================================================
    st.divider()
    with st.container(border=True):
        st.subheader("The last human decision")
        st.caption(
            "Zero electrical or software link to intake valves or actuators — human operators hold 100% authority"
        )

        if assessment.requires_human_decision:
            st.warning(
                f"Operator review requested: Risk score {assessment.risk_score}/100 "
                f"({assessment.primary_threat}). Confirm intake action below."
            )
            if st.session_state.pop("clear_op_note", False):
                st.session_state["operator_justification_input"] = ""
            op_note = st.text_input(
                "Operator justification (optional)",
                placeholder="Observed surface sheen on optical feed; authorizing intake diversion",
                key="operator_justification_input",
            )
            col_app, col_rej = st.columns(2)
            with col_app:
                if st.button("Approve shutdown", type="primary", width="stretch"):
                    entry = {
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "action": "APPROVED (SHUTDOWN INTAKE)",
                        "threat": assessment.primary_threat,
                        "risk_score": assessment.risk_score,
                        "operator_note": op_note.strip() if op_note else "No note provided",
                        "temp_c": reading.temp_c if reading.ok_temp else None,
                        "turbidity_relative": reading.turbidity_relative if reading.ok_turb else None,
                        "tds_ppm": reading.tds_ppm if reading.ok_tds else None,
                        "approximate_ph": reading.ph_val if reading.ok_ph else None,
                        "optical_coverage_pct": detection.coverage_pct if has_optical_frame else None,
                        "recommendation": assessment.recommended_action,
                    }
                    if is_demo_mode:
                        entry["mode"] = f"DEMO ({demo_cfg['short_label']})"
                        st.session_state.demo_decision_log.append(entry)
                        st.session_state.clear_op_note = True
                        st.toast("Demo decision recorded in session (real audit log unchanged)")
                    else:
                        st.session_state.decision_log.append(entry)
                        save_decision_log(st.session_state.decision_log)
                        st.session_state.clear_op_note = True
                        st.toast("Shutdown decision recorded in audit log")
                    _safe_fragment_rerun()
            with col_rej:
                if st.button("Reject: false alarm", width="stretch"):
                    entry = {
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "action": "REJECTED (OPERATOR OVERRIDE)",
                        "threat": assessment.primary_threat,
                        "risk_score": assessment.risk_score,
                        "operator_note": op_note.strip() if op_note else "No note provided",
                        "temp_c": reading.temp_c if reading.ok_temp else None,
                        "turbidity_relative": reading.turbidity_relative if reading.ok_turb else None,
                        "tds_ppm": reading.tds_ppm if reading.ok_tds else None,
                        "approximate_ph": reading.ph_val if reading.ok_ph else None,
                        "optical_coverage_pct": detection.coverage_pct if has_optical_frame else None,
                        "recommendation": "Operator marked anomaly as benign variance",
                    }
                    if is_demo_mode:
                        entry["mode"] = f"DEMO ({demo_cfg['short_label']})"
                        st.session_state.demo_decision_log.append(entry)
                        st.session_state.clear_op_note = True
                        st.toast("Demo override recorded in session (real audit log unchanged)")
                    else:
                        st.session_state.decision_log.append(entry)
                        save_decision_log(st.session_state.decision_log)
                        st.session_state.clear_op_note = True
                        st.toast("Override recorded; intake remains open")
                    _safe_fragment_rerun()
        elif not reading.is_connected and not has_optical_frame:
            st.caption("Standby — awaiting live sensor stream or optical frame")
        else:
            st.caption("Nominal parameters — no intake valve intervention requested")

        active_log = st.session_state.demo_decision_log if is_demo_mode else st.session_state.decision_log
        if active_log:
            latest_dec = active_log[-1]
            st.divider()
            log_scope = "Last demo action (session only)" if is_demo_mode else "Last recorded action"
            st.caption(
                f"{log_scope}: `{latest_dec.get('action')}` at `{latest_dec.get('time')}` "
                f"({len(active_log)} total entries)"
            )

    # ============================================================
    # SECTION C: TECHNICAL & GOVERNANCE TABS
    # ============================================================
    st.divider()
    tab_trace, tab_weights, tab_audit, tab_examples, tab_gov = st.tabs([
        "Cognitive trace",
        "Weights & report",
        "Decision audit log",
        "Examples & demo",
        "Governance & team",
    ])

    # --- TAB 1: COGNITIVE TRACE & TRENDS ---
    with tab_trace:
        with st.container(border=True):
            st.subheader("Agent cognitive trace")
            st.caption("Deterministic pipeline: Observe -> Orient -> Decide -> Advise")

            st.markdown("""
            <div class="ooda-ribbon">
                <span class="ooda-step">1. Perception</span>
                <span class="ooda-step">2. Baseline check</span>
                <span class="ooda-step">3. ML (4D Forest)</span>
                <span class="ooda-step">4. Classification</span>
                <span class="ooda-step">5. Human gate</span>
            </div>
            """, unsafe_allow_html=True)

            cog1, cog2, cog3, cog4, cog5 = st.columns(5)

            with cog1:
                st.markdown("**1. Perception**")
                if not reading.is_connected:
                    temp_txt = turb_txt = tds_txt = ph_txt = "No data"
                else:
                    temp_txt = f"{reading.temp_c:.2f} °C" if reading.ok_temp else ("Masked" if mask_temp else "Fault")
                    turb_txt = f"{reading.turbidity_relative:.1f}%" if reading.ok_turb else ("Masked" if mask_turb else "Fault")
                    tds_txt = f"{reading.tds_ppm:.0f} ppm" if reading.ok_tds else ("Masked" if mask_tds else "Fault")
                    ph_txt = f"{reading.ph_val:.2f} pH" if reading.ok_ph else ("Masked" if mask_ph else "Fault")
                cam_txt = f"{detection.coverage_pct:.1f}% ROI" if has_optical_frame else "No frame"
                st.caption(
                    f"Temp: {temp_txt}\n\n"
                    f"Turb: {turb_txt}\n\n"
                    f"TDS: {tds_txt}\n\n"
                    f"pH: {ph_txt}\n\n"
                    f"Vision: {cam_txt}"
                )

            with cog2:
                st.markdown("**2. Baseline check**")
                c_stat = base.get("temp_c", {})
                t_stat = base.get("turbidity_relative", {})
                ph_mean_ref = base.get("ph_val", {}).get("mean", 7.00)
                ph_dev = abs(reading.ph_val - ph_mean_ref) if (reading.is_connected and reading.ok_ph) else None
                st.caption(
                    f"Temp alert: {c_stat.get('alert_upper', c_stat.get('alert', 27.5)):.1f} °C\n\n"
                    f"Turb watch: {t_stat.get('watch', 10.0)}%\n\n"
                    f"Turb alert: {t_stat.get('alert', 25.0)}%\n\n"
                    f"pH delta vs {ph_mean_ref:.2f}: {f'{ph_dev:.2f}' if ph_dev is not None else '—'}\n\n"
                    f"TDS alert: {base.get('tds_ppm', {}).get('alert', 350.0):.0f} ppm"
                )

            with cog3:
                st.markdown("**3. ML inference**")
                ml_score = assessment.ml_anomaly_score
                st.caption(
                    f"Model: Isolation Forest\n\n"
                    f"Space: {getattr(agent, 'ml_dim', 4)}D physical\n\n"
                    f"Index: {f'{ml_score:.1f}%' if ml_score >= 0 else '—'}\n\n"
                    f"State: {'Active' if agent.ml_model is not None else 'Off (<200)'}"
                )

            with cog4:
                st.markdown("**4. Classification**")
                st.caption(
                    f"Threat: {assessment.primary_threat}\n\n"
                    f"Score: {assessment.risk_score:.1f} / 100\n\n"
                    f"Level: {assessment.threat_level}"
                )

            with cog5:
                st.markdown("**5. Human policy**")
                st.caption(
                    f"Rule: Last human\n\n"
                    f"Actuator: Zero link\n\n"
                    f"Gate: {'Approval needed' if assessment.requires_human_decision else 'Standby'}"
                )

        st.subheader("Rolling telemetry stream (last 45 live packets)")
        if st.session_state.telemetry_history:
            chart_df = pd.DataFrame(list(st.session_state.telemetry_history)).apply(pd.to_numeric, errors="coerce")
            st.line_chart(chart_df, width="stretch", height=320)
        else:
            empty_stream_msg = (
                "Click 'Stream new demo packet' or enable 'Auto-refresh stream' in the sidebar to plot demo packets"
                if is_demo_mode
                else "Connect the ESP32 to stream live packets into the telemetry chart"
            )
            st.caption(empty_stream_msg)

    # --- TAB 2: WEIGHTS TABLE & INCIDENT JSON ---
    with tab_weights:
        st.subheader("Deterministic risk weights (100 pts total)")
        st.caption("Computed in Python (src/vanta_agent.py) without LLM intervention")
        if assessment.weights_table:
            st.dataframe(pd.DataFrame(assessment.weights_table), width="stretch", hide_index=True)

        st.markdown("**Extracted reasoning factors**")
        for r in assessment.reasons:
            st.markdown(f"- `{r}`")

        st.divider()
        with st.expander("Incident report (JSON)", expanded=False):
            st.json(assessment.incident_report)
            st.download_button(
                label="Download incident report",
                data=json.dumps(assessment.incident_report, indent=2),
                file_name="vanta_incident_report.json",
                mime="application/json",
                width="stretch",
            )

    # --- TAB 3: PERSISTENT AUDIT LOG ---
    with tab_audit:
        st.subheader("Timestamped operator decision log")
        st.caption("Persisted to config/decision_log.json across refreshes")
        if st.session_state.decision_log:
            log_df = pd.DataFrame(st.session_state.decision_log)
            st.dataframe(log_df, width="stretch", hide_index=True)
            c_dl, c_clr = st.columns([3, 1])
            with c_dl:
                st.download_button(
                    label="Download audit log (CSV)",
                    data=log_df.to_csv(index=False).encode("utf-8"),
                    file_name="vanta_decision_log.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with c_clr:
                if st.button("Clear audit log", width="stretch"):
                    st.session_state.decision_log = []
                    save_decision_log([])
                    st.toast("Audit log cleared")
                    _safe_fragment_rerun()
        else:
            st.caption("No operator shutdown approvals or false-alarm overrides logged yet")

        if st.session_state.demo_decision_log:
            st.divider()
            st.markdown("**Demo session decisions (not saved to config/decision_log.json)**")
            demo_df = pd.DataFrame(st.session_state.demo_decision_log)
            st.dataframe(demo_df, width="stretch", hide_index=True)

    # --- TAB 4: OFFLINE EXAMPLES & DEMO SANDBOX ---
    with tab_examples:
        st.subheader("Offline scenario examples")
        st.caption(
            "Illustrative walk-throughs using sample tank images and benchmark sensor profiles so judges can "
            "verify oil-spill, algal, turbidity, salinity, pH, and fault-quarantine logic even without live ESP32 hardware. "
            "Isolated from live monitoring and audit logs."
        )

        selected_ex_key = st.selectbox(
            "Select example scenario",
            list(SCENARIO_CATALOG.keys()),
            format_func=lambda k: SCENARIO_CATALOG[k]["label"],
            key="example_scenario_select",
        )
        ex_cfg = SCENARIO_CATALOG[selected_ex_key]

        # Deterministic sample cache per scenario so auto-refresh doesn't jitter example cards
        if "example_readings_cache" not in st.session_state:
            st.session_state.example_readings_cache = {}
        c_ex_info, c_ex_btn = st.columns([4, 1])
        with c_ex_info:
            st.caption(f"Mechanism: {ex_cfg['why']}")
        with c_ex_btn:
            if st.button("New sample", key="resample_example_btn", width="stretch"):
                st.session_state.example_readings_cache.pop(selected_ex_key, None)

        if selected_ex_key not in st.session_state.example_readings_cache:
            st.session_state.example_readings_cache[selected_ex_key] = SimulatorSource().get_reading(
                scenario=ex_cfg["sim_key"], calib=DEFAULT_CALIBRATION.copy()
            )
        ex_reading = st.session_state.example_readings_cache[selected_ex_key]

        ex_ref_path = os.path.join(SAMPLE_DIR, "clean_coastal_water.jpg")
        ex_img_path = os.path.join(SAMPLE_DIR, ex_cfg["img_file"])
        ex_ref_bgr = cv2.imread(ex_ref_path) if os.path.exists(ex_ref_path) else None
        ex_cur_bgr = cv2.imread(ex_img_path) if os.path.exists(ex_img_path) else None

        ex_det = analyze_frame(
            ex_cur_bgr,
            roi=custom_roi,
            reference_frame=ex_ref_bgr,
            delta_e_threshold=delta_e_thresh,
        )
        ex_assess = agent.analyze_mission(
            ex_reading, ex_det, baseline=DEFAULT_BASELINE.copy(), calib=DEFAULT_CALIBRATION.copy()
        )

        m0, m1, m2, m3, m4 = st.columns(5)
        with m0:
            st.metric(
                "Example temp",
                f"{ex_reading.temp_c:.1f} °C" if ex_reading.ok_temp else "Fault",
                border=True,
            )
            st.caption("DS18B20 GPIO 4" if ex_reading.ok_temp else "Quarantined (ok=0)")
        with m1:
            st.metric(
                "Example turbidity",
                f"{ex_reading.turbidity_relative:.1f}%" if ex_reading.ok_turb else "Fault",
                border=True,
            )
            st.caption(
                f"Probe voltage: {ex_reading.turb_v:.2f} V"
                if ex_reading.ok_turb
                else f"Quarantined (ok=0 · {ex_reading.turb_v:.2f} V)"
            )
        with m2:
            st.metric(
                "Example TDS",
                f"{ex_reading.tds_ppm:.0f} ppm" if ex_reading.ok_tds else "Fault",
                border=True,
            )
            st.caption(
                f"Probe voltage: {ex_reading.tds_v:.2f} V"
                if ex_reading.ok_tds
                else f"Quarantined (ok=0 · {ex_reading.tds_v:.2f} V)"
            )
        with m3:
            st.metric(
                "Example pH",
                f"{ex_reading.ph_val:.2f} pH" if ex_reading.ok_ph else "Fault",
                border=True,
            )
            st.caption(
                f"Probe voltage: {ex_reading.ph_v:.2f} V"
                if ex_reading.ok_ph
                else f"Quarantined (ok=0 · {ex_reading.ph_v:.2f} V)"
            )
        with m4:
            st.metric(
                "Example risk score",
                f"{ex_assess.risk_score:.1f} / 100",
                border=True,
            )
            st.caption(f"Level: {ex_assess.threat_level.title()}")

        ex_col_img, ex_col_meta = st.columns([1.35, 1.0])
        with ex_col_img:
            ec1, ec2, ec3 = st.columns(3)
            with ec1:
                if ex_det.reference_image is not None:
                    st.image(cv2.cvtColor(ex_det.reference_image, cv2.COLOR_BGR2RGB), caption="Clean sample ref", width="stretch")
            with ec2:
                if ex_det.current_crop is not None:
                    st.image(cv2.cvtColor(ex_det.current_crop, cv2.COLOR_BGR2RGB), caption="Example scene", width="stretch")
            with ec3:
                if ex_det.difference_image is not None:
                    st.image(cv2.cvtColor(ex_det.difference_image, cv2.COLOR_BGR2RGB), caption="CIELAB Delta E", width="stretch")
            if ex_det.threats:
                st.caption(f"Detected optical flags: {', '.join(ex_det.threats)} ({ex_det.coverage_pct:.1f}% ROI)")
            else:
                st.caption(f"Optical sample clear (Delta E variation {ex_det.coverage_pct:.1f}%)")
        with ex_col_meta:
            st.markdown(f"**Classification:** `{ex_assess.primary_threat}`")
            st.markdown(f"**Advisory:** {ex_assess.recommended_action}")
            st.markdown("**Extracted reasoning:**")
            for ex_r in ex_assess.reasons:
                st.caption(f"• {ex_r}")

        if ex_assess.weights_table:
            st.markdown("**Example risk weight breakdown:**")
            st.dataframe(pd.DataFrame(ex_assess.weights_table), width="stretch", hide_index=True)

    # --- TAB 5: GOVERNANCE, BUILT-VS-ROADMAP & TEAM ---
    with tab_gov:
        with st.expander("Ethical-risk governance & operational metrics", expanded=False):
            st.markdown("""
| Risk mode | Potential impact | Mitigation in VANTA |
| :--- | :--- | :--- |
| **False positive** | Unnecessary intake shutdown disrupts municipal drinking water supply | **The Last Human Decision**: zero actuator links; operator inspects telemetry and manually confirms |
| **False negative** | Undetected oil sheen or chemical plume damages RO membranes | **Dual-modality fusion**: combines turbidity attenuation, CIELAB optical inspection, and Isolation Forest ML |
| **Baseline drift** | Seasonal water variation triggers false warnings over time | **On-site baseline capture**: operators record live clean local intake samples to recompute limits |
| **Cyber-physical hazard** | Software error or prompt command actuates a physical valve | **Out-of-band read-only design**: complete physical and code isolation from intake hardware |
            """)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Bench node cost", "< $100", "4 probes + ESP32 + cam", border=True)
            k2.metric("Telemetry rate", "1 Hz", "vs 4–24h manual grab", border=True)
            k3.metric("RO stage value", "$50k–$250k", "Membrane protection target", border=True)
            k4.metric("Track alignment", "Al Dhafra", "Track 1: Environment", border=True)

        st.divider()
        st.subheader("Engineering honesty: built now vs. Phase 2 roadmap")
        col_built, col_road = st.columns(2)
        with col_built:
            with st.container(border=True):
                st.markdown("#### Built & verified now")
                st.markdown("""
- **Microcontroller:** Classic ESP32 DevKit (`ESP-WROOM-32`, USB 115200 baud, internal 12-bit ADC1)
- **Physical sensors (4):** DS18B20 Temperature (`GPIO 4`, OneWire + 4.7k pull-up), DFRobot Turbidity (`GPIO 34`), Gravity TDS (`GPIO 35`, `GPIO 27` isolation + live temp compensation), Analog pH (`GPIO 32`, 2-pt calibrated)
- **Computer vision:** Webcam snapshot or uploaded photo + Tank ROI + CIELAB Delta E heatmap + HSV sheen/algae/dye checks
- **Risk & ML:** Deterministic 100-pt Python risk engine, 4D Isolation Forest (`200+` live baseline samples), Gemini / offline Orca co-pilot
- **Governance:** Persistent human decision log with zero actuator wiring
                """)
        with col_road:
            with st.container(border=True):
                st.markdown("#### Phase 2 roadmap (not built)")
                st.markdown("""
- **Submersible frame:** Autonomous Underwater Vehicle (AUV) composite hull & vectored thrusters (`https://vanta-pl58p7.freebuff.site/`)
- **Official website & HOPE 26:** Project organization, milestones & 7-stage vision (`https://vantaofficial.freebuff.site/`)
- **Controller upgrade:** ESP32-S3 flight node & external 16-bit `ADS1115` I2C ADC
- **Navigation:** Doppler Velocity Log (DVL), 9-axis IMU, hydrostatic depth hold & obstacle sonar
- **Field infrastructure:** Oceanographic PSU salinity probe & solar offshore recharge dock
                """)

        st.divider()
        st.subheader("Team VANTA — Tatweer Al Dhafra roster")
        st.caption("Software built using AI coding tools (Antigravity / Gemini), architected, calibrated, and physically tested by Team VANTA")

        t1, t2, t3, t4 = st.columns(4)
        with t1:
            st.markdown("""
            <div class="team-card">
                <div class="team-name">Ihsaan Niyas</div>
                <div class="team-role">Team leader & founder</div>
                <div class="team-desc">Originated Project VANTA's concept, Al Dhafra coastal desalination protection challenge, and mission architecture.</div>
            </div>
            """, unsafe_allow_html=True)
        with t2:
            st.markdown("""
            <div class="team-card">
                <div class="team-name">Advaith Ashok</div>
                <div class="team-role">Co-founder · Systems & validation</div>
                <div class="team-desc">Led systems integration support, ethical-risk governance validation, field documentation, and user feedback trials.</div>
            </div>
            """, unsafe_allow_html=True)
        with t3:
            st.markdown("""
            <div class="team-card">
                <div class="team-name">Aban Nizar</div>
                <div class="team-role">Co-founder · Hardware & testing</div>
                <div class="team-desc">Assembled benchtop ESP32 rig, ran physical tank contamination trials, and verified probe safety and readings.</div>
            </div>
            """, unsafe_allow_html=True)
        with t4:
            st.markdown("""
            <div class="team-card">
                <div class="team-name">Muhammed Fadil vs</div>
                <div class="team-role">Co-founder & lead software dev</div>
                <div class="team-desc">Directed software architecture, calibration pipeline, ESP32-Python integration, OpenCV/ML tuning, and testing.</div>
            </div>
            """, unsafe_allow_html=True)


# ============================================================
# SECTION D: INDEPENDENT UNINTERRUPTED ORCA CHAT FRAGMENT
# ============================================================
def _scroll_orca_chat_to_bottom(trigger_id: str, force: bool = False):
    """
    Attaches a MutationObserver + container-scoped smooth scroll directly on the
    scrollable chat stream wrapper so the chat box auto-scrolls cleanly as tokens arrive
    without hijacking the outer dashboard scroll position.
    """
    force_js = "true" if force else "false"
    st.html(
        f"""
        <!-- orca-scroll:{trigger_id} -->
        <script>
        (() => {{
            function findScrollBox(anchor) {{
                let el = anchor.parentElement;
                while (el && el !== document.body) {{
                    const style = window.getComputedStyle(el);
                    const ovY = style.overflowY;
                    if ((['auto', 'scroll', 'overlay'].includes(ovY) || el.scrollHeight > el.clientHeight + 2) && el.clientHeight > 120 && el.clientHeight <= 420) {{
                        return el;
                    }}
                    el = el.parentElement;
                }}
                return null;
            }}

            function scrollChatToBottom(smooth) {{
                const anchors = document.querySelectorAll('.orca-scroll-anchor');
                if (!anchors.length) return;
                const anchor = anchors[anchors.length - 1];
                const box = findScrollBox(anchor);
                if (!box) return;

                if ({force_js}) {{
                    box.dataset.orcaAutoPinned = '1';
                }} else if (box.dataset.orcaAutoPinned === '0') {{
                    return;
                }}

                box.scrollTo({{
                    top: box.scrollHeight,
                    behavior: smooth ? 'smooth' : 'auto'
                }});

                if (!box.dataset.orcaObserverAttached) {{
                    box.dataset.orcaObserverAttached = '1';
                    box.dataset.orcaAutoPinned = '1';

                    box.addEventListener('scroll', () => {{
                        const gap = box.scrollHeight - box.scrollTop - box.clientHeight;
                        box.dataset.orcaAutoPinned = gap < 48 ? '1' : '0';
                    }}, {{ passive: true }});

                    const obs = new MutationObserver(() => {{
                        if (box.dataset.orcaAutoPinned !== '0') {{
                            requestAnimationFrame(() => {{
                                box.scrollTop = box.scrollHeight;
                            }});
                        }}
                    }});
                    obs.observe(box, {{ childList: true, subtree: true, characterData: true }});
                }}
            }}

            requestAnimationFrame(() => scrollChatToBottom(true));
            setTimeout(() => scrollChatToBottom(true), 60);
            setTimeout(() => scrollChatToBottom(false), 180);
        }})();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def _clear_orca_chat():
    st.session_state.chat_history = [
        {"role": "assistant", "content": "Orca ready. Monitoring live ESP32 serial telemetry and optical captures."}
    ]


@st.fragment
def render_orca_chat_interface():
    def _get_live_context():
        cur_r = st.session_state.get("latest_reading")
        cur_a = st.session_state.get("latest_assessment")
        cur_d = st.session_state.get("latest_detection")
        if cur_r is None or cur_a is None or cur_d is None:
            active_tmp = _acquire_active_inputs(record_history=False)
            cur_r = active_tmp["reading"]
            cur_a = active_tmp["assessment"]
            cur_d = active_tmp["detection"]
        return cur_r, cur_a, cur_d

    chat_box = st.container(border=True)
    with chat_box:
        col_c_hdr, col_c_btn = st.columns([7.2, 2.8])
        with col_c_hdr:
            st.subheader("ORCA AI")
        with col_c_btn:
            st.write("")
            st.button(
                "Clear chat",
                width="stretch",
                help="Reset conversation history",
                on_click=_clear_orca_chat,
            )
        st.caption("Ask about live telemetry, sensor physics, hardware limits, or ethical safeguards")

        msg_stream = st.container(height=280)
        with msg_stream:
            for msg in st.session_state.chat_history:
                formatted = format_safe_html(msg["content"])
                if msg["role"] == "user":
                    st.markdown(
                        f'<div class="chat-bubble-user"><span class="chat-sender">Operator</span>{formatted}</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div class="chat-bubble-agent"><span class="chat-sender">Orca</span>{formatted}</div>',
                        unsafe_allow_html=True,
                    )
            anchor_slot = st.empty()
            anchor_slot.markdown('<div class="orca-scroll-anchor"></div>', unsafe_allow_html=True)

        _scroll_orca_chat_to_bottom(f"render-{len(st.session_state.chat_history)}", force=False)

        col_p1, col_p2, col_p3 = st.columns(3)
        quick_msg = None
        with col_p1:
            if st.button("Why shutdown", width="stretch"):
                quick_msg = "Why do you recommend shutting down intake valve B?"
        with col_p2:
            if st.button("Built hardware", width="stretch"):
                quick_msg = "What hardware do you currently have built right now?"
        with col_p3:
            if st.button("Roadmap", width="stretch"):
                quick_msg = "What features are on your future roadmap?"

        user_prompt = st.chat_input("Ask Orca")

        active_input = user_prompt or quick_msg
        if active_input:
            current_reading, current_assessment, current_detection = _get_live_context()
            prior_history = list(st.session_state.chat_history)
            st.session_state.chat_history.append({"role": "user", "content": active_input})
            with msg_stream:
                anchor_slot.empty()
                st.markdown(
                    f'<div class="chat-bubble-user"><span class="chat-sender">Operator</span>{format_safe_html(active_input)}</div>',
                    unsafe_allow_html=True,
                )
                live_reply_slot = st.empty()
                live_reply_slot.markdown(
                    '<div class="chat-bubble-agent"><span class="chat-sender">Orca</span>'
                    '<span class="orca-typing" role="status" aria-label="Orca is typing">'
                    '<span class="orca-typing-dot"></span>'
                    '<span class="orca-typing-dot"></span>'
                    '<span class="orca-typing-dot"></span>'
                    '<span style="font-size:0.8125rem; color:#aeb5c2;">Typing…</span>'
                    '</span></div>',
                    unsafe_allow_html=True,
                )
                st.markdown('<div class="orca-scroll-anchor"></div>', unsafe_allow_html=True)
                _scroll_orca_chat_to_bottom(f"user-{len(st.session_state.chat_history)}-{time.time()}", force=True)

                typing_start_ts = time.time()
                try:
                    agent_reply = chat_with_orca(
                        user_message=active_input,
                        reading=current_reading,
                        assessment=current_assessment,
                        vision_result=current_detection,
                        history=prior_history,
                    )
                except Exception:
                    agent_reply = (
                        f"Offline telemetry status: {getattr(current_assessment, 'threat_level', 'NO DATA')} "
                        f"(Risk score {getattr(current_assessment, 'risk_score', 0.0)}/100)."
                    )
                agent_reply_clean = re.sub(r"^\[Orca Tactical Co-Pilot[^\]]*\]\s*", "", agent_reply).strip()

                # Hold the typing indicator briefly so quick-prompts (e.g. Why shutdown) feel natural instead of flashing
                min_typing_sec = 0.65
                rem_typing = min_typing_sec - (time.time() - typing_start_ts)
                if rem_typing > 0:
                    time.sleep(rem_typing)

                tokens = re.findall(r"\S+\s*", agent_reply_clean)
                if tokens:
                    step = max(2, len(tokens) // 12)
                    for idx in range(step, len(tokens) + step, step):
                        partial = "".join(tokens[:idx])
                        live_reply_slot.markdown(
                            f'<div class="chat-bubble-agent"><span class="chat-sender">Orca</span>{format_safe_html(partial)}</div>',
                            unsafe_allow_html=True,
                        )
                        if idx < len(tokens):
                            time.sleep(0.03)
                else:
                    live_reply_slot.markdown(
                        f'<div class="chat-bubble-agent"><span class="chat-sender">Orca</span>{format_safe_html(agent_reply_clean)}</div>',
                        unsafe_allow_html=True,
                    )

                _scroll_orca_chat_to_bottom(f"agent-{len(st.session_state.chat_history)}-{time.time()}", force=True)

            st.session_state.chat_history.append({"role": "assistant", "content": agent_reply_clean})


def _mount_background_particles():
    """
    Mounts a single subtle drifting subsea particle canvas behind the Liquid Glass
    interface (matching https://vanta-pl58p7.freebuff.site/), respecting
    prefers-reduced-motion and avoiding duplicate loops across Streamlit reruns.
    """
    st.html(
        """
        <script>
        (() => {
            const host = document.querySelector('[data-testid="stApp"]') || document.body;
            if (!host || document.getElementById('vanta-particles-bg')) return;

            const canvas = document.createElement('canvas');
            canvas.id = 'vanta-particles-bg';
            canvas.setAttribute('aria-hidden', 'true');
            Object.assign(canvas.style, {
                position: 'fixed',
                top: '0',
                left: '0',
                width: '100vw',
                height: '100vh',
                pointerEvents: 'none',
                zIndex: '0',
                opacity: '0.85',
            });
            host.insertBefore(canvas, host.firstChild);

            const ctx = canvas.getContext('2d');
            if (!ctx) return;

            const reduceMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
            let width = 0;
            let height = 0;
            const COUNT = 84;
            const particles = [];

            function resize() {
                const dpr = Math.min(window.devicePixelRatio || 1, 2);
                width = window.innerWidth;
                height = window.innerHeight;
                canvas.width = Math.floor(width * dpr);
                canvas.height = Math.floor(height * dpr);
                ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
            }

            function seedParticles() {
                particles.length = 0;
                for (let i = 0; i < COUNT; i++) {
                    const isCyanTint = (i % 5 === 0);
                    particles.push({
                        x: Math.random() * width,
                        y: Math.random() * height,
                        r: 0.7 + Math.random() * 1.35,
                        vy: -(0.08 + Math.random() * 0.24),
                        vx: (Math.random() - 0.5) * 0.12,
                        phase: Math.random() * Math.PI * 2,
                        alpha: 0.16 + Math.random() * 0.42,
                        tint: isCyanTint ? '125, 211, 252' : '244, 246, 248',
                    });
                }
            }

            function drawFrame(t) {
                ctx.clearRect(0, 0, width, height);
                for (let i = 0; i < particles.length; i++) {
                    const p = particles[i];
                    if (!reduceMotion) {
                        p.y += p.vy;
                        p.x += p.vx + Math.sin(t * 0.00045 + p.phase) * 0.06;
                        if (p.y < -6) {
                            p.y = height + 6;
                            p.x = Math.random() * width;
                        }
                        if (p.x < -6) p.x = width + 6;
                        if (p.x > width + 6) p.x = -6;
                    }
                    ctx.beginPath();
                    ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
                    ctx.fillStyle = `rgba(${p.tint}, ${p.alpha})`;
                    ctx.fill();
                }
                if (!reduceMotion) {
                    requestAnimationFrame(drawFrame);
                }
            }

            resize();
            seedParticles();
            window.addEventListener('resize', () => {
                resize();
                if (reduceMotion) drawFrame(0);
            }, { passive: true });
            requestAnimationFrame(drawFrame);
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


_mount_background_particles()
render_live_monitoring_dashboard()

st.divider()
render_orca_chat_interface()
