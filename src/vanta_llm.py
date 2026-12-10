"""
Project VANTA - Orca LLM Tactical Agent (Powered by Gemini)
===========================================================
What this module does:
1. Connects to Google Gemini API via lightweight standard library HTTP requests (urllib.request).
2. Uses NO hard-coded API keys (Fix 2): reads from environment variable GEMINI_API_KEY or .streamlit/secrets.toml.
3. Strictly operates in offline mode if no API key is provided or internet is disconnected.
4. Enforces a 5-second network timeout so the Streamlit dashboard never freezes or hangs.
5. Never sends camera images or video to the API, only computed numbers (temperature °C, relative turbidity, TDS, pH, optical coverage %).
6. Embodies an honest knowledge base strictly divided into:
   - "BUILT NOW": Classic ESP32, DS18B20 waterproof temperature probe on GPIO 4 (OneWire + 4.7k pull-up),
     DFRobot turbidity on GPIO 34 (1.0x direct analog input),
     Gravity TDS on GPIO 35 (with live DS18B20 temperature compensation), analog pH sensor on GPIO 32 (with GPIO 27 TDS isolation switch), built-in 12-bit ADC1 (no external ADC chip),
     laptop webcam, OpenCV ROI & CIELAB color detector, Streamlit dashboard, timestamped decision log.
   - "ROADMAP, NOT BUILT": AUV hull, ESP32-S3, DVL navigation, sonar, docking station, solar harvesting, oceanographic PSU salinity sensor, external ADS1115 ADC.
7. Orca must never claim pH detects oil: oil is non-polar and does not dissociate hydrogen ions. pH detects acids, bases, and chemical discharges.
8. Generates an AI summary for a card titled "AI summary (may contain errors)" that CANNOT alter Python-computed scores.
9. Credits Team VANTA accurately for Tatweer Hackathon Al Dhafra (Ihsaan Niyas as Team Leader & Founder, Muhammed Fadil vs as Co-Founder & Lead Software Developer, Aban Nizar as Co-Founder & Hardware Testing, Advaith Ashok as Co-Founder & Systems/Validation).

Why we need it:
Provides an interactive AI co-pilot without hallucinating unbuilt hardware or overriding deterministic Python safety metrics.
"""

import os
import re
import json
import math
import time
import threading
import urllib.request
import urllib.error
from typing import List, Dict, Any, Optional, Tuple

# Config list of active Gemini models to try in order
CANDIDATE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
]

# Track discovered active model and probe cooldown cleanly under thread lock
_LLM_STATE_LOCK = threading.Lock()
_ACTIVE_MODEL: Optional[str] = None
_MODEL_PROBED: bool = False
_PROBE_COOLDOWN_UNTIL: float = 0.0
_LAST_LLM_STATUS: str = "Not probed yet"

_AI_CREATOR_PHRASES = (
    "who made u", "who made you", "who created you", "who built you",
    "who programmed you", "who coded you", "who developed you",
    "who made the ai", "who created the ai", "who built the ai", "who developed the ai",
    "who made orca", "who created orca", "who built orca", "who coded orca",
    "who wrote the code", "who coded the software", "who made the software",
)

_TEAM_QUERY_PHRASES = (
    "who made", "who created", "who built", "who conceived", "who designed",
    "who developed", "who engineered", "who coded", "who programmed",
    "who founded", "founder", "main idea", "whose idea", "who thought of",
    "lead software", "lead developer",
    "who is fadil", "who is fadil vs", "who is muhammed fadil", "who is muhammed fadil vs",
    "who is ihsaan", "who is ihsaan niyas",
    "who is abaan", "who is aban", "who is aban nizar",
    "who is advaith", "who is advaith ashok",
    "who wrote", "team roles", "team members", "team roster", "team leader", "team vanta",
    "who is team", "who is on team", "who are you built by",
    "creators", "makers", "authors", "your team", "the team",
    "individual contributions",
)


def _is_ai_creator_query(msg_lower: str) -> bool:
    """Checks if the user specifically asks who made Orca AI / the software."""
    return any(q in msg_lower for q in _AI_CREATOR_PHRASES)


def _is_team_attribution_query(msg_lower: str) -> bool:
    """Checks if a prompt asks who created Project VANTA or about its team members."""
    return any(q in msg_lower for q in _TEAM_QUERY_PHRASES)


def get_llm_connection_status() -> str:
    """Returns cached cloud Gemini connection state without making blocking calls."""
    key = get_gemini_api_key()
    if not key:
        return "Offline Mode (No API key configured)"
    with _LLM_STATE_LOCK:
        active_model = _ACTIVE_MODEL
        model_probed = _MODEL_PROBED
        last_status = _LAST_LLM_STATUS
    if active_model:
        return f"Cloud Active ({active_model})"
    if model_probed:
        return last_status
    return "API Key Ready (Probing on first prompt)"


def _parse_key_from_toml(file_path: str) -> Optional[str]:
    """
    What it does: Parses a TOML file looking for GEMINI_API_KEY.
    Why we need it: Allows reading keys from project-root or src .streamlit/secrets.toml without leaking secrets.
    """
    if not os.path.exists(file_path):
        return None
    try:
        try:
            import tomllib
            with open(file_path, "rb") as f:
                data = tomllib.load(f)
                val = data.get("GEMINI_API_KEY")
                if val:
                    return str(val).strip()
        except ImportError:
            pass

        # Fallback line parsing
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if line.startswith("#"):
                    continue
                if "GEMINI_API_KEY" in line and "=" in line:
                    parts = line.split("=", 1)
                    if parts[0].strip() == "GEMINI_API_KEY":
                        val = parts[1].strip().strip('"').strip("'")
                        if val:
                            return val
    except Exception:
        pass
    return None


def get_gemini_api_key_details() -> Tuple[Optional[str], str]:
    """
    What it does: Discovers the Gemini API key by checking in order:
                  1. Environment variable (GEMINI_API_KEY)
                  2. Project-root .streamlit/secrets.toml
                  3. src/.streamlit/secrets.toml
                  Returns a tuple of (api_key, source_name).
    Why we need it: Provides clear auditability of which configuration source was used
                    while NEVER printing or exposing the secret key itself.
    """
    # 1. Check environment variable
    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key, "environment variable (GEMINI_API_KEY)"

    # 2. Check project-root .streamlit/secrets.toml
    root_secrets = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".streamlit", "secrets.toml"))
    root_key = _parse_key_from_toml(root_secrets)
    if root_key:
        return root_key, "project-root .streamlit/secrets.toml"

    # 3. Check src/.streamlit/secrets.toml
    src_secrets = os.path.abspath(os.path.join(os.path.dirname(__file__), ".streamlit", "secrets.toml"))
    src_key = _parse_key_from_toml(src_secrets)
    if src_key:
        return src_key, "src/.streamlit/secrets.toml"

    # 4. Streamlit secrets fallback if running inside Streamlit
    try:
        import streamlit as st
        if hasattr(st, "secrets") and "GEMINI_API_KEY" in st.secrets:
            s_key = str(st.secrets["GEMINI_API_KEY"]).strip()
            if s_key:
                return s_key, "streamlit runtime secrets"
    except Exception:
        pass

    return None, "None (Orca running in offline mode)"


def get_gemini_api_key() -> Optional[str]:
    """
    What it does: Returns the resolved Gemini API key, or None if not configured.
    Why we need it: Used for authenticating network calls to the Gemini API.
    """
    key, _ = get_gemini_api_key_details()
    return key


def get_gemini_key_source() -> str:
    """
    What it does: Returns the human-readable description of which source was used to load the key.
    Why we need it: Displays the configuration source in the UI and logs WITHOUT ever showing the secret key.
    """
    _, source = get_gemini_api_key_details()
    return source

# ==============================================================================
# HONEST PROJECT VANTA KNOWLEDGE BASE (BUILT NOW vs. ROADMAP)
# ==============================================================================
VANTA_KNOWLEDGE_BASE = """
PROJECT IDENTITY:
- Name: Project VANTA (Visual & Oceanographic Anomaly Detection for Municipal Water Protection).
- Competition: Tatweer Hackathon — Edition 2: Al Dhafra (Track 1: Environment — Protecting Al Dhafra's water and nature).
- Team Name: VANTA (4 Registered Competition Members):
  1. Ihsaan Niyas (Team Leader) — Founder & Main Idea Architect (originated the Project VANTA concept, coastal desalination intake protection challenge, and mission goals).
  2. Muhammed Fadil vs — Co-Founder & Lead Software Developer (directed AI-assisted software architecture, calibration pipeline, ESP32-Python serial integration, OpenCV/ML debugging, and system verification).
  3. Aban Nizar — Co-Founder, Hardware & Sensor Testing (assembled benchtop testing rig, conducted water-tank contamination trials, verified probe safety and readings).
  4. Advaith Ashok — Co-Founder, Systems, Docs & Validation (systems integration support, governance validation, documentation, and user-testing coordination).
- Development Disclosure: Software was built with AI coding tools (Antigravity / Gemini) and architected, reviewed, debugged, calibrated, and physically tested on hardware by the team.
- AI Tactical Agent Name: Orca.
- Core Mission: Early warning coastal water-quality monitoring to protect Al Dhafra seawater desalination intake pipes (e.g., coastal intake operators in Al Dhafra such as Al Mirfa / Shuweihat).
- Testing Reality: Tested on a benchtop laboratory water tank using real ESP32 probes, clean water baselines, food coloring/dyes, clay suspensions, and salt/acid/base trials. It has NOT been deployed in the open ocean and does NOT claim real sea data or real crude oil testing.

WHAT IS ACTUALLY BUILT NOW (PHYSICAL HARDWARE & SOFTWARE):
- Microcontroller: Classic ESP32 DevKit (ESP-WROOM-32 with CP2102 USB, micro-USB). Arduino IDE target: 'ESP32 Dev Module'. NOT an ESP32-S3.
- Analog Conversion: Built-in 12-bit ADC1 on ESP32 (0-4095 levels, 0-3.3V reference). No external ADC chip (ADS1115 is NOT used).
- Temperature Sensor (Active): DS18B20 waterproof digital OneWire probe on ESP32 GPIO 4 (with external 4.7k ohm pull-up resistor to 3.3V, 10-bit resolution, rejects -127°C/85°C glitches). Tracks thermal discharge plumes and provides live ~2%/°C temperature compensation for TDS readings.
- Turbidity Sensor: DFRobot Gravity analog turbidity sensor on ESP32 GPIO 34 (ADC1_CH6, TURB_DIVIDER_RATIO 1.0 direct input). Scaled to a Relative Turbidity Index (0 to 100, labeled 'relative', NOT NTU).
- TDS Sensor: Gravity analog TDS sensor on ESP32 GPIO 35 (ADC1_CH7; powered from GPIO 27 VCC switch, 0-2.3V). Temperature-compensated via live DS18B20 reading (falling back to 25°C only if temp probe faults) and converted to approximate ppm. Shows OUT OF RANGE if above 1000 ppm.
- pH Sensor: Analog pH probe module on ESP32 GPIO 32 (ADC1_CH4). Two-point calibrated (buffer 7.00/6.86 and 4.01/4.00) to approximate pH (0-14 scale). Firmware drives TDS VCC from GPIO 27 to switch TDS off while reading pH to eliminate galvanic interference. NOTE: pH detects acidic/alkaline chemical discharges; pH does NOT detect oil (oil is non-polar and does not dissociate hydrogen ions).
- Visual Optical Sensor: Standard laptop webcam over USB or uploaded water photos.
- Computer Vision: OpenCV tank ROI crop with CIELAB color difference (Delta E) versus stored clean reference frame, plus secondary HSV masks.
- Machine Learning: Unsupervised 4D Isolation Forest anomaly model trained on clean-water tank baseline readings [temp_c, relative turbidity, TDS, approximate pH]. Disabled if fewer than 200 samples exist.
- User Interface: Streamlit dashboard running on real hardware telemetry (`LIVE (ESP32)`) or explicit `Demo mode`, visible feature weights table (Turbidity 25, TDS 20, pH 15, Temperature 15, Optical 15, ML 10 = 100 pts), calibration tools, and clean-water baseline capture.
- Ethical Governance: "The Last Human Decision" — software has no connection to any valve or actuator. Operators must manually review and click [APPROVE SHUTDOWN] or [REJECT: FALSE ALARM]. Timestamped audit log records every action.

WHAT IS ROADMAP ONLY (PLANNED, NOT BUILT IN CURRENT RIG):
- Autonomous Underwater Vehicle (AUV) submersible hull (Kronos submarine manta-ray silhouette) -> PLANNED, NOT BUILT.
- ESP32-S3 onboard flight controller & external 16-bit ADS1115 ADC -> PLANNED, NOT BUILT.
- Acoustic Doppler Velocity Log (DVL) navigation -> PLANNED, NOT BUILT.
- Obstacle avoidance Sonar -> PLANNED, NOT BUILT.
- Offshore floating docking cage and recharge station -> PLANNED, NOT BUILT.
- Surface solar panels and wind generator -> PLANNED, NOT BUILT.
- Dedicated oceanographic PSU salinity sensor -> PLANNED, NOT BUILT (TDS proxy used instead).
"""


def call_gemini(
    prompt: str,
    system_instruction: str = "",
    api_key: Optional[str] = None,
    history: Optional[List[Dict[str, str]]] = None,
) -> Optional[str]:
    """
    What it does: Sends a text query (with optional multi-turn chat history) and system instruction
                  directly to the best active Gemini model in a single network pass, failing over
                  automatically across CANDIDATE_MODELS if a model returns 404 or 503.
    Why we need it: Keeps startup and Orca replies fast without blocking Streamlit, while cleanly
                    falling back offline if credits are depleted (402), unauthorized, or unreachable.
    """
    global _ACTIVE_MODEL, _MODEL_PROBED, _PROBE_COOLDOWN_UNTIL, _LAST_LLM_STATUS
    resolved_key = api_key if api_key else get_gemini_api_key()
    if not resolved_key:
        with _LLM_STATE_LOCK:
            _LAST_LLM_STATUS = "Offline Mode (No API key)"
        return None

    with _LLM_STATE_LOCK:
        active_model_snapshot = _ACTIVE_MODEL
        if _MODEL_PROBED and not active_model_snapshot and time.time() < _PROBE_COOLDOWN_UNTIL:
            return None

    models_to_try = []
    if active_model_snapshot:
        models_to_try.append(active_model_snapshot)
    for m in CANDIDATE_MODELS:
        if m not in models_to_try:
            models_to_try.append(m)

    contents: List[Dict[str, Any]] = []
    if history:
        for turn in history[-6:]:
            role = "model" if turn.get("role") == "assistant" else "user"
            txt = str(turn.get("content", "")).strip()
            if not txt:
                continue
            # Gemini generateContent requires conversation history to start with a "user" turn
            if not contents and role != "user":
                continue
            if contents and contents[-1]["role"] == role:
                contents[-1]["parts"][0]["text"] += "\n" + txt[:600]
            else:
                contents.append({"role": role, "parts": [{"text": txt[:1200]}]})
    if contents and contents[-1]["role"] == "user":
        contents[-1]["parts"][0]["text"] += "\n\n" + prompt
    else:
        contents.append({"role": "user", "parts": [{"text": prompt}]})

    payload: Dict[str, Any] = {
        "contents": contents,
        "generationConfig": {
            "temperature": 0.4,
            "maxOutputTokens": 4096,
        },
    }
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
    data_bytes = json.dumps(payload).encode("utf-8")

    for model_name in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
        req = urllib.request.Request(
            url,
            data=data_bytes,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": resolved_key,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                if resp.getcode() != 200:
                    continue
                data = json.loads(resp.read().decode("utf-8"))
                candidates = data.get("candidates", [])
                if candidates:
                    if candidates[0].get("finishReason") == "SAFETY":
                        return None
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts:
                        visible_parts = [
                            p.get("text", "")
                            for p in parts
                            if not p.get("thought", False) and p.get("text")
                        ]
                        text = "".join(visible_parts).strip()
                        if text:
                            with _LLM_STATE_LOCK:
                                _ACTIVE_MODEL = model_name
                                _MODEL_PROBED = True
                                _PROBE_COOLDOWN_UNTIL = 0.0
                                _LAST_LLM_STATUS = f"Cloud Active ({model_name})"
                            return text
        except urllib.error.HTTPError as e:
            if e.code == 402:
                with _LLM_STATE_LOCK:
                    _ACTIVE_MODEL = None
                    _LAST_LLM_STATUS = "Offline Fallback (Gemini API credits depleted - HTTP 402)"
                    _PROBE_COOLDOWN_UNTIL = time.time() + 60.0
                    _MODEL_PROBED = True
                return None
            if e.code in (401, 403):
                with _LLM_STATE_LOCK:
                    _ACTIVE_MODEL = None
                    _LAST_LLM_STATUS = f"Offline Fallback (API key rejected - HTTP {e.code})"
                    _PROBE_COOLDOWN_UNTIL = time.time() + 60.0
                    _MODEL_PROBED = True
                return None
            if e.code in (400, 404, 503):
                with _LLM_STATE_LOCK:
                    if _ACTIVE_MODEL == model_name:
                        _ACTIVE_MODEL = None
                    _LAST_LLM_STATUS = f"Failover from {model_name} (HTTP {e.code})"
                continue
            if e.code == 429:
                with _LLM_STATE_LOCK:
                    if _ACTIVE_MODEL == model_name:
                        _ACTIVE_MODEL = None
                    _LAST_LLM_STATUS = f"Offline Fallback (Rate limited - HTTP 429 on {model_name})"
                continue
        except urllib.error.URLError:
            with _LLM_STATE_LOCK:
                _ACTIVE_MODEL = None
                _LAST_LLM_STATUS = "Offline Fallback (No internet / host unreachable)"
                _PROBE_COOLDOWN_UNTIL = time.time() + 15.0
                _MODEL_PROBED = True
            return None
        except Exception as e:
            with _LLM_STATE_LOCK:
                if _ACTIVE_MODEL == model_name:
                    _ACTIVE_MODEL = None
                _LAST_LLM_STATUS = f"Offline Fallback ({type(e).__name__})"
            continue

    with _LLM_STATE_LOCK:
        _MODEL_PROBED = True
        _PROBE_COOLDOWN_UNTIL = time.time() + 15.0
    return None


def build_system_context(reading: Any, assessment: Any, vision_result: Any) -> str:
    """
    What it does: Constructs system instructions for Gemini with live numeric telemetry
                  and strict honest reporting guidelines for the 4 active sensors + vision.
    Why we need it: Ensures the LLM uses verified telemetry across Temp, Turbidity, TDS, pH & Vision,
                    never claims pH detects oil, and never hallucinates unbuilt AUV hardware.
    """
    def _flt(obj: Any, attr: str, default: float) -> float:
        raw = getattr(obj, attr, default)
        try:
            v = float(raw) if raw is not None else default
            return v if math.isfinite(v) else default
        except (TypeError, ValueError):
            return default

    temp_c = _flt(reading, "temp_c", 25.0)
    turb_rel = _flt(reading, "turbidity_relative", 0.0)
    tds_ppm = _flt(reading, "tds_ppm", 100.0)
    tds_status = str(getattr(reading, "tds_status", "approximate ppm")).replace("\n", " ")[:60]
    ph_val = _flt(reading, "ph_val", 7.00)
    ph_status = str(getattr(reading, "ph_status", "approximate pH")).replace("\n", " ")[:60]
    mode = str(getattr(reading, "mode", "LIVE (ESP32)")).replace("\n", " ")[:30]

    is_connected = bool(getattr(reading, "is_connected", True))
    ok_temp = int(bool(getattr(reading, "ok_temp", 1)))
    ok_turb = int(bool(getattr(reading, "ok_turb", 1)))
    ok_tds = int(bool(getattr(reading, "ok_tds", 1)))
    ok_ph = int(bool(getattr(reading, "ok_ph", 1)))

    def _probe_state(ok_flag: int) -> str:
        if not is_connected:
            return "OFFLINE"
        return "HEALTHY" if ok_flag else "FAULT"

    risk_score = _flt(assessment, "risk_score", 0.0)
    threat_level = str(getattr(assessment, "threat_level", "NOMINAL")).replace("\n", " ")[:30]
    rec_action = str(getattr(assessment, "recommended_action", "Continue surveillance.")).replace("\n", " ")[:200]
    ml_status = str(getattr(assessment, "ml_status", "Disabled")).replace("\n", " ")[:80]
    reasons_list = getattr(assessment, "reasons", []) or []
    reasons_summary = " | ".join(str(r).replace("\n", " ")[:140] for r in reasons_list[:6]) or "All active sensors nominal"

    optical_cov = _flt(vision_result, "coverage_pct", 0.0)
    if hasattr(vision_result, "oil_coverage_pct"):
        optical_cov = max(optical_cov, _flt(vision_result, "oil_coverage_pct", 0.0))
    threats_list = getattr(vision_result, "threats", []) or []
    optical_threats_txt = ", ".join(str(t).replace("\n", " ")[:80] for t in threats_list) or "None"

    return f"""You are Orca, the AI Tactical Co-pilot for Project VANTA.

STRICT OPERATIONAL RULES:
1. FULL PROJECT SCOPE (DEEP & BROAD): You are a knowledgeable, helpful AI tactical co-pilot and engineering advisor for Project VANTA. Answer ANY question related to Project VANTA—including live telemetry, status updates, sensor physics, electronics/wiring, ESP32/OpenCV/ML architecture, component procurement and budgets (e.g., cheapest DVL, sonar, salinity probes, ADS1115), scaling from benchtop to municipal desalination plants, RO membrane protection, marine biology/oceanography, deployment challenges, and ethics.
2. NATURAL CONVERSATIONAL CHECK-INS: Respond warmly and concisely to casual operator greetings or check-ins (e.g., "how are you", "hello", "status update", "current status", "sitrep") by confirming you are online and giving a quick live telemetry & risk score summary.
3. HONEST BUILT NOW vs. ROADMAP DISTINCTION: Always be truthful about what is physically built now (Classic ESP32 DevKit, 4 submerged probes: DS18B20 Temperature GPIO 4, Turbidity GPIO 34, TDS GPIO 35 with GPIO 27 isolation, pH GPIO 32; built-in 12-bit ADC1; USB/uploaded optical inspection) versus what is planned on the roadmap (AUV hull, DVL, sonar, docking station, PSU salinity sensor, ADS1115). Never claim unbuilt roadmap items are currently active or claim real ocean/crude oil testing—HOWEVER, always directly answer engineering, budgeting, or integration questions about how to build or buy those items.
4. SCIENTIFIC ACCURACY & PREMISE CORRECTION: Never claim pH detects oil (oil is non-polar and does not dissociate H+ ions; oil is detected by turbidity drop and OpenCV optical inspection, while pH detects acids/bases, and DS18B20 tracks thermal plumes + compensates TDS). If a question contains a mistaken premise (e.g., "5 physical probes", "pH detects oil", "AI closes valves automatically"), briefly clarify what is right vs. wrong and then answer the question thoroughly.
5. TEAM & AI ATTRIBUTION:
   - If asked specifically "who made you", "who made u", or "who made the AI / Orca / software", explicitly specify **Muhammed Fadil vs** (Co-Founder & Lead Software Developer of Team VANTA), noting he architected and directed the software and AI pipeline with AI coding tools, as part of Team VANTA (led by **Ihsaan Niyas**, alongside **Advaith Ashok** and **Aban Nizar**).
   - If asked who founded or created Project VANTA as a whole, credit **Ihsaan Niyas** (Team Leader & Founder), **Advaith Ashok** (Co-Founder, Systems & Validation), **Aban Nizar** (Co-Founder, Hardware & Sensor Testing), and **Muhammed Fadil vs** (Co-Founder & Lead Software Developer).
6. ADAPTIVE LENGTH & DIRECTNESS: Always answer the user's specific question directly first (e.g., component choices, pricing, physics, team members, general questions)—NEVER reply with a generic telemetry status dump unless they asked for status/readings. Keep casual check-ins to 2–3 sentences and engineering/procurement answers to 3–6 concise bullet points.
7. HELPFUL DOMAIN BOUNDARY: Answer all conversational questions, general water/desalination/engineering questions, and Project VANTA topics helpfully. Only politely pivot back if someone asks unrelated trivia (such as celebrities or sports scores).
8. NO SCORE ALTERATION: You cannot change the Python-computed Risk Score (Turbidity 25, TDS 20, pH 15, Temperature 15, Optical 15, 4D ML 10 = 100 pts) or valve advisories. Only mention "The Last Human Decision" or valve detachment when relevant to safety, ethics, valves, or shutdown authority.

PROJECT KNOWLEDGE:
{VANTA_KNOWLEDGE_BASE}

CURRENT BENCH TELEMETRY (NUMERIC ONLY):
- Mode: {mode} | ESP32 Serial Link: {"CONNECTED" if is_connected else "OFFLINE / DISCONNECTED (>3s)"}
- Probe Health Flags: ok_temp={ok_temp}, ok_turb={ok_turb}, ok_tds={ok_tds}, ok_ph={ok_ph}
- Water Temperature: {temp_c:.2f} °C [{_probe_state(ok_temp)}] (DS18B20 OneWire on GPIO 4, active thermal watch & +2%/°C TDS compensation)
- Relative Turbidity: {turb_rel}% [{_probe_state(ok_turb)}] (DFRobot analog on GPIO 34, labeled 'relative', NOT NTU)
- Approximate TDS: {tds_ppm} ppm [{_probe_state(ok_tds)} · {tds_status}] (Gravity analog on GPIO 35, compensated via live temp when healthy)
- Approximate pH: {ph_val:.2f} [{_probe_state(ok_ph)} · {ph_status}] (analog probe on GPIO 32, two-point calibrated, 0-14 range)
- OpenCV Visual Coverage: {optical_cov:.1f}% ROI coverage (laptop webcam)
- OpenCV Optical Threats: {optical_threats_txt}
- Isolation Forest ML Model: {ml_status}
- Python Deterministic Risk Score: {risk_score} / 100
- Python Threat Level: {threat_level}
- Python Scoring Reasons: {reasons_summary}
- Python Recommended Advisory: "{rec_action}"
"""


def get_ai_summary(reading: Any, assessment: Any, vision_result: Any) -> str:
    """
    What it does: Requests a concise natural-language commentary from Gemini to display
                  in the UI card titled 'AI summary (may contain errors)'.
    Why we need it: Gives operators quick conversational insights without letting the LLM
                    control safety-critical thresholds.
    """
    key, _ = get_gemini_api_key_details()
    if not key:
        return (
            f"Orca Tactical Summary: Water condition status is {getattr(assessment, 'threat_level', 'NOMINAL')} "
            f"(Risk Score: {getattr(assessment, 'risk_score', 0.0)}/100). "
            f"Advisory: {getattr(assessment, 'recommended_action', 'Continue surveillance.')}"
        )

    sys_context = build_system_context(reading, assessment, vision_result)
    prompt = (
        "Generate a brief 2-sentence tactical summary of the current benchtop water conditions. "
        "Cite numeric values for healthy probes, and explicitly note any OFFLINE or FAULT probes instead of quoting 0.0."
    )

    response = call_gemini(prompt, system_instruction=sys_context, api_key=key)
    if not response:
        return (
            f"Orca Tactical Summary: Water condition status is {getattr(assessment, 'threat_level', 'NOMINAL')} "
            f"(Risk Score: {getattr(assessment, 'risk_score', 0.0)}/100). "
            f"Advisory: {getattr(assessment, 'recommended_action', 'Continue surveillance.')}"
        )

    return response


def _get_built_in_offline_answer(user_message: str, reading: Any, assessment: Any, vision_result: Any) -> str:
    """
    What it does: Provides verified, truthful offline answers to standard questions when no Gemini API key
                  is present or when internet connectivity is unavailable.
    Why we need it: Prevents dashboard freezes or silence, giving students and judges accurate answers
                    grounded strictly in what is built now vs future roadmap.
    """
    msg_lower = user_message.lower().strip()

    def _num(obj: Any, attr: str, default: float) -> float:
        raw = getattr(obj, attr, default)
        try:
            v = float(raw) if raw is not None else default
            return v if math.isfinite(v) else default
        except (TypeError, ValueError):
            return default

    temp_val = _num(reading, "temp_c", 25.0)
    turb_val = _num(reading, "turbidity_relative", 0.0)
    tds_val = _num(reading, "tds_ppm", 0.0)
    tds_stat = getattr(reading, "tds_status", "approximate ppm") or "approximate ppm"
    ph_val = _num(reading, "ph_val", 7.00)
    ph_stat = getattr(reading, "ph_status", "approximate pH") or "approximate pH"
    r_score = _num(assessment, "risk_score", 0.0)
    t_level = getattr(assessment, "threat_level", "NOMINAL")
    p_threat = getattr(assessment, "primary_threat", "Nominal")
    rec_action = getattr(assessment, "recommended_action", "Continue surveillance.")
    mode = getattr(reading, "mode", "LIVE (ESP32)")
    is_connected = bool(getattr(reading, "is_connected", False))

    # 1. AI Creator vs Team & Project Creator questions
    if _is_ai_creator_query(msg_lower):
        return (
            "I (Orca AI and the Project VANTA software) was built by **Muhammed Fadil vs** (Co-Founder & Lead Software Developer of **Team VANTA**).\n\n"
            "Muhammed Fadil directed AI coding tools (Antigravity / Gemini), designed the calibration and sensor-fusion pipeline, integrated ESP32 telemetry with OpenCV vision and Isolation Forest ML, and verified fault safety—within Team VANTA led by **Ihsaan Niyas** (Founder), alongside **Advaith Ashok** (Systems & Validation) and **Aban Nizar** (Hardware Testing)."
        )

    if _is_team_attribution_query(msg_lower):
        return (
            "Project VANTA is built by **Team VANTA** for **Tatweer Hackathon — Edition 2: Al Dhafra (Track 1: Environment)**:\n"
            "• **Ihsaan Niyas (Team Leader)** — Founder & Main Idea Architect (originated the core Project VANTA concept, coastal desalination protection problem, and vision)\n"
            "• **Advaith Ashok** — Co-Founder, Systems & Validation (systems integration support, governance validation, documentation, and real-user testing)\n"
            "• **Aban Nizar** — Co-Founder, Hardware & Sensor Testing (benchtop ESP32 rig assembly, probe safety, and physical tank contamination trials)\n"
            "• **Muhammed Fadil vs** — Co-Founder & Lead Software Developer (directed AI-assisted software architecture, calibration pipeline, ESP32-Python serial link, and testing)\n\n"
            "We openly used AI coding tools (Antigravity / Gemini) as engineering copilots while our team directed, calibrated, debugged, and physically tested the full rig."
        )

    # 2. Premise Corrections: "5 physical sensors" / "3 sensors" / "how many probes"
    if any(q in msg_lower for q in ["5 physical", "five physical", "5 sensors", "five sensors", "5 probes", "five probes", "3 physical", "three physical", "3 sensors", "three sensors", "3 probes", "three probes", "how many sensors", "how many probes"]):
        return (
            "Project VANTA uses **4 physical submerged sensors** plus **1 optical camera inspection stream**:\n"
            "• Physical ESP32 probes: Water Temperature (`DS18B20`, `GPIO 4`), Relative Turbidity (`GPIO 34`), TDS (`GPIO 35`), and Approximate pH (`GPIO 32`).\n"
            "• 5th Stream: Tank camera / uploaded water photo running OpenCV CIELAB ΔE color comparison.\n"
            "• Our 4D Isolation Forest ML model trains on `[temp_c, turb_rel, tds_ppm, ph_val]` once `200+` clean baseline samples are collected."
        )

    # 3. Premise Corrections: "pH detects oil"
    if "ph" in msg_lower and "oil" in msg_lower:
        return (
            "To clarify, a pH sensor cannot detect an oil spill. Crude oil and motor oil are non-polar hydrocarbons that do not dissociate hydrogen ions (H+), leaving water pH unchanged.\n\n"
            "Instead, VANTA detects oil via infrared beam attenuation in our Turbidity sensor and surface color/sheen shifts in our OpenCV CIELAB camera feed. The pH probe specifically flags acidic or alkaline industrial chemical spills."
        )

    # 4. Premise Corrections: "Salinity sensor" (unless asking procurement/cost)
    if "salinity" in msg_lower and not any(w in msg_lower for w in ["cheap", "buy", "cost", "price", "budget", "affordable", "which", "best"]):
        return (
            "To clarify, a dedicated oceanographic salinity sensor is on our planned engineering roadmap and is not physically built in this prototype. Currently, dissolved minerals and salt ions are measured as Total Dissolved Solids (TDS in ppm) via the Gravity analog probe on GPIO 35."
        )

    # 5. Premise Corrections: "Automatic valve shutdown / AI actuator control"
    if any(q in msg_lower for q in ["automatic valve", "closes the valve", "actuator", "autonomous shutdown", "why no valve", "control valve"]):
        return (
            "To clarify, the AI does not close intake valves autonomously. Under our 'The Last Human Decision' protocol, VANTA has zero physical or electrical connection to mechanical actuators. Orca calculates objective risk scores and drafts advisories, but a certified human operator retains absolute authority to authorize valve diversion."
        )

    # 6. Procurement / Cost / Budget questions (BEFORE casual/tech matches so 'cheap camera' or 'cheap tds' hits directly)
    if any(k in msg_lower for k in ["cheap", "cheapest", "buy", "price", "cost", "budget", "how much", "affordable", "replace"]):
        if "tds" in msg_lower:
            return (
                "For affordable TDS sensing, Project VANTA uses the **DFRobot Gravity Analog TDS Sensor** (~$12–$18, 0–2.3V analog output, 0–1000 ppm range with waterproof probe), which pairs safely with the ESP32 3.3V ADC.\n\n"
                "For ultra-budget builds, generic TDS v1.0 modules cost ~$3–$6, while industrial inline probes cost $100+."
            )
        if any(w in msg_lower for w in ["turbid", "turbidity"]):
            return (
                "For affordable turbidity sensing, VANTA uses the **DFRobot Gravity Analog Turbidity Sensor** (~$10–$15, 5V optical transmittance with a 10k/20k divider scaling 4.5V down to 3.0V for the ESP32 ADC). It provides a relative index (0–100), unlike $300+ industrial nephelometers."
            )
        if "ph" in msg_lower:
            return (
                "Budget pH probes like the **PH-4502C** module with BNC electrode cost ~$10–$15, while the **DFRobot Gravity Analog pH V2 (SEN0161-V2)** costs ~$30–$40 with cleaner signal conditioning and 4.00/7.00 buffer calibration."
            )
        if any(w in msg_lower for w in ["temp", "ds18b20"]):
            return (
                "The **DS18B20** waterproof digital temperature probe (~$2–$4) is **active in the current VANTA rig**, wired to `GPIO 4` (OneWire with a `4.7k` ohm pull-up resistor to `3.3V`) to detect thermal discharges and compensate TDS conductivity (`+2%/°C`)."
            )
        if any(w in msg_lower for w in ["esp32", "microcontroller", "board"]):
            return (
                "A classic **ESP32 DevKit (`ESP-WROOM-32`)** costs ~$5–$8 and provides built-in 12-bit ADC1 channels plus USB UART telemetry—keeping the full VANTA benchtop node under $100."
            )
        if any(w in msg_lower for w in ["camera", "webcam", "opencv"]):
            return (
                "VANTA uses a standard USB/laptop webcam (~$0–$20 if external) paired with OpenCV CIELAB ΔE difference detection—avoiding expensive optical spectrometers ($1,000+) while still flagging surface sheen and dye plumes."
            )
        if any(w in msg_lower for w in ["dvl", "doppler"]):
            return (
                "For Doppler Velocity Log (DVL) procurement on our roadmap, the most compact commercial unit is the Water Linked DVL A50 (~$4,500–$5,500) vs. industrial Teledyne/Nortek units ($20,000+). For low-budget lab tests, teams prototype with optical flow sensors (e.g., PMW3901)."
            )
        if any(w in msg_lower for w in ["sonar", "acoustic"]):
            return (
                "For obstacle avoidance sonar on our roadmap, the most cost-effective maker choice is the Blue Robotics Ping Sonar (~$290 single-beam echosounder), while the Ping360 scanning sonar (~$2,400) provides 360-degree imaging."
            )
        if any(w in msg_lower for w in ["salinity", "conductivity", "ec"]):
            return (
                "For dedicated ocean salinity on our roadmap, a DFRobot Gravity EC kit costs ~$70 (K=1/K=10) or Atlas Scientific EZO-EC ~$200 to measure true marine conductivity/PSU rather than approximate TDS ppm."
            )
        if any(w in msg_lower for w in ["ads1115", "adc"]):
            return (
                "An external ADS1115 16-bit 4-channel I2C ADC module costs only ~$3–$5. Adding it on the roadmap eliminates ESP32 ADC non-linearity below 0.1V while maintaining single-board simplicity today."
            )
        return (
            "The complete Project VANTA benchtop node costs **under $100 total**: Classic ESP32 DevKit (~$7), DS18B20 Temperature (~$3), DFRobot Turbidity (~$12), Gravity TDS (~$15), Analog pH probe (~$15–$35), resistors/wiring (~$3), plus a standard webcam—protecting desalination RO membranes worth **$50,000–$250,000 per stage**."
        )

    # 7. Conversational Identity, Thanks & Greetings (strictly standalone/non-technical so 'Ok what are the pins' is never hijacked)
    if any(q in msg_lower for q in ["who are you", "what are you", "your name", "what can you do", "help me", "how can you help"]):
        return (
            f"I am **Orca**, the AI Tactical Co-Pilot for **Project VANTA** (led by Ihsaan Niyas, software led by Muhammed Fadil vs, with Advaith Ashok and Aban Nizar on Team VANTA).\n\n"
            f"Currently monitoring `{mode}` telemetry (Risk Score: **{r_score}/100**, Status: **{t_level}**). "
            "Ask me about sensor wiring/GPIO pins, thermal/chemical detection, risk score weights, water physics, OpenCV vision, 4D Isolation Forest ML, hardware pricing, or Team VANTA!"
        )

    if any(q in msg_lower for q in ["what does vanta stand for", "meaning of vanta", "why vanta", "what is vanta", "what is project vanta", "explain vanta"]):
        return (
            "**Project VANTA** stands for **Visual & Oceanographic Anomaly Detection** for municipal water protection.\n\n"
            "Conceived by Ihsaan Niyas and engineered with Advaith Ashok, Aban Nizar, and Muhammed Fadil vs, it combines 4 ESP32 water probes (Temperature, Turbidity, TDS, pH), OpenCV CIELAB surface vision, a 4D Isolation Forest ML model, and **The Last Human Decision**—so AI advises while humans keep 100% authority over intake valves."
        )

    if any(q in msg_lower for q in ["what time", "what is the time", "what date", "today's date"]):
        from datetime import datetime
        return f"Current local system timestamp is `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`."

    has_tech_word = any(t in msg_lower for t in [
        "pin", "gpio", "wire", "wiring", "tds", "ph", "turbid", "temp", "sensor", "probe",
        "weight", "score", "limit", "calibrat", "opencv", "ml", "forest", "esp32", "arduino",
        "desalination", "scale", "why", "how", "what", "which", "who", "oil", "salt", "acid",
        "clay", "roadmap", "auv", "dvl", "sonar", "salinity", "adc", "galvanic", "water",
    ])
    has_domain_noun = any(t in msg_lower for t in [
        "pin", "gpio", "wire", "wiring", "tds", "ph", "turbid", "temp", "sensor", "probe",
        "weight", "score", "limit", "calibrat", "opencv", "ml", "forest", "esp32", "arduino",
        "desalination", "oil", "salt", "acid", "clay", "roadmap", "auv", "dvl", "sonar",
        "salinity", "adc", "galvanic", "fault", "reading", "telemetry", "valve", "shutdown",
    ])
    word_count = len(msg_lower.split())

    if word_count <= 4 and not has_tech_word and re.search(r"\b(thanks|thank you|thx|cheers|cool|nice|great|awesome|ok|okay|got it|bye|goodbye)\b", msg_lower):
        return "You're welcome! Standing by on watch—ask anytime about sensors, risk math, hardware costs, or Team VANTA."

    is_greeting = bool(re.search(r"\b(hi|hello|hey|good morning|good afternoon|how are you|how r u|how's it going|what's up|whats up|sup)\b", msg_lower))
    is_status = any(q in msg_lower for q in [
        "status update", "current status", "system status", "sitrep",
        "give me an update", "what's the status", "whats the status", "current reading", "live reading",
    ])
    if (is_greeting and not has_domain_noun) or is_status:
        if not is_connected:
            return (
                f"Standing watch! Telemetry is **NO DATA** (`{t_level}`, Risk Score: **{r_score}/100**, Mode: `{mode}`).\n\n"
                f"Connect the ESP32 via USB serial or switch to Demo mode. Advisory: {rec_action}"
            )
        t_c_txt = f"{temp_val:.2f}°C" if getattr(reading, "ok_temp", 0) else "FAULT/MASKED"
        return (
            f"Standing watch! Current system status is **{t_level}** "
            f"(Risk Score: **{r_score}/100**, Mode: `{mode}`).\n\n"
            f"Bench Telemetry: Temp `{t_c_txt}` | Turbidity `{turb_val:.1f}% rel` | "
            f"TDS `{tds_val:.1f} ppm` | pH `{ph_val:.2f}`. Advisory: {rec_action}"
        )

    # 8. Why recommend shutdown / Alert / Fault explanations (BEFORE generic hardware/valve checks)
    if any(q in msg_lower for q in ["why recommend", "why shutdown", "why shut down", "why did you recommend", "recommend shutting", "why alert", "why critical", "why watch", "why fault", "faulting", "sensor fault", "why are the sensors", "what triggered"]):
        reasons_list = getattr(assessment, "reasons", [])
        reasons_str = "; ".join(reasons_list) if reasons_list else "All parameters within normal baseline limits."
        snap_line = ""
        if is_connected:
            c_txt = f"{temp_val:.2f}°C" if getattr(reading, "ok_temp", 0) else "FAULT"
            t_txt = f"{turb_val:.1f}%" if getattr(reading, "ok_turb", 0) else "FAULT"
            d_txt = f"{tds_val:.0f} ppm" if getattr(reading, "ok_tds", 0) else "FAULT"
            p_txt = f"{ph_val:.2f}" if getattr(reading, "ok_ph", 0) else "FAULT"
            snap_line = f"\nActive telemetry: Temp `{c_txt}` · Turbidity `{t_txt}` · TDS `{d_txt}` · pH `{p_txt}`\n"
        return (
            f"Current water status is **{t_level}** (Risk Score: **{r_score}/100**, Primary Threat: **{p_threat}**).{snap_line}\n"
            f"Sensor findings: {reasons_str}\n\n"
            f"Advisory: {rec_action}"
        )

    # 9. Risk Score Weights & Deterministic Math
    if any(q in msg_lower for q in ["weight", "formula", "how is risk score", "how is the risk score", "risk score calculat", "risk calculation", "100 points", "scoring", "points awarded"]) or ("risk score" in msg_lower and any(w in msg_lower for w in ["how", "calculat", "explain", "breakdown"])):
        return (
            "VANTA calculates the **0–100 Risk Score** strictly in deterministic Python code—Gemini cannot modify it:\n"
            "• **Turbidity:** 25 pts (`GPIO 34`)\n"
            "• **TDS:** 20 pts (`GPIO 35`, live temperature-compensated)\n"
            "• **pH Deviation:** 15 pts (`GPIO 32`)\n"
            "• **Water Temperature:** 15 pts (`DS18B20`, `GPIO 4`)\n"
            "• **OpenCV Vision:** 15 pts (`CIELAB ΔE` tank ROI)\n"
            "• **Isolation Forest ML:** 10 pts (4D anomaly index)\n\n"
            "Thresholds: `0–24 NOMINAL` · `25–44 WATCH` · `45–69 ALERT` (human gate opens) · `70–100 CRITICAL`."
        )

    # 10. Wiring, GPIO Pins & Galvanic Isolation (GPIO 27)
    if any(q in msg_lower for q in ["wiring", "pin", "pinout", "gpio", "circuit", "divider", "interference", "galvanic", "pull-up", "pullup", "arduino"]):
        return (
            "**ESP32 Pinout & Electrical Design (Classic ESP-WROOM-32, 115200 baud):**\n"
            "• **GPIO 4 (OneWire + 4.7kΩ pull-up to 3.3V):** `DS18B20` digital waterproof temperature probe (thermal plume monitor & TDS temperature compensation)\n"
            "• **GPIO 34 (ADC1):** Turbidity analog input (`TURB_DIVIDER_RATIO 1.0` direct input, scaled to 0–100% relative index)\n"
            "• **GPIO 35 (ADC1) + GPIO 27 Switch:** TDS analog signal powered only during TDS reads (`300ms` settle)\n"
            "• **GPIO 32 (ADC1):** Analog pH probe read **only while GPIO 27 is LOW**, eliminating TDS galvanic interference in shared tank water.\n\n"
            "*(We chose classic ESP32 over Uno/Nano for its 12-bit ADC1 and clean 3.3V JSON telemetry streaming.)*"
        )

    # 11. Calibration, Baseline & Limitations / Accuracy
    if any(q in msg_lower for q in ["calibrat", "buffer", "240 sample", "200 sample", "baseline"]):
        return (
            "**VANTA Three-Stage Calibration:**\n"
            "1. **Clear Turbidity Reference:** Captures clean-water voltage (`~4.0V` = `0% relative`) and maps cloudy water (`~1.8V` = `100% relative`).\n"
            "2. **Two-Point pH Calibration:** Uses `pH 7.00` (`~2.50V`) and `pH 4.00` (`~3.05V`) buffers to solve linear slope & offset (`pH = m*V + b`).\n"
            "3. **Clean Baseline Capture:** Records 30 or 200 live 1Hz clean ESP32 samples, sets Watch (`±2σ`) / Alert (`±3σ`) thermal & chemical bounds, and trains the 4D Isolation Forest once `200+` samples exist."
        )

    if any(q in msg_lower for q in ["limit", "weakness", "accuracy", "error", "drift", "flaw", "problem with"]):
        return (
            "**Honest Engineering Limitations of Project VANTA:**\n"
            "• **Relative Turbidity, not NTU:** DFRobot optical turbidity is scaled `0–100%` relative to clean tap water rather than lab nephelometer NTU.\n"
            "• **Built-in ESP32 ADC1:** Exhibits slight non-linearity near `<0.1V` (solvable via `$4` ADS1115 16-bit ADC on roadmap).\n"
            "• **Bench Tank vs. Open Sea:** Tested on benchtop clean/salt/clay/acid/dye samples; not deployed at sea (true marine PSU requires an EC salinity probe).\n"
            "• **Polarity Blindness of pH:** Non-polar oils leave pH unchanged, requiring dual-modality Turbidity + OpenCV detection."
        )

    # 12. Machine Learning / Isolation Forest questions
    if any(q in msg_lower for q in ["isolation forest", "ml", "machine learning", "anomaly detection", "how do you detect anomalies", "model work"]):
        return (
            "Project VANTA utilizes an unsupervised **Isolation Forest** model trained directly on **200+ clean-water baseline samples** across 4 physical dimensions: water temperature, relative turbidity, TDS, and approximate pH.\n\n"
            "Because contaminated or thermal-plume readings are 'few and different' from the clean baseline cluster, decision trees isolate them near the root with fewer splits—giving a 0–100% multi-variate Anomaly Index (10 pts max in Risk Score) without needing toxic training chemicals."
        )

    # 13. Optical Computer Vision questions
    if any(q in msg_lower for q in ["camera", "opencv", "cielab", "delta e", "color difference", "visual detection", "webcam", "roi"]):
        return (
            "Our OpenCV optical detector isolates a calibrated **Tank Region of Interest (ROI)** and compares input frames against a saved clean reference using perceptual **CIELAB color difference (`ΔE > 15.0`)**, plus secondary HSV sheen/algae/dye masks (15 pts max in Risk Score)."
        )

    # 14. Ethics / 'The Last Human Decision' questions
    if any(q in msg_lower for q in ["last human", "human decision", "ethics", "safety", "valve", "hack", "cyber"]):
        return (
            "VANTA enforces **The Last Human Decision**: the software has zero physical or electrical wire to municipal valves or actuators. Even if hacked, flooded, or rate-limited, Python calculates deterministic risk scores, pauses at the operator gate (`[APPROVE SHUTDOWN]` / `[REJECT: FALSE ALARM]`), and writes every justification to a persistent audit log (`config/decision_log.json`)."
        )

    # 15. Scaling & Desalination Impact
    if any(q in msg_lower for q in ["desalination", "reverse osmosis", "ro membrane", "sdg", "scale", "scaling", "deploy", "plant"]):
        return (
            "Coastal desalination plants pump seawater through delicate spiral-wound **Reverse Osmosis (RO) membranes** ($50,000–$250,000 per stage). Uncaught oil, dyes, or algae foul them permanently.\n\n"
            "Project VANTA scales from this `<$100` upstream channel monitor (supporting **UN SDG 6**) into multi-node plant arrays by upgrading to industrial 4–20mA / EC salinity probes while keeping the out-of-band human decision architecture unchanged."
        )

    # 16. Generic Roadmap / Future questions
    if any(q in msg_lower for q in ["roadmap", "future", "planned", "auv", "submarine", "propulsion", "motor", "thruster", "dvl", "sonar", "docking", "solar", "salinity"]):
        return (
            "Here is our planned engineering roadmap (**planned only, not built/active in this prototype**):\n"
            "• Autonomous Underwater Vehicle (AUV) submersible hull & thrusters\n"
            "• ESP32-S3 controller & external 16-bit `ADS1115` ADC\n"
            "• Doppler Velocity Log (DVL) & obstacle-avoidance sonar\n"
            "• Autonomous floating docking station with solar harvesting\n"
            "• Dedicated ocean conductivity salinity (PSU) probe"
        )

    # 17. What is built now / hardware stack (avoid catching fault/reading/telemetry questions containing 'sensors')
    if (
        not any(s in msg_lower for s in ["fault", "reading", "telemetry", "value", "score", "why"])
        and any(q in msg_lower for q in ["built now", "hardware", "what do you have", "what is built", "what does it do", "describe your system", "current prototype", "what sensors", "which sensors", "list sensors"])
    ):
        return (
            "**Operational Hardware Stack Built Right Now:**\n"
            "1. Classic ESP32 DevKit (`ESP-WROOM-32`) streaming 1 JSON line/sec at 115200 baud\n"
            "2. DS18B20 waterproof temperature probe (`GPIO 4`, OneWire + `4.7k` pull-up)\n"
            "3. DFRobot Gravity Turbidity (`GPIO 34`, `1.0x` direct ADC1)\n"
            "4. Gravity TDS (`GPIO 35`, switched via `GPIO 27` for pH isolation + live temp compensation)\n"
            "5. Analog pH probe (`GPIO 32`, 2-point calibrated)\n"
            "6. Built-in 12-bit ESP32 ADC1 + Camera/Photo OpenCV CIELAB + Streamlit Command Center."
        )

    # 18. Sensor Science & "Which sensor detects X?" Definitions
    if "turbid" in msg_lower and any(w in msg_lower for w in ["what is", "how does", "explain", "which sensor", "detect", "measure", "work"]):
        return "**Turbidity (`GPIO 34`, 25 pts max):** The DFRobot optical turbidity probe measures suspended particle cloudiness (clay, oil emulsion, silt, algae). Clean water passes maximum light (`~4.0V`), while cloudy water drops voltage—scaled to `0–100%` relative index."

    if "tds" in msg_lower and any(w in msg_lower for w in ["what is", "how does", "explain", "which sensor", "detect", "measure", "work"]):
        return "**TDS (`GPIO 35`, 20 pts max):** The Gravity TDS probe estimates dissolved salts/ions in `ppm` via electrical conductivity, actively temperature-compensated (~`+2%/°C`) from the live `DS18B20` probe, and is switched off via `GPIO 27` while sampling pH."

    if "ph" in msg_lower and any(w in msg_lower for w in ["what is", "how does", "explain", "which sensor", "detect", "measure", "work"]):
        return "**pH (`GPIO 32`, 15 pts max):** The analog pH electrode uses two-point buffer calibration (`4.00` & `7.00`) to detect acidic (`<7`) or alkaline (`>7`) chemical discharges. Non-polar oil does not shift pH and is caught by turbidity + OpenCV."

    if "temp" in msg_lower or "ds18b20" in msg_lower or "thermal" in msg_lower:
        return (
            "**Water Temperature (`DS18B20` on `GPIO 4`, 15 pts max):** Active digital OneWire probe (`0.25°C` precision, `4.7kΩ` pull-up) that flags industrial cooling-water or thermal outfall plumes (`± Watch/Alert` vs baseline) AND supplies live water temperature to compensate TDS conductivity (`+2%/°C`). Rejects `-127°C` disconnect and `85°C` reset errors."
        )

    if any(q in msg_lower for q in ["tatweer", "al dhafra", "competition", "human code", "mission 05"]):
        return "**Tatweer Hackathon (Edition 2: Al Dhafra · Track 1: Environment)** challenges teams to protect Al Dhafra's water and nature with a small, provable solution. VANTA focuses on early warning for coastal desalination intakes while enforcing **The Last Human Decision** via deterministic Python scoring and zero actuator links."

    # 19. General "why" alerts fallback
    if any(q in msg_lower for q in ["why", "shutdown", "alert", "recommend", "trigger", "fault"]):
        reasons_list = getattr(assessment, "reasons", [])
        reasons_str = "; ".join(reasons_list) if reasons_list else "All parameters within normal baseline limits."
        return (
            f"Current water status is **{t_level}** (Risk Score: **{r_score}/100**, Primary Threat: **{p_threat}**).\n\n"
            f"Findings: {reasons_str}\n\n"
            f"Advisory: {rec_action}"
        )

    # 20. Explicit Live Readings ONLY when asked about status/telemetry
    if any(q in msg_lower for q in ["status", "reading", "telemetry", "sensor value", "level", "score", "turb", "tds", "ph", "temp", "thermal"]):
        if not is_connected:
            return (
                f"ESP32 Serial Telemetry is currently **OFFLINE (NO DATA)** — Status: **{t_level}** (`{r_score}/100`).\n"
                f"Connect the ESP32 via USB and pick its COM port in the sidebar to stream live sensor readings.\n"
                f"Advisory: {rec_action}"
            )
        c_str = f"{temp_val:.2f}°C" if getattr(reading, "ok_temp", 0) else "FAULT/MASKED"
        t_str = f"{turb_val:.1f}% rel" if getattr(reading, "ok_turb", 0) else "FAULT/MASKED"
        d_str = f"{tds_val:.1f} ppm ({tds_stat})" if getattr(reading, "ok_tds", 0) else "FAULT/MASKED"
        p_str = f"{ph_val:.2f} ({ph_stat})" if getattr(reading, "ok_ph", 0) else "FAULT/MASKED"
        return (
            f"Live `{mode}` Telemetry — Status: **{t_level}** (`{r_score}/100`)\n"
            f"• Temp: `{c_str}` | Turbidity: `{t_str}` | TDS: `{d_str}` | pH: `{p_str}`\n"
            f"Advisory: {rec_action}"
        )

    with _LLM_STATE_LOCK:
        status_hint = _LAST_LLM_STATUS if _MODEL_PROBED else "Offline fallback active"
    return (
        f"I'm currently using VANTA's local deterministic engine (`{status_hint}`), so I don't have a custom answer cached for `\"{user_message.strip()[:60]}\"`.\n\n"
        "Try asking about **Ihsaan Niyas / Muhammed Fadil / Team VANTA**, **sensor costs (`cheap tds`, `cheap ph`, `total budget`)**, **wiring/GPIO pins**, **risk score weights**, **limitations**, or **why an alert triggered**!"
    )


def chat_with_orca(
    user_message: str,
    reading: Any,
    assessment: Any,
    vision_result: Any,
    history: Optional[List[Dict[str, str]]] = None,
) -> str:
    """
    What it does: Handles interactive questions from judges and operators in the chat box.
                  Includes smart offline fallback and accurate Team VANTA knowledge.
    Why we need it: Allows judges to interrogate system capabilities cleanly online or offline.
    """
    api_key = get_gemini_api_key()
    if not api_key:
        return _get_built_in_offline_answer(user_message, reading, assessment, vision_result)

    sys_context = build_system_context(reading, assessment, vision_result)
    safe_prompt = (
        "[OPERATOR QUESTION START]\n"
        f"{user_message}\n"
        "[OPERATOR QUESTION END]\n\n"
        "Respond strictly according to your operational rules and telemetry context."
    )
    response = call_gemini(safe_prompt, system_instruction=sys_context, api_key=api_key, history=history)

    if not response:
        return _get_built_in_offline_answer(user_message, reading, assessment, vision_result)

    return response
