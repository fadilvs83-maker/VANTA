"""
Project VANTA - ESP32 Serial Hardware Diagnostic Tool
=====================================================
What this tool does:
1. Scans and lists all connected serial (COM) ports on the computer.
2. Lets the user choose which COM port the ESP32 DevKit is plugged into.
3. Connects at 115200 baud and reads incoming JSON telemetry lines.
4. Parses each sensor reading (Temperature, Turbidity Voltage, TDS Voltage, pH Voltage, and Sensor OK flags).
5. Explains what the values mean in plain English so students can check their wiring before running the dashboard.

Why we need it:
Allows students to verify hardware wiring (DS18B20 pull-up resistor, ESP32 GPIO 34/35/32 analog inputs, and dividers)
independently of Streamlit or OpenCV.
"""

import os
import sys
import time
import json
import serial
import serial.tools.list_ports

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
try:
    from calibration import load_calibration_config, calculate_ph
except Exception:
    load_calibration_config = None
    calculate_ph = None


def list_available_ports():
    """
    What it does: Scans the operating system for connected serial devices (like USB-to-UART chips).
    Why we need it: Helps the student see which COM port their ESP32 is using (e.g., COM3, COM4).
    """
    ports = serial.tools.list_ports.comports()
    if not ports:
        print("[!] No serial ports detected. Please connect your ESP32 via USB.")
        return []
    
    print("\nAvailable Serial Ports:")
    print("-" * 50)
    for idx, port in enumerate(ports, 1):
        print(f" [{idx}] {port.device} - {port.description}")
    print("-" * 50)
    return ports


def parse_and_display_reading(line_str):
    """
    What it does: Takes one line of text from the ESP32, parses the JSON, and displays human-readable values.
    Why we need it: Translates raw JSON like {"temp_c":25.1,"turb_v":2.1,"tds_v":0.4,"ph_v":2.5,"ok":[1,1,1,1]}
                    into an easy diagnostic report with sensor health checks for all 4 sensors.
    """
    try:
        data = json.loads(line_str)
    except json.JSONDecodeError:
        print(f" [RAW IGNORED - NOT JSON]: {line_str}")
        return

    temp_c = data.get("temp_c", None)
    turb_v = data.get("turb_v", None)
    tds_v = data.get("tds_v", None)
    ph_v = data.get("ph_v", None)
    ok_raw = data.get("ok", [0, 0, 0, 0])
    ok_flags = ok_raw if isinstance(ok_raw, list) else [0, 0, 0, 0]

    temp_ok = ok_flags[0] if len(ok_flags) > 0 else 0
    turb_ok = ok_flags[1] if len(ok_flags) > 1 else 0
    tds_ok = ok_flags[2] if len(ok_flags) > 2 else 0
    ph_ok = ok_flags[3] if len(ok_flags) > 3 else 0

    print("\n" + "=" * 55)
    print(f"  VANTA ESP32 Telemetry Packet Received at {time.strftime('%H:%M:%S')}")
    print("=" * 55)

    # 1. Temperature probe status
    if temp_ok == 1 and temp_c is not None:
        print(f"  [OK] Temperature: {temp_c:.2f} °C (DS18B20 on GPIO4 healthy)")
    else:
        print(f"  [FAULT] Temperature: {temp_c} °C -> Probe missing, disconnected, or pull-up missing!")

    # 2. Turbidity sensor status (ESP32 GPIO 34)
    if turb_ok == 1 and turb_v is not None:
        print(f"  [OK] Turbidity:   {turb_v:.2f} V (ESP32 GPIO 34, direct 1.0x input)")
        if turb_v > 3.5:
            print("       -> Voltage is HIGH: Water appears clean/clear.")
        elif turb_v < 2.0:
            print("       -> Voltage is LOW: Water appears cloudy/turbid.")
    else:
        print(f"  [FAULT] Turbidity: {turb_v} V -> Sensor disconnected, or GPIO 34 stuck at 0V/4.5V!")

    # 3. TDS sensor status (ESP32 GPIO 35)
    if tds_ok == 1 and tds_v is not None:
        print(f"  [OK] TDS Voltage: {tds_v:.2f} V (ESP32 GPIO 35, Gravity TDS probe)")
    else:
        print(f"  [FAULT] TDS Voltage: {tds_v} V -> TDS reading out of electrical bounds!")

    # 4. pH sensor status (ESP32 GPIO 32)
    if ph_ok == 1 and ph_v is not None and ph_v > 0.05:
        if calculate_ph is not None and load_calibration_config is not None:
            approx_ph, _, ph_valid = calculate_ph(float(ph_v), config=load_calibration_config())
        else:
            approx_ph = -5.4545 * float(ph_v) + 20.636
            ph_valid = 0.0 <= approx_ph <= 14.0
        if ph_valid:
            print(f"  [OK] pH:          {approx_ph:.2f} approximate pH (ESP32 GPIO 32, sensor: {ph_v:.2f} V)")
        else:
            print(f"  [FAULT] pH:       {ph_v:.2f} V -> Calculated pH ({approx_ph:.2f}) outside 0-14 bounds!")
    else:
        print(f"  [FAULT] pH:       {ph_v} V -> Probe unplugged, disconnected, or reading out of bounds!")

    print("=" * 55)


def run_serial_monitor(port_name, baud=115200):
    """
    What it does: Opens the serial connection to the chosen COM port and continuously prints incoming lines.
    Why we need it: Provides a live real-time terminal monitor so students can troubleshoot their hardware.
    """
    print(f"\n[+] Connecting to {port_name} at {baud} baud (Press Ctrl+C to stop)...")
    try:
        ser = serial.Serial(port_name, baud, timeout=1.5)
        time.sleep(2)  # Give ESP32 time to reset on connection
        print("[+] Connection established! Waiting for JSON lines...\n")
        
        while True:
            raw_line = ser.readline()
            if not raw_line:
                continue
            
            line_str = raw_line.decode("utf-8", errors="ignore").strip()
            if line_str:
                parse_and_display_reading(line_str)

    except serial.SerialException as e:
        print(f"\n[!] Serial Error on {port_name}: {e}")
    except KeyboardInterrupt:
        print("\n[+] Exiting serial diagnostic monitor. Good luck with your testing!")
    finally:
        if 'ser' in locals() and ser.is_open:
            ser.close()


def main():
    """
    What it does: Entry point for the CLI diagnostic script.
    Why we need it: Handles command line arguments or interactive port selection.
    """
    print("=" * 60)
    print("   Project VANTA - Hardware Diagnostic Tool (ESP32 Serial)")
    print("=" * 60)

    # If port passed as argument: e.g. python tools/serial_test.py COM3
    if len(sys.argv) > 1:
        port_choice = sys.argv[1]
    else:
        ports = list_available_ports()
        if not ports:
            sys.exit(1)
        
        try:
            choice = input("\nEnter port number (e.g. 1) or port name (e.g. COM3): ").strip()
            if choice.isdigit() and 1 <= int(choice) <= len(ports):
                port_choice = ports[int(choice) - 1].device
            else:
                port_choice = choice
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            sys.exit(0)

    run_serial_monitor(port_choice)


if __name__ == "__main__":
    main()
