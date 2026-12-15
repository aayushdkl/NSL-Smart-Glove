#!/usr/bin/env python3
"""
Real-Time NSL Sign Predictor for the ESP32 Data Glove (firmware v2).

Matches collect_dataset.py's exact serial protocol:
  * Auto-runs validated 4-step calibration on connect ('c' -> 1 -> 2 -> 3 -> 4 -> 'S')
  * Exact re-zero handshake ('z' -> 'REZEROED' + health check)
  * Hardware diagnostics ('d' -> 'D' -> DIAG_END)
  * Auto-detects ESP32 reboots ('CAL_MODE') and sensor warnings ('WARN:')
  * Warns if another process already holds the serial port

Usage:
  1) Triggered live mode (exact 3s match to training):
       python3 live_predict.py --mode triggered
  2) Continuous real-time sliding window (50 Hz stream):
       python3 live_predict.py --mode continuous
  3) Offline test on a saved CSV:
       python3 live_predict.py --simulate dataset/hariyo/aayush/S01_sample_001.csv
"""
import argparse
import glob
import os
import re
import sys
import time
from collections import Counter, deque

import joblib
import numpy as np
import pandas as pd

from nsl_features import COLS, EXPECTED_FRAMES, extract_features

# --- Protocol & calibration constants (synced with collect_dataset.py / glove-fw-2) ---
DEFAULT_PORT = "/dev/ttyUSB0"
SAMPLE_RATE_HZ = 50
RECORD_SECONDS = 3.0
AUTO_REZERO_SETTLE_S = 1.0
STALL_TIMEOUT_S = 1.5
RECORD_GRACE_S = 3.0
STEP_GRACE_S = 6.0
STEP_MAX_TIMEOUTS = 2
STEP_MAX_REJECTS = 3
READY_TIMEOUT_S = 6.0
MAX_READY_TRIES = 3
REZERO_TIMEOUT_S = 4.0
MAX_REZERO_TRIES = 3

EXPECTED_GYRO_LSB = 16.4
GYRO_LSB_TOL = 1.0
ACCEL_LSB_RANGE = (3280.0, 4920.0)
MIN_CLOSE_ANGLE_DEG = [90.0, 90.0, 90.0, 90.0, 60.0]
MAX_CLOSE_ANGLE_DEG = 285.0
WRIST_G_RANGE = (0.6, 1.6)

FINGER_NAMES = ["pinky", "ring", "middle", "index", "thumb"]
SENSOR_NAMES = FINGER_NAMES + ["wrist"]

CAL_STEPS = [
    (
        "1",
        "STEP 1 of 4: STATIC SENSOR CALIBRATION (3 sec)",
        "Place your hand FLAT on the table or your lap, palm down, completely STILL.",
        "STEP1_OK",
        "STEP1_RETRY",
        3,
    ),
    (
        "2",
        "STEP 2 of 4: WRIST PITCH & ROLL ALIGNMENT (5 sec)",
        "Keep all 5 fingers RIGIDLY FLAT (like a flat paddle).\n"
        "  - Tilt fingertips UP and DOWN (pitch, like nodding your hand)\n"
        "  - Twist palm SIDE-TO-SIDE (roll, like turning a doorknob)\n"
        "  - Move briskly: slow motion gives a noisy gyro-scale estimate and gets rejected.",
        "STEP2_OK",
        "STEP2_RETRY",
        5,
    ),
    (
        "3",
        "STEP 3 of 4: OPEN FLAT HAND ZERO (2 sec)",
        "Hold your hand FLAT and OPEN (0% bend), palm down, relaxed and still.",
        "STEP3_OK",
        "STEP3_RETRY",
        2,
    ),
    (
        "4",
        "STEP 4 of 4: TIGHT FIST RANGE (4 sec)",
        "Curl ALL FIVE FINGERS (including your thumb) into a TIGHT FIST and hold it.",
        "STEP4_OK",
        "STEP4_RETRY",
        4,
    ),
]


class LinkLost(Exception):
    """Glove stopped answering; serial link needs reopening."""


class HardwareFault(Exception):
    """A sensor failed its firmware health check."""


# =========================================================
# Serial discovery & port conflict check
# =========================================================
def find_port(preferred=None):
    if preferred and os.path.exists(preferred):
        return preferred
    if os.path.exists(DEFAULT_PORT):
        return DEFAULT_PORT
    candidates = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    return candidates[0] if candidates else None


def other_port_users(port):
    real = os.path.realpath(port)
    me = os.getpid()
    users = []
    try:
        pids = [p for p in os.listdir("/proc") if p.isdigit() and int(p) != me]
    except OSError:
        return users
    for pid in pids:
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                try:
                    if os.path.realpath(f"/proc/{pid}/fd/{fd}") == real:
                        with open(f"/proc/{pid}/comm") as f:
                            users.append((int(pid), f.read().strip()))
                        break
                except OSError:
                    continue
        except OSError:
            continue
    return users


def connect_serial(port_arg, baud):
    import serial

    port = find_port(port_arg)
    if not port:
        raise SystemExit("No serial port found (/dev/ttyUSB* or /dev/ttyACM*). Plug in ESP32 or pass --port.")

    users = other_port_users(port)
    if users:
        names = ", ".join(f"{name} (PID {pid})" for pid, name in users)
        print(f"  [WARNING] {port} is also open in: {names}")
        print("            Close collect_dataset.py / serial monitors first so bytes aren't stolen.")
        if input("  Continue anyway? [y/N]: ").strip().lower() != "y":
            raise SystemExit("Aborted.")

    print(f"Connecting to {port} @ {baud} baud...")
    ser = serial.Serial(port, baud, timeout=1.0, write_timeout=2.0)
    time.sleep(2.0)  # allow ESP32 to finish booting into CAL_MODE
    ser.reset_input_buffer()
    print(f"Connected to {port}.")
    return ser


# =========================================================
# Parsing & Firmware v2 Handshake
# =========================================================
def read_line(ser):
    return ser.readline().decode("utf-8", errors="ignore").strip()


def parse_frame(line):
    """Parse one 13-float CSV line from the ESP32; ignore logs & glued lines."""
    line = line.strip()
    if not line or line[0].isalpha():
        return None
    parts = line.split(",")
    if len(parts) != len(COLS):
        return None
    try:
        vals = [float(x) for x in parts]
    except ValueError:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    if not np.isfinite(arr).all():
        return None
    if np.any(arr[:5] < -10) or np.any(arr[:5] > 110):
        return None
    return arr


def countdown(seconds=3):
    for s in range(seconds, 0, -1):
        print(f"  Starting in {s}...\a", flush=True)
        time.sleep(1)
    print("  >>> GO! <<<\a", flush=True)


def _nums(line, key):
    m = re.search(rf"{key}=([-\d.,]+)", line)
    if not m:
        return []
    try:
        return [float(x) for x in m.group(1).split(",") if x]
    except ValueError:
        return []


def calibration_problems(cmd_char, ok_line):
    bad = []
    if cmd_char == "1":
        vals = _nums(ok_line, "accelLsb")
        if len(vals) != len(SENSOR_NAMES):
            bad.append("could not read accelLsb for all 6 sensors")
        for name, v in zip(SENSOR_NAMES, vals):
            if not ACCEL_LSB_RANGE[0] <= v <= ACCEL_LSB_RANGE[1]:
                bad.append(f"{name}: accelLsb={v:.0f} (want ~4096)")
    elif cmd_char == "2":
        vals = _nums(ok_line, "gyroLsb")
        if len(vals) != len(SENSOR_NAMES):
            bad.append("could not read gyroLsb for all 6 sensors")
        for name, v in zip(SENSOR_NAMES, vals):
            if abs(v - EXPECTED_GYRO_LSB) > GYRO_LSB_TOL:
                bad.append(f"{name}: gyroLsb={v:g} (want {EXPECTED_GYRO_LSB:g})")
    elif cmd_char == "4":
        vals = _nums(ok_line, "closeAngles")
        if len(vals) != 5:
            bad.append("could not read closeAngles for all 5 fingers")
        for name, v, lo in zip(FINGER_NAMES, vals, MIN_CLOSE_ANGLE_DEG):
            if v < lo:
                bad.append(f"{name}: fist range {v:.0f} deg (want >= {lo:.0f}); curl tighter")
            elif v > MAX_CLOSE_ANGLE_DEG:
                bad.append(f"{name}: fist range {v:.0f} deg is implausibly large")
    return bad


def run_interactive_calibration(ser):
    """Exact 4-step validated calibration handshake from collect_dataset.py."""
    ser.reset_input_buffer()
    ser.write(b"c\n")
    ser.flush()
    time.sleep(0.2)
    ser.reset_input_buffer()

    for cmd_char, title, instruction, ok_prefix, retry_prefix, duration in CAL_STEPS:
        timeouts = 0
        rejects = 0
        while True:
            print("\n" + "=" * 60)
            print(title)
            print("-" * 60)
            print(f"  {instruction}")
            print("=" * 60)
            input("Press ENTER when ready for the 3-second countdown...")

            countdown(3)
            ser.reset_input_buffer()
            ser.write(f"{cmd_char}\n".encode())
            ser.flush()

            passed = False
            ok_line = ""
            deadline = time.time() + duration + STEP_GRACE_S
            while time.time() < deadline:
                line = read_line(ser)
                if not line:
                    continue
                if line.startswith(ok_prefix):
                    print(f"  [SUCCESS] {line}")
                    passed = True
                    ok_line = line
                    break
                elif line.startswith(retry_prefix):
                    print(f"  [RETRY NEEDED] {line}")
                    print("  Let's redo just this step.")
                    break
                else:
                    print(f"  [ESP32] {line}")
            else:
                timeouts += 1
                print(f"\n  [TIMEOUT] No answer for step {cmd_char} within {duration + STEP_GRACE_S:g}s.")
                if timeouts >= STEP_MAX_TIMEOUTS:
                    raise LinkLost(f"calibration step {cmd_char} timed out {timeouts} times")
                print("  Let's redo this step.")
                continue

            if not passed:
                continue

            bad = calibration_problems(cmd_char, ok_line)
            if bad:
                rejects += 1
                print("\n  [CAL REJECTED] Values out of expected range:")
                for b in bad:
                    print(f"    - {b}")
                if rejects >= STEP_MAX_REJECTS:
                    if input("  Type FORCE to continue anyway, or ENTER to retry: ").strip().upper() == "FORCE":
                        break
                    rejects = 0
                else:
                    print("  Let's redo this step.")
                continue
            break

    print("\n" + "=" * 60)
    print("CALIBRATION COMPLETE!")
    print("  Open your hand FLAT and relaxed (palm down) and keep it still.")
    print("=" * 60)
    input("Press ENTER to start live sensor streaming (runs sensor health check)...")

    last_reason = "no answer"
    for attempt in range(MAX_READY_TRIES):
        ser.reset_input_buffer()
        ser.write(b"S\n")
        ser.flush()
        deadline = time.time() + READY_TIMEOUT_S
        fail = None
        while time.time() < deadline:
            line = read_line(ser)
            if line.startswith("READY"):
                m = re.search(r"fw=(\S+)", line)
                fw = m.group(1) if m else "?"
                print(f"Glove is LIVE and streaming at {SAMPLE_RATE_HZ} Hz! (firmware {fw})\n")
                return
            if line.startswith("HEALTH_FAIL"):
                fail = line
                break
            if line and parse_frame(line) is None:
                print(f"  [ESP32] {line}")
        if fail:
            last_reason = fail
            print(f"  [HEALTH CHECK FAILED] {fail}")
            if attempt < MAX_READY_TRIES - 1:
                input("  Hold your hand FLAT and STILL, then press ENTER to retry...")
        else:
            last_reason = "no READY"
            print("  [TIMEOUT] No READY from glove; sending 'S' again...")

    if last_reason.startswith("HEALTH_FAIL"):
        raise HardwareFault(last_reason)
    raise LinkLost("glove never answered READY")


def rezero_and_resume(ser):
    """Send 'z' and wait for explicit 'REZEROED' response from glove-fw-2."""
    for attempt in range(MAX_REZERO_TRIES):
        ser.reset_input_buffer()
        ser.write(b"z\n")
        ser.flush()
        deadline = time.time() + REZERO_TIMEOUT_S
        reason = None
        while time.time() < deadline:
            line = read_line(ser)
            if not line:
                continue
            if line == "REZEROED":
                ser.reset_input_buffer()
                print("  Re-zeroed flat hand baseline (sensor health OK).")
                return "ok"
            if line.startswith(("HEALTH_FAIL", "REZERO_FAIL")):
                reason = line
                break
            if "CAL_MODE" in line:
                return "cal_mode"
            if parse_frame(line) is None:
                print(f"  [ESP32] {line}")
        if reason:
            print(f"  [HEALTH CHECK FAILED] {reason}")
            if "steps 1, 2 and 4 must pass first" in reason:
                return "cal_mode"
        else:
            print("  [TIMEOUT] No answer to re-zero command.")
        if attempt < MAX_REZERO_TRIES - 1:
            input("  Hold your hand FLAT and STILL, then press ENTER to retry...")
    return "fail"


def run_diagnostics(ser):
    ser.reset_input_buffer()
    ser.write(b"D\n")
    ser.flush()
    deadline = time.time() + 8.0
    print("\n  --- glove diagnostics ---")
    got_end = False
    while time.time() < deadline:
        line = read_line(ser)
        if line.startswith("DIAG_END"):
            got_end = True
            break
        if line.startswith("DIAG:"):
            print("  " + line[5:])
    if not got_end:
        print("  (no complete answer; is glove_firmware_v2 flashed?)")
    print("  -------------------------")
    print("  Healthy: who=0x68, accelReg=0x10, gyroReg=0x18, |a| ~1.00g for all six.")
    ser.reset_input_buffer()


# =========================================================
# Inference Helpers
# =========================================================
def predict_window(bundle, window_150x13):
    feats = extract_features(window_150x13, despike=bundle["despike"]).reshape(1, -1)
    model = bundle["model"]
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(feats)[0]
        classes = model.classes_
        order = np.argsort(probs)[::-1]
        top3 = [(str(classes[i]), float(probs[i])) for i in order[:3]]
        return top3[0][0], top3[0][1], top3
    pred = str(model.predict(feats)[0])
    return pred, 1.0, [(pred, 1.0)]


def format_top3(top3):
    return " | ".join(f"{lbl}: {p*100:5.1f}%" for lbl, p in top3)


def run_simulate(bundle, csv_path):
    df = pd.read_csv(csv_path)
    X = df[COLS].to_numpy(dtype=np.float64)
    t0 = time.perf_counter()
    label, conf, top3 = predict_window(bundle, X)
    ms = (time.perf_counter() - t0) * 1000.0
    print(f"\nFile:       {csv_path}")
    print(f"Predicted:  {label} ({conf*100:.1f}%)  [{ms:.2f} ms]")
    print(f"Top-3:      {format_top3(top3)}")


def record_window(ser):
    """Capture 150 frames cleanly (matches collect_dataset.py)."""
    frames = []
    start_time = time.time()
    last_frame_time = start_time

    while len(frames) < EXPECTED_FRAMES:
        now = time.time()
        if now - last_frame_time > STALL_TIMEOUT_S:
            print(f"\n  [ERROR] Stream stalled at {len(frames)}/{EXPECTED_FRAMES} frames.")
            return frames, "stalled"
        if now - start_time > RECORD_SECONDS + RECORD_GRACE_S:
            print(f"\n  [ERROR] Recording timed out at {len(frames)}/{EXPECTED_FRAMES} frames.")
            return frames, "stalled"

        raw = read_line(ser)
        if not raw:
            continue
        row = parse_frame(raw)
        if row is not None:
            frames.append(row)
            last_frame_time = time.time()
        else:
            print(f"  [ESP32] {raw}")
            if "CAL_MODE" in raw:
                return frames, "cal_mode"
            if raw.startswith("WARN:"):
                return frames, "warn"
    return frames, "ok"


# =========================================================
# Live Modes
# =========================================================
def run_triggered(bundle, ser, conf_thresh, auto_zero):
    print("\n=== TRIGGERED MODE (exact 3s match to training) ===")
    print("Commands: [ENTER] = predict 3s | 'z' = re-zero | 'r' = recalibrate | 'd' = diagnostics | 'q' = quit\n")
    while True:
        cmd = input("Press ENTER to sign (or z/r/d/q): ").strip().lower()
        if cmd in ("q", "quit"):
            break
        if cmd == "d":
            run_diagnostics(ser)
            continue
        if cmd == "r":
            run_interactive_calibration(ser)
            continue
        if cmd == "z":
            print("  Hold hand FLAT and STILL...")
            time.sleep(AUTO_REZERO_SETTLE_S)
            st = rezero_and_resume(ser)
            if st == "cal_mode":
                print("  Glove needs calibration — starting 4-step calibration now.")
                run_interactive_calibration(ser)
            continue
        if cmd:
            print(f"  Unknown command '{cmd}'. Press ENTER alone to sign.")
            continue

        if auto_zero:
            print("  Hold your hand FLAT and STILL...")
            time.sleep(AUTO_REZERO_SETTLE_S)
            st = rezero_and_resume(ser)
            if st == "cal_mode":
                print("  Glove rebooted / not calibrated — starting 4-step calibration now.")
                run_interactive_calibration(ser)
                continue
            if st != "ok":
                print("  Re-zero health check failed. Press 'd' for diagnostics or 'r' to recalibrate.")
                continue

        time.sleep(0.1)
        ser.reset_input_buffer()
        read_line(ser)  # discard partial frame

        print(f"  >>> PERFORM SIGN NOW ({RECORD_SECONDS:g}s)...\a", flush=True)
        frames, status = record_window(ser)

        if status == "cal_mode":
            print("  [ERROR] Glove rebooted into CAL_MODE. Starting recalibration...")
            run_interactive_calibration(ser)
            continue
        if status == "warn":
            print("  Skipped: glove reported a sensor warning during the take.")
            continue
        if status != "ok":
            continue

        X = np.asarray(frames, dtype=np.float64)
        a_med = float(np.median(np.linalg.norm(X[:, 7:10], axis=1)))
        t0 = time.perf_counter()
        label, conf, top3 = predict_window(bundle, X)
        ms = (time.perf_counter() - t0) * 1000.0

        status_txt = label.upper() if conf >= conf_thresh else f"UNCERTAIN (best: {label})"
        print(f"  ==> {status_txt}  [{conf*100:.1f}% | {ms:.1f} ms | wrist|a|={a_med:.2f}g]")
        print(f"      Top-3: {format_top3(top3)}")
        if not WRIST_G_RANGE[0] <= a_med <= WRIST_G_RANGE[1]:
            print("      [WARN] Abnormal wrist |a| — press 'd' for diagnostics or 'r' to recalibrate.")
        print()


def run_continuous(bundle, ser, conf_thresh, step_frames, smooth_k, cooldown_s):
    print("\n=== CONTINUOUS LIVE MODE (50 Hz sliding window) ===")
    print(f"Window: 3.0s ({EXPECTED_FRAMES} frames) | Step: {step_frames} frames ({step_frames/50:.2f}s) | "
          f"Conf >= {conf_thresh:.0%} | Smooth: {smooth_k} | Cooldown: {cooldown_s:.1f}s")
    print("Press Ctrl+C to stop.\n")

    buf = deque(maxlen=EXPECTED_FRAMES)
    recent_preds = deque(maxlen=smooth_k)
    last_spoken = None
    last_spoken_t = 0.0
    frame_count = 0

    ser.reset_input_buffer()
    read_line(ser)
    print("Filling initial 3-second buffer...")
    try:
        while True:
            raw = read_line(ser)
            if not raw:
                continue
            if "CAL_MODE" in raw:
                print("\n[ERROR] Glove rebooted into CAL_MODE. Re-running 4-step calibration...")
                run_interactive_calibration(ser)
                buf.clear()
                recent_preds.clear()
                frame_count = 0
                ser.reset_input_buffer()
                print("Filling initial 3-second buffer...")
                continue
            if raw.startswith("WARN:"):
                print(f"\n[ESP32] {raw}")
                continue
            f = parse_frame(raw)
            if f is None:
                continue

            buf.append(f)
            frame_count += 1
            if len(buf) < EXPECTED_FRAMES or (frame_count % step_frames != 0):
                continue

            X = np.asarray(buf, dtype=np.float64)
            label, conf, top3 = predict_window(bundle, X)

            bar = "#" * int(conf * 20) + "-" * (20 - int(conf * 20))
            sys.stdout.write(f"\r  Live: {label:<14} [{bar}] {conf*100:5.1f}%  ({top3[1][0]} {top3[1][1]*100:4.1f}%)   ")
            sys.stdout.flush()

            recent_preds.append(label if conf >= conf_thresh else "idle")

            if len(recent_preds) == smooth_k:
                top_lbl, votes = Counter(recent_preds).most_common(1)[0]
                now = time.time()
                if top_lbl != "idle" and votes >= max(2, smooth_k - 1):
                    if top_lbl != last_spoken or (now - last_spoken_t) >= cooldown_s:
                        print(f"\n>>> DETECTED SIGN: {top_lbl.upper()}  (conf {conf*100:.1f}%)")
                        last_spoken = top_lbl
                        last_spoken_t = now
                elif top_lbl == "idle" and votes == smooth_k:
                    last_spoken = None
    except KeyboardInterrupt:
        print("\nStopped live prediction.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/nsl_model.joblib")
    ap.add_argument("--port", default=None, help="Serial port, e.g. /dev/ttyUSB0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--mode", choices=["triggered", "continuous"], default="triggered")
    ap.add_argument("--conf", type=float, default=0.65, help="Minimum confidence threshold")
    ap.add_argument("--step", type=int, default=10, help="Continuous mode step size in frames (10 = 0.2s)")
    ap.add_argument("--smooth", type=int, default=3, help="Continuous mode majority vote window")
    ap.add_argument("--cooldown", type=float, default=2.0, help="Seconds before repeating same sign")
    ap.add_argument("--no-auto-zero", action="store_true", help="Skip auto 'z' before triggered takes")
    ap.add_argument("--skip-cal", action="store_true", help="Skip startup calibration (only if glove stayed calibrated)")
    ap.add_argument("--simulate", default=None, help="Run offline test on a single CSV file")
    args = ap.parse_args()

    if not os.path.exists(args.model):
        raise SystemExit(f"Model not found at {args.model}. Run `python3 train_and_benchmark.py` first.")

    bundle = joblib.load(args.model)
    print(f"Loaded {bundle['model_name']} | {len(bundle['classes'])} signs | "
          f"LOPO macro-F1={bundle['lopo_macro_f1']:.3f} | despike={bundle['despike']}")

    if args.simulate:
        run_simulate(bundle, args.simulate)
        return

    try:
        import serial  # noqa: F401
    except ImportError:
        raise SystemExit("pyserial not installed. Run: pip install pyserial")

    ser = connect_serial(args.port, args.baud)
    try:
        if not args.skip_cal:
            run_interactive_calibration(ser)
        if args.mode == "triggered":
            run_triggered(bundle, ser, args.conf, auto_zero=not args.no_auto_zero)
        else:
            run_continuous(bundle, ser, args.conf, args.step, args.smooth, args.cooldown)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped by user.")
    except (LinkLost, HardwareFault) as e:
        print(f"\n[ERROR] {e}")
    finally:
        try:
            ser.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()