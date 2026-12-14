#!/usr/bin/env python3
"""
Real-Time NSL Sign Predictor for the ESP32 Data Glove.

Usage:
  1) Triggered live mode (exact 3s match to training):
       python3 live_predict.py --port /dev/ttyUSB0 --mode triggered
  2) Continuous real-time sliding window (50 Hz stream):
       python3 live_predict.py --port /dev/ttyUSB0 --mode continuous
  3) Offline test on a saved CSV:
       python3 live_predict.py --simulate dataset/hariyo/aayush/S01_sample_001.csv
"""
import os
import sys
import glob
import time
import argparse
from collections import Counter, deque

import joblib
import numpy as np
import pandas as pd

from nsl_features import COLS, EXPECTED_FRAMES, extract_features


def auto_detect_port():
    candidates = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    return candidates[0] if candidates else None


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


def send_rezero(ser):
    ser.reset_input_buffer()
    ser.write(b"z\n")
    ser.flush()
    deadline = time.time() + 2.5
    while time.time() < deadline:
        raw = ser.readline().decode("utf-8", errors="ignore").strip()
        if not raw:
            continue
        if "OK" in raw or "ZERO" in raw.upper() or "REZERO" in raw.upper():
            return raw
        if "HEALTH_FAIL" in raw or "WARN:" in raw:
            print(f"  [ESP32] {raw}")
    return "done"


def run_simulate(bundle, csv_path):
    df = pd.read_csv(csv_path)
    X = df[COLS].to_numpy(dtype=np.float64)
    t0 = time.perf_counter()
    label, conf, top3 = predict_window(bundle, X)
    ms = (time.perf_counter() - t0) * 1000.0
    print(f"\nFile:       {csv_path}")
    print(f"Predicted:  {label} ({conf*100:.1f}%)  [{ms:.2f} ms]")
    print(f"Top-3:      {format_top3(top3)}")


def run_triggered(bundle, ser, conf_thresh, auto_zero):
    print("\n=== TRIGGERED MODE (exact match to 3s training recordings) ===")
    print("Commands: [ENTER] = record 3s & predict | 'z' = re-zero | 'r' = recalibrate | 'q' = quit\n")
    while True:
        cmd = input("Press ENTER to sign (or z/r/q): ").strip().lower()
        if cmd == "q":
            break
        if cmd == "z":
            print("  Hold hand FLAT and STILL...")
            print(f"  Re-zero: {send_rezero(ser)}")
            continue
        if cmd == "r":
            ser.write(b"r\n")
            ser.flush()
            print("  Sent 'r' to ESP32 (follow your glove calibration sequence).")
            continue

        if auto_zero:
            print("  Hold hand FLAT and STILL (auto re-zero)...")
            send_rezero(ser)
        else:
            ser.reset_input_buffer()

        print("  >>> PERFORM SIGN NOW (3.0s)...")
        frames = []
        t_start = time.time()
        while len(frames) < EXPECTED_FRAMES and (time.time() - t_start) < 6.0:
            raw = ser.readline().decode("utf-8", errors="ignore")
            if "WARN:" in raw:
                print(f"  [ESP32] {raw.strip()}")
                continue
            f = parse_frame(raw)
            if f is not None:
                frames.append(f)

        if len(frames) < EXPECTED_FRAMES:
            print(f"  [Timeout] Only received {len(frames)}/{EXPECTED_FRAMES} frames.")
            continue

        X = np.asarray(frames, dtype=np.float64)
        t0 = time.perf_counter()
        label, conf, top3 = predict_window(bundle, X)
        ms = (time.perf_counter() - t0) * 1000.0

        status = label.upper() if conf >= conf_thresh else f"UNCERTAIN (best: {label})"
        print(f"  ==> {status}  [{conf*100:.1f}% | {ms:.1f} ms]")
        print(f"      Top-3: {format_top3(top3)}\n")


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
    print("Filling initial 3-second buffer...")
    try:
        while True:
            raw = ser.readline().decode("utf-8", errors="ignore")
            if "WARN:" in raw:
                print(f"\n[ESP32] {raw.strip()}")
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
        import serial
    except ImportError:
        raise SystemExit("pyserial not installed. Run: pip install pyserial")

    port = args.port or auto_detect_port()
    if not port:
        raise SystemExit("No serial port found (/dev/ttyUSB* or /dev/ttyACM*). Specify with --port.")

    print(f"Connecting to {port} @ {args.baud} baud...")
    with serial.Serial(port, args.baud, timeout=1.0) as ser:
        time.sleep(1.5)
        if args.mode == "triggered":
            run_triggered(bundle, ser, args.conf, auto_zero=not args.no_auto_zero)
        else:
            run_continuous(bundle, ser, args.conf, args.step, args.smooth, args.cooldown)


if __name__ == "__main__":
    main()