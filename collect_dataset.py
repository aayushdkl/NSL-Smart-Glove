#!/usr/bin/env python3
"""
NSL glove data collector, v2 (use with glove_firmware_v2.ino).

What changed vs the old collector
  * Calibration is VALIDATED, not just accepted:
      Step 1: every sensor's accelLsb must be ~4096 (wrong range => rejected)
      Step 2: every gyroLsb must be the +/-2000 dps scale (16.4) (noise estimates => rejected)
      Step 4: every finger's close angle must be plausible
    After 3 rejects of one step you may type FORCE to continue anyway.
  * 'S' / 'z' go through the firmware's HEALTH CHECK. If a sensor fails, nothing is recorded.
  * ENTER now auto re-zeroes (hold the hand flat for ~1.5 s), then records. No more
    forgetting 'z', and every sample starts with a health check.
  * Every take is checked: wrist |a| must be ~1 g, no frozen finger channel, no WARN lines
    from the firmware. Bad takes are discarded; mild issues are saved and flagged.
  * Sample numbers use max+1 (the old count+1 could OVERWRITE files, e.g. a folder numbered
    010..020 has 11 files so the next one became 012). Files are opened with mode 'x'.
  * dataset/sessions.csv (one row per calibration) and dataset/sample_log.csv (one row per
    sample, with QC metrics + session_id) let you group/filter by session later.
  * Typing 'c' at the label prompt no longer creates a folder called 'c'.
  * 'd' prints a hardware diagnostic (WHO_AM_I, range registers, live |a|).
  * Refuses to start if another program has the serial port open (unless you confirm).

Commands at the record prompt:  ENTER=record  z=re-zero  r=recalibrate  c=change label
                                p=change person  d=diagnostics  q=quit
"""
import csv
import glob
import os
import re
import time
from datetime import datetime

import numpy as np
import serial

try:
    import termios
    _TERMIOS_ERRORS = (termios.error,)
except ImportError:  # not Linux/macOS
    _TERMIOS_ERRORS = ()

# --- CONFIG ---
PORT = "/dev/ttyUSB0"   # falls back to any ttyUSB*/ttyACM*
BAUD = 115200
SAMPLE_RATE_HZ = 50
RECORD_SECONDS = 3.0
WINDOW_FRAMES = int(SAMPLE_RATE_HZ * RECORD_SECONDS)  # 150
NUM_FEATURES = 13
DATASET_DIR = "dataset"
SUBJECTS_FILE = os.path.join(DATASET_DIR, "subjects.csv")
SESSIONS_FILE = os.path.join(DATASET_DIR, "sessions.csv")
SAMPLE_LOG = os.path.join(DATASET_DIR, "sample_log.csv")
EVENT_LOG = os.path.join(DATASET_DIR, "serial_events.log")

AUTO_REZERO = True            # ENTER = hold flat ~1.5 s, health-check + re-zero, then record
AUTO_REZERO_SETTLE_S = 1.0    # time to get the hand flat/still before the re-zero

# --- Robustness settings ---
STALL_TIMEOUT_S = 1.5
RECORD_GRACE_S = 3.0
STEP_GRACE_S = 6.0
STEP_MAX_TIMEOUTS = 2
STEP_MAX_REJECTS = 3          # rejected calibrations of one step before FORCE is offered
READY_TIMEOUT_S = 6.0
MAX_READY_TRIES = 3
REZERO_TIMEOUT_S = 4.0
MAX_REZERO_TRIES = 3
MAX_FAILED_TAKES = 2          # consecutive stalled recordings before the link is reset
MAX_HARD_TAKES = 2            # consecutive QC-rejected takes before forcing a recalibration

# --- Calibration sanity limits (firmware v2: +/-8 g, +/-2000 dps) ---
EXPECTED_GYRO_LSB = 16.4
GYRO_LSB_TOL = 1.0
ACCEL_LSB_RANGE = (3280.0, 4920.0)       # 4096 +/- ~20 %# pinky, ring, middle, index, thumb (thumb curls less relative to the wrist)
MIN_CLOSE_ANGLE_DEG = [90.0, 90.0, 90.0, 90.0, 60.0]
MAX_CLOSE_ANGLE_DEG = 285.0

# --- Per-take QC limits ---
WRIST_G_RANGE = (0.6, 1.6)    # median wrist |a| in g; ~4.0 means the 4x range fault
GYRO_CLIP_DPS = 1900.0        # +/-2000 dps range clips at ~1998
JUMP_PCT = 30.0
MAX_JUMPS_OK = 3              # more than this (>30 %/frame) is flagged, not rejected
CLIP_FRAC_OK = 0.02

FINGER_NAMES = ["pinky", "ring", "middle", "index", "thumb"]
SENSOR_NAMES = FINGER_NAMES + ["wrist"]
HEADER = [
    "pinky", "ring", "middle", "index", "thumb",
    "pitch", "roll", "wax", "way", "waz", "wgx", "wgy", "wgz"
]


class LinkLost(Exception):
    """The glove stopped answering; the serial link needs to be reopened."""


class HardwareFault(Exception):
    """The glove answers, but a sensor fails its health check (wiring/power/chip)."""


LINK_ERRORS = (serial.SerialException, LinkLost) + _TERMIOS_ERRORS


def log_event(msg):
    try:
        os.makedirs(DATASET_DIR, exist_ok=True)
        with open(EVENT_LOG, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')}  {msg}\n")
    except OSError:
        pass


def append_csv_row(path, header, row):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


# =========================================================
# Subject management
# =========================================================
def load_subjects():
    subjects = {}
    if os.path.exists(SUBJECTS_FILE):
        with open(SUBJECTS_FILE, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                subjects[row["subject_id"]] = {
                    "name": row.get("name", ""),
                    "created": row.get("created", ""),
                }
    return subjects


def save_subjects(subjects):
    os.makedirs(DATASET_DIR, exist_ok=True)
    with open(SUBJECTS_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["subject_id", "name", "created"])
        for sid in sorted(subjects):
            writer.writerow([sid, subjects[sid]["name"], subjects[sid]["created"]])


def clean_subject_id(raw):
    return re.sub(r"[^A-Z0-9\-]", "", raw.strip().upper())


def safe_folder_name(name):
    return re.sub(r"[^\w\-]", "", name.strip().replace(" ", "_"))


def person_folder(subjects, sid):
    name = subjects[sid]["name"]
    return (safe_folder_name(name) if name else "") or sid


def next_auto_id(subjects):
    nums = []
    for sid in subjects:
        m = re.fullmatch(r"S(\d+)", sid)
        if m:
            nums.append(int(m.group(1)))
    return f"S{(max(nums) + 1) if nums else 1:02d}"


def rename_person_folders(old_folder, new_folder):
    if old_folder == new_folder or not os.path.isdir(DATASET_DIR):
        return
    for label in os.listdir(DATASET_DIR):
        label_dir = os.path.join(DATASET_DIR, label)
        old = os.path.join(label_dir, old_folder)
        new = os.path.join(label_dir, new_folder)
        if not (os.path.isdir(label_dir) and os.path.isdir(old)):
            continue
        os.makedirs(new, exist_ok=True)
        for fname in os.listdir(old):
            dst = os.path.join(new, fname)
            if not os.path.exists(dst):
                os.rename(os.path.join(old, fname), dst)
        if not os.listdir(old):
            os.rmdir(old)


def select_subject(subjects):
    print("\n" + "=" * 60)
    print("SELECT SUBJECT")
    print("-" * 60)
    if subjects:
        print("  Existing subjects:")
        for sid in sorted(subjects):
            name = subjects[sid]["name"] or "(no name)"
            print(f"    {sid}  -  {name}")
    else:
        print("  No subjects registered yet.")
    print("=" * 60)

    auto_id = next_auto_id(subjects)
    while True:
        raw = input(f"Enter subject ID (e.g., S01) or press ENTER for {auto_id}: ")
        sid = clean_subject_id(raw) if raw.strip() else auto_id
        if sid:
            break
        print("  Invalid ID. Use letters, digits or '-' only.")

    if sid in subjects:
        name = subjects[sid]["name"] or "(no name)"
        print(f"  Using existing subject {sid} ({name}).")
        if not subjects[sid]["name"]:
            new_name = input("  Add a name for this subject? (optional, ENTER to skip): ").strip()
            if new_name:
                old_folder = person_folder(subjects, sid)
                subjects[sid]["name"] = new_name
                save_subjects(subjects)
                rename_person_folders(old_folder, person_folder(subjects, sid))
    else:
        name = input(f"  Name for new subject {sid} (optional, ENTER to skip): ").strip()
        subjects[sid] = {
            "name": name,
            "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        save_subjects(subjects)
        print(f"  Registered new subject {sid}.")

    return sid


def count_samples(person_dir, subject_id):
    if not os.path.isdir(person_dir):
        return 0
    prefix = f"{subject_id}_sample_"
    return len([f for f in os.listdir(person_dir)
                if f.startswith(prefix) and f.endswith(".csv")])


def next_sample_number(person_dir, subject_id):
    """Highest existing sample number + 1 (NOT the file count: counting overwrote files
    whenever numbering had gaps or started above 001)."""
    if not os.path.isdir(person_dir):
        return 1
    pat = re.compile(rf"^{re.escape(subject_id)}_sample_(\d+)\.csv$")
    nums = []
    for fname in os.listdir(person_dir):
        m = pat.match(fname)
        if m:
            nums.append(int(m.group(1)))
    return (max(nums) + 1) if nums else 1


# =========================================================
# Serial connection
# =========================================================
def find_port():
    if os.path.exists(PORT):
        return PORT
    candidates = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    return candidates[0] if candidates else None


def other_port_users(port):
    """Other processes (of your user) that have the port open."""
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


def connect():
    """Open the serial port, waiting for it to (re)appear. Opening toggles DTR/RTS,
    which reboots the ESP32, so the glove must be re-calibrated after every connect."""
    attempt = 0
    while True:
        port = find_port()
        if port:
            try:
                ser = serial.Serial(port, BAUD, timeout=1, write_timeout=2)
                break
            except serial.SerialException as e:
                msg = f"could not open {port}: {e}"
        else:
            msg = f"{PORT} not found"
        if attempt % 5 == 0:
            print(f"  [LINK] {msg}; retrying (Ctrl+C to quit)...")
        attempt += 1
        time.sleep(1)

    time.sleep(2)  # let the ESP32 finish booting
    try:
        ser.reset_input_buffer()
    except LINK_ERRORS:
        pass
    log_event(f"connected {port}")

    users = other_port_users(port)
    if users:
        names = ", ".join(f"{name} (PID {pid})" for pid, name in users)
        print(f"  [WARNING] {port} is also open in: {names}")
        print("            Two programs reading one port steal each other's bytes, which")
        print("            corrupts lines and breaks recordings. Close them first.")
        log_event(f"port also open in: {names}")
        if input("  Continue anyway? [y/N]: ").strip().lower() != "y":
            try:
                ser.close()
            except Exception:
                pass
            raise SystemExit("Aborted: close the other program and run again.")
    return ser


# =========================================================
# Serial helpers
# =========================================================
def read_line(ser):
    return ser.readline().decode("utf-8", errors="ignore").strip()


def parse_line(line):
    parts = line.strip().split(",")
    if len(parts) != NUM_FEATURES:
        return None
    try:
        return [float(x) for x in parts]
    except ValueError:
        return None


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
    """Return a list of reasons to reject a calibration step the firmware accepted."""
    bad = []
    if cmd_char == "1":
        vals = _nums(ok_line, "accelLsb")
        if len(vals) != len(SENSOR_NAMES):
            bad.append("could not read accelLsb for all 6 sensors")
        for name, v in zip(SENSOR_NAMES, vals):
            if not ACCEL_LSB_RANGE[0] <= v <= ACCEL_LSB_RANGE[1]:
                bad.append(f"{name}: accelLsb={v:.0f} (want ~4096, i.e. the +/-8 g range)")
    elif cmd_char == "2":
        vals = _nums(ok_line, "gyroLsb")
        if len(vals) != len(SENSOR_NAMES):
            bad.append("could not read gyroLsb for all 6 sensors")
        for name, v in zip(SENSOR_NAMES, vals):
            if abs(v - EXPECTED_GYRO_LSB) > GYRO_LSB_TOL:
                bad.append(f"{name}: gyroLsb={v:g} (want {EXPECTED_GYRO_LSB:g}, the +/-2000 dps range)")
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


# (command char, title, instruction, OK prefix, RETRY prefix, duration in seconds)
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


def run_interactive_calibration(ser):
    """4-step calibration with validation. Returns a dict of the firmware's answers.
    Raises LinkLost (no answers) or HardwareFault (sensors fail the health check)."""
    ser.reset_input_buffer()
    ser.write(b"c\n")
    time.sleep(0.2)
    ser.reset_input_buffer()

    cal_info = {"step1": "", "step2": "", "step3": "", "step4": "", "fw": "", "forced": ""}

    for cmd_char, title, instruction, ok_prefix, retry_prefix, duration in CAL_STEPS:
        timeouts = 0
        rejects = 0
        while True:
            print("\n" + "=" * 60)
            print(title)
            print("-" * 60)
            print(f"  {instruction}")
            print("=" * 60)
            input("Press ENTER when you are ready for the 3-second countdown...")

            countdown(3)
            ser.reset_input_buffer()
            ser.write(f"{cmd_char}\n".encode())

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
                    log_event(f"unexpected line during cal step {cmd_char}: {line!r}")
            else:
                timeouts += 1
                log_event(f"cal step {cmd_char} timed out ({timeouts}/{STEP_MAX_TIMEOUTS})")
                print(f"\n  [TIMEOUT] No valid answer from the glove for step {cmd_char} "
                      f"within {duration + STEP_GRACE_S:g}s.")
                if timeouts >= STEP_MAX_TIMEOUTS:
                    raise LinkLost(f"calibration step {cmd_char} timed out {timeouts} times")
                print("  Let's redo this step.")
                continue

            if not passed:
                continue  # glove asked for a retry

            bad = calibration_problems(cmd_char, ok_line)
            if bad:
                rejects += 1
                log_event(f"cal step {cmd_char} REJECTED ({rejects}): {'; '.join(bad)} | {ok_line}")
                print("\n  [CAL REJECTED] The glove accepted this step, but the numbers are not trustworthy:")
                for b in bad:
                    print(f"    - {b}")
                if rejects >= STEP_MAX_REJECTS:
                    print("\n  This keeps failing, so it is probably hardware (loose wire, bad power,")
                    print("  or a sensor stuck in the wrong range). Press 'd' at the record prompt")
                    print("  later for diagnostics, or reseat the wiring now.")
                    if input("  Type FORCE to continue anyway, or just ENTER to retry: ").strip().upper() == "FORCE":
                        log_event(f"cal step {cmd_char} FORCED past: {'; '.join(bad)}")
                        cal_info["forced"] += f"step{cmd_char};"
                        cal_info["step" + cmd_char] = ok_line
                        break
                    rejects = 0
                else:
                    print("  Let's redo this step.")
                continue

            cal_info["step" + cmd_char] = ok_line
            break

    print("\n" + "=" * 60)
    print("CALIBRATION COMPLETE!")
    print("  Open your hand FLAT and relaxed (palm down) and keep it still.")
    print("=" * 60)
    input("Press ENTER to start live sensor streaming (runs a sensor health check)...")

    last_reason = "no answer"
    for attempt in range(MAX_READY_TRIES):
        ser.reset_input_buffer()
        ser.write(b"S\n")
        deadline = time.time() + READY_TIMEOUT_S
        fail = None
        while time.time() < deadline:
            line = read_line(ser)
            if line.startswith("READY"):
                m = re.search(r"fw=(\S+)", line)
                cal_info["fw"] = m.group(1) if m else ""
                print(f"Glove is LIVE and streaming at {SAMPLE_RATE_HZ} Hz! (firmware {cal_info['fw'] or '?'})\n")
                return cal_info
            if line.startswith("HEALTH_FAIL"):
                fail = line
                break
            if line and parse_line(line) is None:
                print(f"  [ESP32] {line}")
        if fail:
            last_reason = fail
            log_event(f"S: {fail}")
            print(f"  [HEALTH CHECK FAILED] {fail}")
            if attempt < MAX_READY_TRIES - 1:
                input("  Hold your hand FLAT and STILL, then press ENTER to retry...")
        else:
            last_reason = "no READY"
            print("  [TIMEOUT] No READY from the glove; sending 'S' again...")
    if last_reason.startswith("HEALTH_FAIL"):
        raise HardwareFault(last_reason)
    raise LinkLost("glove never answered READY")


def rezero_and_resume(ser):
    """Send 'z' and wait for the firmware's explicit answer. Returns True on success.
    (The old version slept and guessed, and could re-send 'S' in the middle of a recording.)"""
    for attempt in range(MAX_REZERO_TRIES):
        ser.reset_input_buffer()
        ser.write(b"z\n")
        deadline = time.time() + REZERO_TIMEOUT_S
        reason = None
        while time.time() < deadline:
            line = read_line(ser)
            if not line:
                continue
            if line == "REZEROED":
                ser.reset_input_buffer()
                print("  Re-zeroed flat hand baseline (sensor health OK).")
                return True
            if line.startswith(("HEALTH_FAIL", "REZERO_FAIL")):
                reason = line
                break
            if "CAL_MODE" in line:
                raise LinkLost("glove rebooted (CAL_MODE) during re-zero")
            if parse_line(line) is None:
                print(f"  [ESP32] {line}")
        if reason:
            log_event(f"z: {reason}")
            print(f"  [HEALTH CHECK FAILED] {reason}")
        else:
            print("  [TIMEOUT] No answer to the re-zero command.")
        if attempt < MAX_REZERO_TRIES - 1:
            input("  Hold your hand FLAT and STILL, then press ENTER to retry...")
    return False


def run_diagnostics(ser):
    ser.reset_input_buffer()
    ser.write(b"D\n")
    deadline = time.time() + 8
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
        print("  (no complete answer; is the v2 firmware flashed?)")
    print("  -------------------------")
    print("  Healthy: who=0x68, accelReg=0x10, gyroReg=0x18, |a| about 1.00g for all six.")
    log_event("diagnostics requested")
    ser.reset_input_buffer()


def record_window(ser):
    """Record WINDOW_FRAMES frames. Returns (frames, status); status is 'ok', 'stalled',
    'cal_mode' or 'warn' (the firmware reported a sensor problem during the take)."""
    frames = []
    start_time = time.time()
    last_frame_time = start_time

    while len(frames) < WINDOW_FRAMES:
        now = time.time()
        if now - last_frame_time > STALL_TIMEOUT_S:
            print(f"\n  [ERROR] Stream stalled at {len(frames)}/{WINDOW_FRAMES} frames "
                  f"(no valid data for {STALL_TIMEOUT_S:g}s).")
            log_event(f"recording stalled at {len(frames)}/{WINDOW_FRAMES}")
            return frames, "stalled"
        if now - start_time > RECORD_SECONDS + RECORD_GRACE_S:
            print(f"\n  [ERROR] Recording timed out at {len(frames)}/{WINDOW_FRAMES} frames.")
            log_event(f"recording timed out at {len(frames)}/{WINDOW_FRAMES}")
            return frames, "stalled"

        raw = read_line(ser)
        if not raw:
            continue

        row = parse_line(raw)
        if row is not None:
            frames.append(row)
            last_frame_time = time.time()
        else:
            print(f"  [ESP32] {raw}")
            log_event(f"non-CSV line while recording: {raw!r}")
            if "CAL_MODE" in raw:
                log_event("ESP32 reported CAL_MODE (reboot?) while recording")
                return frames, "cal_mode"
            if raw.startswith("WARN:"):
                return frames, "warn"

    return frames, "ok"


def analyze_take(frames):
    """QC for one recording. Returns (hard, soft, metrics).
    hard = reasons to discard the take; soft = flags saved with the sample."""
    f = np.asarray(frames, dtype=float)
    hard, soft = [], []
    if not np.isfinite(f).all():
        hard.append("non-finite values in the data")
        return hard, soft, {"wrist_a_med": float("nan"), "jumps": -1, "clip_frac": float("nan")}

    fingers = f[:, :5]
    a_med = float(np.median(np.linalg.norm(f[:, 7:10], axis=1)))
    clip_frac = float((np.abs(f[:, 10:13]).max(axis=1) >= GYRO_CLIP_DPS).mean())
    jumps = int((np.abs(np.diff(fingers, axis=0)) > JUMP_PCT).sum())
    frozen = [FINGER_NAMES[i] for i in range(5)
              if fingers[:, i].std() < 1e-6 and 0.5 < fingers[:, i].mean() < 99.5]

    if not WRIST_G_RANGE[0] <= a_med <= WRIST_G_RANGE[1]:
        hard.append(f"wrist |a| median is {a_med:.2f} g (should be ~1 g; ~4 g = the 4x range fault)")
    if frozen:
        hard.append("frozen finger channel(s): " + ", ".join(frozen))
    if jumps > MAX_JUMPS_OK:
        soft.append(f"jumps={jumps}")
    if clip_frac > CLIP_FRAC_OK:
        soft.append(f"gyro_clip={clip_frac:.0%}")
    return hard, soft, {"wrist_a_med": a_med, "jumps": jumps, "clip_frac": clip_frac}


# =========================================================
# Main
# =========================================================
def main():
    os.makedirs(DATASET_DIR, exist_ok=True)
    subjects = load_subjects()
    subject_id = select_subject(subjects)

    def tag_of(sid):
        n = subjects[sid]["name"]
        return f"{sid} ({n})" if n else sid

    def open_label_session(lbl):
        save_dir = os.path.join(DATASET_DIR, lbl, person_folder(subjects, subject_id))
        os.makedirs(save_dir, exist_ok=True)
        existing = count_samples(save_dir, subject_id)
        print(f"\nRecording '{lbl}' for {tag_of(subject_id)} (already have {existing} samples).")
        print(f"Saving to: {save_dir}")
        print("Commands:")
        mode = "auto re-zero, then record" if AUTO_REZERO else "record"
        print(f"  [Enter] = {mode} {RECORD_SECONDS:g}s ({WINDOW_FRAMES} frames)")
        print("  'z' = re-zero + health check   'r' = recalibrate   'c' = change label")
        print("  'p' = change person            'd' = diagnostics   'q' = quit")
        return save_dir

    ser = None
    need_cal = True
    label = None
    save_dir = None
    failed_takes = 0
    hard_takes = 0
    hw_faults = 0
    session_id = ""

    try:
        print("\nConnecting...")
        ser = connect()
        print(f"Connected to {ser.port}.")

        while True:
            try:
                if need_cal:
                    cal = run_interactive_calibration(ser)
                    need_cal = False
                    failed_takes = hard_takes = 0
                    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
                    append_csv_row(
                        SESSIONS_FILE,
                        ["session_id", "started", "subject_id", "firmware",
                         "step1", "step2", "step4", "forced_steps"],
                        [session_id, datetime.now().isoformat(timespec="seconds"), subject_id,
                         cal["fw"], cal["step1"], cal["step2"], cal["step4"], cal["forced"]])
                    log_event(f"session {session_id} subject {subject_id} fw {cal['fw']}")
                    if label is not None:
                        save_dir = open_label_session(label)

                if label is None:
                    entered = input(f"\n[{tag_of(subject_id)}] Enter NSL sign label (e.g., namaste, ka, idle), "
                                    f"'p' = change person, or 'quit': ").strip().lower()
                    if entered in ("quit", "q"):
                        break
                    if not entered:
                        continue
                    if entered == "p":
                        subject_id = select_subject(subjects)
                        print("\nNew person: the glove must be re-calibrated for them.")
                        need_cal = True
                        continue
                    if len(entered) < 2:
                        print("  Labels need at least 2 characters ('c', 'z', 'r' are record-prompt commands).")
                        continue
                    label = entered
                    save_dir = open_label_session(label)
                    continue

                nxt = next_sample_number(save_dir, subject_id)
                cmd = input(f"\n[{subject_id} | {label} #{nxt}] "
                            f"Press ENTER to record (or z/r/c/p/d/q): ").strip().lower()
                if cmd in ("q", "quit"):
                    break
                if cmd == "c":
                    label = None
                    continue
                if cmd == "p":
                    subject_id = select_subject(subjects)
                    print("\nNew person: the glove must be re-calibrated for them.")
                    need_cal = True
                    continue
                if cmd == "r":
                    need_cal = True
                    continue
                if cmd == "d":
                    run_diagnostics(ser)
                    continue
                if cmd == "z":
                    if not rezero_and_resume(ser):
                        raise HardwareFault("re-zero health check failed 3 times")
                    continue
                if cmd:
                    print(f"  Unknown command '{cmd}'. Press ENTER alone to record.")
                    continue

                # ---- record ----
                if AUTO_REZERO:
                    print("  Hold your hand FLAT and STILL...")
                    time.sleep(AUTO_REZERO_SETTLE_S)
                    if not rezero_and_resume(ser):
                        raise HardwareFault("re-zero health check failed 3 times")

                time.sleep(0.1)
                ser.reset_input_buffer()
                read_line(ser)  # discard partial frame

                print(f"  RECORDING ({RECORD_SECONDS:g}s)... PERFORM SIGN NOW!\a", flush=True)
                frames, status = record_window(ser)

                if status == "cal_mode":
                    print("  [ERROR] The glove rebooted into CAL_MODE. Sample discarded; "
                          "re-calibrating now.")
                    need_cal = True
                    continue
                if status == "warn":
                    print("  Sample discarded: the glove reported a sensor problem during the take.")
                    print("  (The next take re-checks the sensors automatically.)")
                    continue
                if status != "ok":
                    failed_takes += 1
                    print("  Sample discarded. Check glove wiring/USB and try again.")
                    if failed_takes >= MAX_FAILED_TAKES:
                        raise LinkLost(f"{failed_takes} failed recordings in a row")
                    continue
                failed_takes = 0

                hard, soft, met = analyze_take(frames)
                if hard:
                    hard_takes += 1
                    print("  Sample DISCARDED by QC:")
                    for h in hard:
                        print(f"    - {h}")
                    log_event(f"take discarded by QC: {'; '.join(hard)}")
                    if hard_takes >= MAX_HARD_TAKES:
                        print("  Two bad takes in a row: re-calibrating.")
                        need_cal = True
                    continue
                hard_takes = 0

                # Save (mode 'x' never overwrites; retry with the next number if needed)
                while True:
                    num = next_sample_number(save_dir, subject_id)
                    filepath = os.path.join(save_dir, f"{subject_id}_sample_{num:03d}.csv")
                    try:
                        with open(filepath, "x", newline="") as fh:
                            writer = csv.writer(fh)
                            writer.writerow(HEADER)
                            writer.writerows(frames)
                        break
                    except FileExistsError:
                        continue

                append_csv_row(
                    SAMPLE_LOG,
                    ["timestamp", "session_id", "subject_id", "label", "file",
                     "wrist_a_med", "jumps", "gyro_clip_frac", "flags"],
                    [datetime.now().isoformat(timespec="seconds"), session_id, subject_id, label,
                     filepath, f"{met['wrist_a_med']:.3f}", met["jumps"],
                     f"{met['clip_frac']:.3f}", ";".join(soft)])

                max_fingers = [max(row[i] for row in frames) for i in range(5)]
                pitches = [row[5] for row in frames]
                rolls = [row[6] for row in frames]
                print(f"  Saved {filepath} ({WINDOW_FRAMES} frames)")
                print(f"  Peak bends (%) -> Pinky:{max_fingers[0]:.0f} Ring:{max_fingers[1]:.0f} "
                      f"Mid:{max_fingers[2]:.0f} Index:{max_fingers[3]:.0f} Thumb:{max_fingers[4]:.0f}")
                print(f"  Wrist range    -> Pitch:[{min(pitches):.0f}°, {max(pitches):.0f}°] "
                      f"Roll:[{min(rolls):.0f}°, {max(rolls):.0f}°]   wrist|a|={met['wrist_a_med']:.2f}g")
                if soft:
                    print("  Flags (saved anyway): " + ", ".join(soft))

            except HardwareFault as e:
                hw_faults += 1
                print(f"\n  [HARDWARE] {e}")
                print("  A sensor keeps failing its health check. Likely causes: a loose I2C/power wire,")
                print("  a sagging 3.3 V rail, or a bad/clone MPU6050 (the ring finger sensor reported")
                print("  19015 counts/g in an earlier session, which is not a valid +/-8 g reading).")
                print("  Press 'd' after re-calibrating to see which sensor is wrong.")
                log_event(f"hardware fault: {e}")
                if hw_faults >= 2:
                    if input("  Second hardware fault. Quit to fix the glove? [Y/n]: ").strip().lower() != "n":
                        break
                need_cal = True

            except LINK_ERRORS as e:
                print(f"\n  [LINK] {type(e).__name__}: {e}")
                print("  Serial link problem. Reconnecting now. This reboots the glove, so you'll "
                      "re-run the 4-step calibration (same person, same label).")
                log_event(f"link error: {type(e).__name__}: {e}")
                try:
                    ser.close()
                except Exception:
                    pass
                ser = connect()
                print(f"  [LINK] Reconnected to {ser.port}.")
                need_cal = True
                failed_takes = hard_takes = 0

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass
    print("Done.")


if __name__ == "__main__":
    main()