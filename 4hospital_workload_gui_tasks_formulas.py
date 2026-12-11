import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import sqlite3
from datetime import datetime
import csv
import threading
import serial
import time
import re
import os
import queue
import joblib
from collections import deque

import numpy as np

try:
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    PLOT_AVAILABLE = True
except ImportError:
    PLOT_AVAILABLE = False


# ============================================================
# SETTINGS
# ============================================================

DB_FILE = "hospital_workload.db"

# ESP32-S3 UNIFIED SERIAL SETTINGS (HR + HIP IMU + WRIST IMU)
SERIAL_PORT = "COM15"          # CHANGE THIS IF REQUIRED
BAUD_RATE = 115200

# Optional separate IMU port (set to None when using unified ESP32-S3 on SERIAL_PORT)
IMU_SERIAL_PORT = None
IMU_BAUD_RATE = 115200

# Activity-recognition model (LSTM) files - kept next to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, "best_har_lstm.keras")
SCALER_FILE = os.path.join(BASE_DIR, "scaler.pkl")
ENCODER_FILE = os.path.join(BASE_DIR, "label_encoder.pkl")

# Real-Time HAR Parameters (must match the trained model)
WINDOW_SIZE = 150              # 3.0 seconds at 50 Hz
NUM_FEATURES = 24              # orientation-proof features per sample
PREDICT_STRIDE = 25            # Update every 25 paired samples (0.5 s)
SMOOTHING_WINDOW = 2           # Smooth across the last 2 windows (1.0 s)
CONFIDENCE_THRESHOLD = 0.50    # Minimum confidence to update active label
MAX_GAP_S = 0.5                # Clear buffer if the stream stalls > 0.5 s
                               # (standalone script uses 0.15 s; the GUI shares
                               # the CPU with the screen, so it needs more room)
PAIR_MAX_SKEW_S = 0.10         # HIP and WRIST packets must arrive this close

# Stationary-hip rule: when the hips are still (hip bounce below the limit)
# moving activities are suppressed so that standing stays standing.
# Class names are the lower-case names from label_encoder.pkl.
HIP_BOUNCE_STILL = 0.025       # g
WRIST_SWING_MIN = 38.0         # below this, "sweeping" is also suppressed
STATIONARY_MOVING_CLASSES = {"walking", "pusing_trolly",
                             "pushing_wheelchair", "carring_equpment"}

# Display names for class labels (fixes spelling used in the training labels)
ACTIVITY_DISPLAY_NAMES = {
    "pusing_trolly": "Pushing trolley",
    "pushing_wheelchair": "Pushing wheelchair",
    "carring_equpment": "Carrying equipment",
}

UNKNOWN_ACTIVITY = "Unknown"

# Live BPM sampling interval
LIVE_SAMPLE_INTERVAL = 1.0     # seconds

# ---- Workload alerts (levels refer to the classification tables) ----
# EE levels : 0 Very Light, 1 Light, 2 Moderately Heavy, 3 Heavy,
#             4 Very Heavy, 5 Extremely Heavy
# CVL levels: 0 Very Low, 1 Relatively Low, 2 Medium, 3 Acceptable,
#             4 Conditionally Acceptable, 5 Not Acceptable
ALERT_WARN_EE_LEVEL = 3        # warning when EE is "Heavy" or higher
ALERT_CRIT_EE_LEVEL = 4        # danger  when EE is "Very Heavy" or higher
ALERT_WARN_CVL_LEVEL = 3       # warning when CVL is "Acceptable" or higher
ALERT_CRIT_CVL_LEVEL = 4       # danger  when CVL is "Conditionally Acc." +
ALERT_MIN_TASK_SECONDS = 30    # a running task must last this long before
                               # its (still changing) average can raise an alert
ALERT_HOLD_SECONDS = 20        # keep the alert of a finished task on screen
ALERT_BEEP = True              # sound when an alert starts or gets worse
ALERT_REPEAT_SECONDS = 30      # repeat the sound while in danger

# A new activity must last at least this long before it is treated as a
# new task. Shorter changes (ML flicker, brief movements) stay inside the
# task that was already running.
MIN_TASK_SECONDS = 10

# Results window totals: False = completed tasks only (matches the table),
# True = also include the task that is still running ("up to now").
INCLUDE_RUNNING_TASK_IN_TOTAL = False

# Manual activity override (Workload tab)
AUTO_ACTIVITY = "Auto (ML)"
DEFAULT_ACTIVITIES = ["Walking", "Standing", "Sitting", "Lifting",
                      "Pushing", "Pulling", "Cleaning", "Carrying"]


# ============================================================
# THEME
# ============================================================

FONT = "Segoe UI"

C = {
    "bg":        "#EEF2F1",   # window background (cool paper)
    "card":      "#FFFFFF",
    "border":    "#D5DEDC",
    "ink":       "#10262D",   # header / primary text
    "ink_soft":  "#1B3A44",
    "text":      "#1E2F35",
    "muted":     "#66797F",
    "primary":   "#0F766E",   # teal
    "primary_d": "#0B5C56",
    "primary_l": "#D7EFEB",
    "danger":    "#C2412D",
    "danger_d":  "#9F3322",
    "heart":     "#E4572E",
    "energy":    "#D98A12",
    "cvl_ok":    "#1F9D6B",
    "cvl_mid":   "#D98A12",
    "cvl_high":  "#C2412D",
    "zebra":     "#F6F9F8",
    "tab_idle":  "#DCE5E3",
    "pill_ok":   "#1F9D6B",
    "pill_bad":  "#C2412D",
    "pill_off":  "#51666D",

    # alert banner and table rows
    "alert_ok_bg":   "#DDF0E8",
    "alert_ok_fg":   "#14532D",
    "alert_warn_bg": "#F5B21B",
    "alert_warn_fg": "#3B2A00",
    "alert_crit_bg": "#C62828",
    "alert_crit_bg2": "#7F1414",
    "alert_crit_fg": "#FFFFFF",
    "row_warn":      "#FFF1CC",
    "row_crit":      "#FBD5CF",
}


# ============================================================
# GLOBAL SERIAL VARIABLES
# ============================================================

serial_connection = None
serial_thread = None
serial_running = False

latest_bpm = None

imu_connection = None
imu_running = False

har_running = False


# ============================================================
# REAL-TIME HAR FEATURE ENRICHMENT & PREDICTOR
# (orientation-proof model: 16 raw channels -> 24 features)
# ============================================================

def enrich_features(X_3d: np.ndarray) -> np.ndarray:
    """X_3d: (batch, time, 16) = Hip [ax ay az gx gy gz pitch roll]
    + Wrist [ax ay az gx gy gz pitch roll]  ->  (batch, time, 24)."""

    hip_acc_mag = np.linalg.norm(X_3d[:, :, 0:3], axis=2, keepdims=True)
    hip_gyr_mag = np.linalg.norm(X_3d[:, :, 3:6], axis=2, keepdims=True)
    wrist_acc_mag = np.linalg.norm(X_3d[:, :, 8:11], axis=2, keepdims=True)
    wrist_gyr_mag = np.linalg.norm(X_3d[:, :, 11:14], axis=2, keepdims=True)

    hip_acc_abs = np.abs(X_3d[:, :, 0:3])
    hip_gyr_abs = np.abs(X_3d[:, :, 3:6])
    wrist_acc_abs = np.abs(X_3d[:, :, 8:11])
    wrist_gyr_abs = np.abs(X_3d[:, :, 11:14])

    hip_pitch_dyn = np.abs(
        X_3d[:, :, 6:7] - np.mean(X_3d[:, :, 6:7], axis=1, keepdims=True))
    hip_roll_dyn = np.abs(
        X_3d[:, :, 7:8] - np.mean(X_3d[:, :, 7:8], axis=1, keepdims=True))
    wrist_pitch_dyn = np.abs(
        X_3d[:, :, 14:15] - np.mean(X_3d[:, :, 14:15], axis=1, keepdims=True))
    wrist_roll_dyn = np.abs(
        X_3d[:, :, 15:16] - np.mean(X_3d[:, :, 15:16], axis=1, keepdims=True))

    hip_bounce_ch = np.abs(
        hip_acc_mag - np.mean(hip_acc_mag, axis=1, keepdims=True))
    wrist_swing_ch = np.abs(
        wrist_gyr_mag - np.mean(wrist_gyr_mag, axis=1, keepdims=True))
    wrist_gyr_diff = np.abs(np.diff(
        wrist_gyr_mag, axis=1, prepend=wrist_gyr_mag[:, :1, :]))
    wrist_hip_ratio = wrist_gyr_mag / (hip_gyr_mag + 5.0)

    return np.concatenate([
        hip_acc_abs, hip_gyr_abs,
        wrist_acc_abs, wrist_gyr_abs,
        hip_acc_mag, hip_gyr_mag,
        wrist_acc_mag, wrist_gyr_mag,
        hip_pitch_dyn, hip_roll_dyn,
        wrist_pitch_dyn, wrist_roll_dyn,
        hip_bounce_ch, wrist_swing_ch,
        wrist_gyr_diff, wrist_hip_ratio
    ], axis=2)


def display_activity(name):
    """Readable activity name for the GUI, database and tables."""
    key = str(name).strip().lower()

    if key in ACTIVITY_DISPLAY_NAMES:
        return ACTIVITY_DISPLAY_NAMES[key]

    text = key.replace("_", " ").strip()
    return text[:1].upper() + text[1:]


def enlarge_rx_buffer(ser, size=65536):
    """Windows keeps only ~4 KB of incoming serial data by default.
    A short delay in the program would then lose packets."""
    try:
        ser.set_buffer_size(rx_size=size)
    except Exception:
        pass


class RealTimeHARPredictor:
    """Same logic as the standalone script, split in two parts so the
    serial reader stays fast:
      add_packet()  - pairing + buffering (cheap, runs in the reader)
      predict()     - features, scaler, LSTM, rules (heavy, own thread)"""

    def __init__(self):
        self.model = None
        self.scaler = None
        self.classes = []

        self.latest_hip = None
        self.latest_wrist = None
        self.hip_arrival_time = None
        self.wrist_arrival_time = None

        self.sample_buffer = deque(maxlen=WINDOW_SIZE)
        self.prob_history = deque(maxlen=SMOOTHING_WINDOW)
        self.samples_since_pred = 0
        self.last_pair_time = None

        self.current_activity = UNKNOWN_ACTIVITY.lower()
        self.current_confidence = 0.0

        # Diagnostics
        self.infer_ms = deque(maxlen=50)
        self.reset_stats()

    def reset_stats(self):
        self.stat_t0 = time.monotonic()
        self.stat_hip = 0
        self.stat_wrist = 0
        self.stat_pairs = 0
        self.stat_skew_drops = 0
        self.stat_gap_resets = 0

    def stats_report(self, interval=5.0):
        """One diagnostic line every `interval` seconds, else None."""

        dt = time.monotonic() - self.stat_t0

        if dt < interval:
            return None

        times = list(self.infer_ms)
        avg_ms = sum(times) / len(times) if times else 0.0

        text = (
            f"[HAR] last {dt:.0f}s: HIP {self.stat_hip / dt:.1f}/s | "
            f"WRIST {self.stat_wrist / dt:.1f}/s | "
            f"pairs {self.stat_pairs / dt:.1f}/s | "
            f"skew drops {self.stat_skew_drops} | "
            f"buffer resets {self.stat_gap_resets} | "
            f"inference {avg_ms:.0f} ms")

        self.reset_stats()
        return text

    def set_artifacts(self, model, scaler, label_encoder):
        # classes first, model last: the reader thread checks `model`
        self.classes = [str(c).strip().lower()
                        for c in label_encoder.classes_]
        self.scaler = scaler
        self.model = model

    def reset_buffers(self):
        self.latest_hip = None
        self.latest_wrist = None
        self.hip_arrival_time = None
        self.wrist_arrival_time = None
        self.sample_buffer.clear()
        self.prob_history.clear()
        self.samples_since_pred = 0
        self.last_pair_time = None

    def add_packet(self, tag: str, features_8: list):
        """Pair HIP + WRIST packets and keep a sliding window.
        Returns a (WINDOW_SIZE, 16) array when a prediction is due."""

        if self.model is None or self.scaler is None:
            return None

        now = time.monotonic()

        if tag == "HIP":
            self.latest_hip = features_8
            self.hip_arrival_time = now
            self.stat_hip += 1
        elif tag == "WRIST":
            self.latest_wrist = features_8
            self.wrist_arrival_time = now
            self.stat_wrist += 1

        if self.latest_hip is None or self.latest_wrist is None:
            return None

        # Packets too far apart do not belong together: drop the older one
        if abs(self.hip_arrival_time - self.wrist_arrival_time) > PAIR_MAX_SKEW_S:
            self.stat_skew_drops += 1
            if self.hip_arrival_time < self.wrist_arrival_time:
                self.latest_hip = None
            else:
                self.latest_wrist = None
            return None

        # Clear stale buffer if the stream stalled for longer than MAX_GAP_S
        if (self.last_pair_time is not None
                and (now - self.last_pair_time) > MAX_GAP_S):
            self.stat_gap_resets += 1
            self.sample_buffer.clear()
            self.prob_history.clear()
            self.samples_since_pred = 0
        self.last_pair_time = now

        # Order must match training: Hip (8) then Wrist (8)
        self.sample_buffer.append(self.latest_hip + self.latest_wrist)
        self.latest_hip = None
        self.latest_wrist = None
        self.samples_since_pred += 1
        self.stat_pairs += 1

        if (len(self.sample_buffer) < WINDOW_SIZE
                or self.samples_since_pred < PREDICT_STRIDE):
            return None

        self.samples_since_pred = 0

        return np.array(self.sample_buffer, dtype=np.float32)

    def predict(self, raw_window):
        """raw_window: (WINDOW_SIZE, 16).
        Returns (activity, confidence 0-1, wrist_swing, hip_bounce)."""

        t0 = time.perf_counter()

        raw_win = raw_window[np.newaxis, :, :]
        enriched_win = enrich_features(raw_win)
        scaled_win = self.scaler.transform(
            enriched_win.reshape(-1, NUM_FEATURES)
        ).reshape(1, WINDOW_SIZE, NUM_FEATURES)

        probs = np.asarray(
            self.model(scaled_win, training=False))[0].copy()

        # Live movement numbers
        hip_bounce = float(np.std(enriched_win[0, :, 12]))    # hip acc mag
        wrist_swing = float(np.std(enriched_win[0, :, 15]))   # wrist gyr mag

        # Stationary-hip rule
        if hip_bounce < HIP_BOUNCE_STILL:
            moving = set(STATIONARY_MOVING_CLASSES)
            if wrist_swing < WRIST_SWING_MIN:
                moving.add("sweeping")

            for idx, name in enumerate(self.classes):
                if name in moving:
                    probs[idx] = 0.0

            total = np.sum(probs)
            if total > 0:
                probs = probs / total
            elif "standing" in self.classes:
                probs[self.classes.index("standing")] = 1.0

        self.prob_history.append(probs)

        avg_probs = np.mean(self.prob_history, axis=0)
        best_idx = int(np.argmax(avg_probs))
        confidence = float(avg_probs[best_idx])

        if confidence >= CONFIDENCE_THRESHOLD:
            self.current_activity = self.classes[best_idx]
            self.current_confidence = confidence

        self.infer_ms.append((time.perf_counter() - t0) * 1000.0)

        return (self.current_activity, self.current_confidence,
                wrist_swing, hip_bounce)

    def process_packet(self, tag: str, features_8: list):
        """Single-call version (same behaviour as the standalone script)."""
        window = self.add_packet(tag, features_8)
        return self.predict(window) if window is not None else None


# ============================================================
# DATABASE
# ============================================================

def get_db():
    return sqlite3.connect(DB_FILE)


def init_database():

    con = get_db()
    cur = con.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS workers (
            person_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            age INTEGER NOT NULL,
            gender TEXT,
            resting_hr REAL,
            hrmax REAL,
            created_at TEXT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS workload_records (
            record_id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            elapsed_min REAL,
            bpm REAL,
            ee REAL,
            cvl REAL,
            activity TEXT,
            FOREIGN KEY(person_id) REFERENCES workers(person_id)
        )
    """)

    # One row per task (a continuous period of one activity)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS workload_tasks (
            task_id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id TEXT NOT NULL,
            task_no INTEGER,
            activity TEXT,
            start_time TEXT,
            end_time TEXT,
            start_min REAL,
            end_min REAL,
            duration_min REAL,
            hr_avg REAL,
            ee REAL,
            energy_kj REAL,
            cvl REAL,
            FOREIGN KEY(person_id) REFERENCES workers(person_id)
        )
    """)

    con.commit()
    con.close()


INSERT_RECORD_SQL = """
    INSERT INTO workload_records
    (person_id, timestamp, elapsed_min, bpm, ee, cvl, activity)
    VALUES (?, ?, ?, ?, ?, ?, ?)
"""


def record_to_row(person_id, r):
    return (
        person_id, r["timestamp"], r["elapsed_min"], r["bpm"], r["ee"],
        r["cvl"], r["activity"]
    )


INSERT_TASK_SQL = """
    INSERT INTO workload_tasks
    (person_id, task_no, activity, start_time, end_time, start_min,
     end_min, duration_min, hr_avg, ee, energy_kj, cvl)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def task_to_row(person_id, t):
    return (
        person_id, t["task_no"], t["activity"], t["start_time"],
        t["end_time"], t["start_min"], t["end_min"], t["duration_min"],
        t["hr_avg"], t["ee"], t["energy_kj"], t["cvl"]
    )


# ============================================================
# WORKLOAD FORMULAS (per task i)
# ============================================================
#
#   t_i     = duration of the task (minutes)
#   HR_i    = average HR over the task
#   EE_i    = 0.159 x HR_i - 8.72                     (kJ/min)
#   E_i     = EE_i x t_i                              (kJ)
#   CVL_i   = (HR_i - HRrest) / (HRmax - HRrest) x 100   (%)
# ============================================================

def task_metrics(hr_avg, duration_min, hrrest, hrmax):
    ee = (0.159 * hr_avg) - 8.72
    energy_kj = ee * duration_min

    denominator = hrmax - hrrest
    cvl = ((hr_avg - hrrest) / denominator) * 100 if denominator > 0 else 0

    return ee, energy_kj, cvl


# ============================================================
# WORKLOAD CLASSIFICATION (reference tables)
# ============================================================
#
# EE  (kJ/min): <5.0 Very Light | 5.1-7.5 Light | 7.6-10.0 Moderately Heavy
#               10.1-12.5 Heavy | 12.6-15.0 Very Heavy | >15.0 Extremely Heavy
# CVL (%)     : <25 Very Low | 26-35 Relatively Low | 36-50 Medium
#               51-65 Acceptable (healthy cardiovascular system only)
#               66-80 Conditionally Acceptable | >80 Not Acceptable
#
# The tables leave small gaps between ranges (e.g. 5.0-5.1). Continuous
# values are placed by the upper bound of each range.
# ============================================================

# (label, short label for tables, colour)
EE_LEVELS = [
    ("Very Light",       "Very Light", "#1F9D6B"),
    ("Light",            "Light",      "#6BB04A"),
    ("Moderately Heavy", "Mod. Heavy", "#C99700"),
    ("Heavy",            "Heavy",      "#E07B12"),
    ("Very Heavy",       "Very Heavy", "#D2432B"),
    ("Extremely Heavy",  "Extreme",    "#A3171A"),
]
EE_BOUNDS = [5.0, 7.5, 10.0, 12.5, 15.0]          # kJ/min

CVL_LEVELS = [
    ("Very Low",                 "Very Low",     "#1F9D6B"),
    ("Relatively Low",           "Rel. Low",     "#6BB04A"),
    ("Medium",                   "Medium",       "#C99700"),
    ("Acceptable",               "Acceptable",   "#E07B12"),
    ("Conditionally Acceptable", "Cond. Accept.", "#D2432B"),
    ("Not Acceptable",           "Not Accept.",  "#A3171A"),
]
CVL_BOUNDS = [25.0, 35.0, 50.0, 65.0, 80.0]       # %

CVL_NOTES = [
    "minimal cardiovascular strain",
    "low cardiovascular strain",
    "moderate cardiovascular strain",
    "acceptable only for people with a healthy cardiovascular system",
    "high strain - requires monitoring and frequent rest",
    "unsafe cardiovascular strain level",
]

ALERT_OK_TEXT = "\u2714  Workload monitor: no active alert"


def classify(value, bounds):
    """Index of the range a value falls in (first range is strictly below
    its bound, the others include their upper bound)."""
    for i, bound in enumerate(bounds):
        if (value < bound) if i == 0 else (value <= bound):
            return i
    return len(bounds)


def classify_ee(ee):
    i = classify(ee, EE_BOUNDS)
    return i, EE_LEVELS[i][0], EE_LEVELS[i][2]


def classify_cvl(cvl):
    i = classify(cvl, CVL_BOUNDS)
    return i, CVL_LEVELS[i][0], CVL_LEVELS[i][2]


def alert_level(ee, cvl):
    """0 = normal, 1 = warning, 2 = danger."""
    ee_i = classify(ee, EE_BOUNDS)
    cvl_i = classify(cvl, CVL_BOUNDS)

    if ee_i >= ALERT_CRIT_EE_LEVEL or cvl_i >= ALERT_CRIT_CVL_LEVEL:
        return 2

    if ee_i >= ALERT_WARN_EE_LEVEL or cvl_i >= ALERT_WARN_CVL_LEVEL:
        return 1

    return 0


def alert_message(level, activity, ee, cvl):
    _, ee_label, _ = classify_ee(ee)
    cvl_i, cvl_label, _ = classify_cvl(cvl)

    detail = (f"{str(activity).upper()}:  EE {ee:.1f} kJ/min ({ee_label})"
              f"  |  CVL {cvl:.0f}% ({cvl_label})")

    if cvl_i >= 3:
        detail += f" - {CVL_NOTES[cvl_i]}"

    if level >= 2:
        head = ("\u26a0 DANGER: workload is MUCH HIGHER than the safe range."
                " Reduce the load or allow rest now.")
    else:
        head = "\u26a0 WARNING: workload is higher than the recommended range."

    return f"{head}   {detail}"


# ============================================================
# TOTAL WORKLOAD - TIME-WEIGHTED AVERAGE HR
# ============================================================
#
#   HR_TWA = sum(HR_i x t_i) / sum(t_i)
#   EE     = 0.159 x HR_TWA - 8.72          (kJ/min)
#   CVL    = (HR_TWA - HRrest) / (HRmax - HRrest) x 100
#   Energy = EE x sum(t_i)                  (kJ)
# ============================================================

def time_weighted_summary(items, hrrest, hrmax):
    """items = [(hr_avg, duration_min), ...] -> dict or None"""

    total_t = sum(t for _, t in items)

    if total_t <= 0:
        return None

    hr_twa = sum(hr * t for hr, t in items) / total_t

    ee, energy_kj, cvl = task_metrics(hr_twa, total_t, hrrest, hrmax)

    return {
        "total_min": total_t, "hr_twa": hr_twa, "ee": ee,
        "energy_kj": energy_kj, "cvl": cvl, "tasks": len(items)
    }


def format_duration(minutes):
    total = int(round(max(0.0, minutes) * 60))
    return f"{total // 60}:{total % 60:02d}"


# ============================================================
# MAIN APPLICATION
# ============================================================

class WorkloadGUI:

    def __init__(self, root):

        self.root = root
        self.root.title("Hospital Support Staff - Workload & Workflow System")
        self.root.geometry("1440x900")
        self.root.minsize(1120, 720)
        try:
            self.root.state("zoomed")
        except tk.TclError:
            pass
        self.root.configure(bg=C["bg"])

        # ----- Workload session variables -----
        self.resting_values = []
        self.work_records = []
        self.work_start_time = None
        self.last_sample_time = None

        # ----- Task state -----
        self.reset_task_state()
        self.hr_ref = None         # cached (person_id, HRrest, HRmax)

        # ----- Alert state -----
        self.live_alert = (0, None)    # alert of the running task
        self.alert_level = 0
        self.alert_hold_until = 0.0    # alert of a finished task
        self.alert_hold_level = 0
        self.alert_hold_msg = None
        self.blink_on = False
        self.last_alert_beep = 0.0

        # ----- Live BPM variables -----
        self.live_hr_enabled = False
        self.last_live_sample_time = None
        self.latest_live_bpm = None

        # ----- Automatic resting-HR recorder state -----
        self.rest_recording = False
        self.rest_phase = "idle"
        self.rest_start_time = None
        self.rest_measure_start_time = None
        self.rest_minute_values = [[], [], []]

        # ----- Activity recognition (ML) state -----
        self.current_activity = "Unknown"
        self.activity_classes = None
        self.har_predictor = RealTimeHARPredictor()
        self.har_queue = queue.Queue(maxsize=1)   # newest window only

        # ----- GUI -----
        self.create_variables()
        self.create_style()
        self.create_gui()

        init_database()
        self.load_workers()

        # ----- Serial -----
        self.start_serial_connection()

        # ----- Activity model + IMU stream -----
        self.load_activity_model_async()

        self.root.protocol("WM_DELETE_WINDOW", self.close_program)

    # ========================================================
    # VARIABLES
    # ========================================================

    def create_variables(self):

        self.person_id_var = tk.StringVar()
        self.name_var = tk.StringVar()
        self.age_var = tk.StringVar()
        self.gender_var = tk.StringVar(value="Male")

        self.rest_hr_var = tk.StringVar(value="Not measured")
        self.hrmax_var = tk.StringVar(value="--")

        self.rest_timer_var = tk.StringVar(value="00:00")
        self.rest_record_status_var = tk.StringVar(value="Ready to start")
        self.rest_live_bpm_var = tk.StringVar(value="-- BPM")
        self.rest_min1_var = tk.StringVar(value="-- BPM")
        self.rest_min2_var = tk.StringVar(value="-- BPM")
        self.rest_min3_var = tk.StringVar(value="-- BPM")

        # Current task display
        self.task_title_var = tk.StringVar(
            value="Current task: waiting for data")
        self.dur_var = tk.StringVar(value="--")
        self.avg_hr_var = tk.StringVar(value="--")
        self.ee_var = tk.StringVar(value="--")
        self.cvl_var = tk.StringVar(value="--")
        self.cvl_num_var = tk.StringVar(value="--")
        self.cvl_den_var = tk.StringVar(value="--")
        self.cvl_res_var = tk.StringVar(value="")
        self.ee_calc_var = tk.StringVar(value="= --")

        # Results window: time-weighted total workload
        self.sum_time_var = tk.StringVar(value="--")
        self.sum_hr_var = tk.StringVar(value="--")
        self.sum_ee_var = tk.StringVar(value="--")
        self.sum_cvl_var = tk.StringVar(value="--")
        self.sum_energy_var = tk.StringVar(value="--")
        self.sum_note_var = tk.StringVar(
            value="No completed task yet.")

        # Classification text under EE / CVL values
        self.ee_class_var = tk.StringVar(value="")
        self.cvl_class_var = tk.StringVar(value="")
        self.sum_ee_class_var = tk.StringVar(value="")
        self.sum_cvl_class_var = tk.StringVar(value="")

        self.alert_var = tk.StringVar(value=ALERT_OK_TEXT)

        self.activity_var = tk.StringVar(value="--")
        self.activity_conf_var = tk.StringVar(value="waiting for model")
        self.manual_activity_var = tk.StringVar(value=AUTO_ACTIVITY)
        self.ml_status_var = tk.StringVar(value="Activity: Loading model...")
        self.rest_status_var = tk.StringVar(value="Ready")
        self.work_status_var = tk.StringVar(value="Ready")
        self.serial_status_var = tk.StringVar(value="Serial: Not connected")
        self.live_status_var = tk.StringVar(value="Live HR: OFF")

    # ========================================================
    # STYLE
    # ========================================================

    def create_style(self):

        style = ttk.Style()

        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(".", font=(FONT, 10), background=C["bg"],
                        foreground=C["text"])

        style.configure("TFrame", background=C["bg"])
        style.configure("TLabel", background=C["bg"], foreground=C["text"])

        style.configure("Card.TFrame", background=C["card"])
        style.configure("Card.TLabel", background=C["card"],
                        foreground=C["text"])
        style.configure("CardTitle.TLabel", background=C["card"],
                        foreground=C["ink"], font=(FONT, 12, "bold"))
        style.configure("Muted.TLabel", background=C["card"],
                        foreground=C["muted"], font=(FONT, 9))
        style.configure("Bold.TLabel", background=C["card"],
                        foreground=C["ink"], font=(FONT, 11, "bold"))
        style.configure("Status.TLabel", background=C["bg"],
                        foreground=C["muted"], font=(FONT, 10))
        style.configure("Big.TLabel", background=C["card"],
                        foreground=C["ink"], font=(FONT, 20, "bold"))
        style.configure("Timer.TLabel", background=C["card"],
                        foreground=C["primary"], font=(FONT, 44, "bold"))
        style.configure("TileName.TLabel", background=C["card"],
                        foreground=C["muted"], font=(FONT, 10))
        style.configure("TileUnit.TLabel", background=C["card"],
                        foreground=C["muted"], font=(FONT, 9))

        # Notebook
        style.configure("TNotebook", background=C["bg"], borderwidth=0,
                        tabmargins=[0, 4, 0, 0])
        style.configure("TNotebook.Tab", padding=[24, 11],
                        font=(FONT, 10, "bold"), background=C["tab_idle"],
                        foreground=C["muted"], borderwidth=0)
        style.map("TNotebook.Tab",
                  background=[("selected", C["card"])],
                  foreground=[("selected", C["primary"])])

        # Buttons
        style.configure("TButton", font=(FONT, 10), padding=[14, 8],
                        background="#E3EAE8", foreground=C["text"],
                        borderwidth=0, focusthickness=0, relief="flat")
        style.map("TButton",
                  background=[("disabled", "#EEF2F1"),
                              ("active", "#CFDAD7")],
                  foreground=[("disabled", "#9AA9AD")])

        style.configure("Action.TButton", font=(FONT, 10, "bold"),
                        padding=[16, 9], background=C["primary"],
                        foreground="#FFFFFF", borderwidth=0,
                        focusthickness=0)
        style.map("Action.TButton",
                  background=[("disabled", "#A9C9C5"),
                              ("active", C["primary_d"])],
                  foreground=[("disabled", "#F4F8F7")])

        style.configure("Danger.TButton", font=(FONT, 10, "bold"),
                        padding=[14, 8], background=C["danger"],
                        foreground="#FFFFFF", borderwidth=0,
                        focusthickness=0)
        style.map("Danger.TButton",
                  background=[("disabled", "#E3B8B0"),
                              ("active", C["danger_d"])],
                  foreground=[("disabled", "#FFF5F3")])

        # Inputs
        style.configure("TEntry", padding=7, fieldbackground="#FFFFFF",
                        bordercolor=C["border"], lightcolor=C["border"],
                        darkcolor=C["border"])
        style.map("TEntry", bordercolor=[("focus", C["primary"])],
                  lightcolor=[("focus", C["primary"])],
                  darkcolor=[("focus", C["primary"])])
        style.configure("TCombobox", padding=7, fieldbackground="#FFFFFF",
                        bordercolor=C["border"], lightcolor=C["border"],
                        darkcolor=C["border"], arrowcolor=C["muted"])
        style.map("TCombobox", fieldbackground=[("readonly", "#FFFFFF")],
                  bordercolor=[("focus", C["primary"])])
        self.root.option_add("*TCombobox*Listbox.font", (FONT, 10))
        self.root.option_add("*TCombobox*Listbox.selectBackground",
                             C["primary"])

        # Tables
        style.configure("Treeview", rowheight=32, font=(FONT, 10),
                        background="#FFFFFF", fieldbackground="#FFFFFF",
                        foreground=C["text"], borderwidth=0)
        style.configure("Treeview.Heading", font=(FONT, 10, "bold"),
                        background="#E6EEEC", foreground=C["ink"],
                        relief="flat", padding=[8, 8])
        style.map("Treeview",
                  background=[("selected", C["primary_l"])],
                  foreground=[("selected", C["ink"])])
        style.map("Treeview.Heading", background=[("active", "#D9E4E1")])

        style.configure("Vertical.TScrollbar", background="#C9D6D3",
                        troughcolor=C["card"], bordercolor=C["card"],
                        arrowcolor=C["muted"], relief="flat")

        style.configure("Rest.Horizontal.TProgressbar",
                        troughcolor="#E2EAE8", background=C["primary"],
                        bordercolor="#E2EAE8", lightcolor=C["primary"],
                        darkcolor=C["primary"], thickness=10)

    # ========================================================
    # UI HELPERS
    # ========================================================

    def make_card(self, parent, title=None, padding=16):
        """Return (outer, inner). Pack/grid `outer`, put content in `inner`."""
        outer = tk.Frame(
            parent, bg=C["card"],
            highlightbackground=C["border"], highlightthickness=1
        )
        if title:
            ttk.Label(
                outer, text=title, style="CardTitle.TLabel"
            ).pack(anchor="w", padx=padding, pady=(max(4, padding - 2), 0))

        inner = ttk.Frame(outer, style="Card.TFrame", padding=padding)
        inner.pack(fill="both", expand=True)
        return outer, inner

    def make_fraction(self, parent, lhs, num=None, den=None, rhs="",
                      size=8, bold=True, color=None):
        """Formula line:   lhs  [numerator over denominator]  rhs
        The numerator is drawn above a bar and the denominator below it.
        Without num/den it is a plain one-line formula. Any text may be a
        string or a tk.StringVar (for values that change live)."""

        color = color or C["ink"]
        font = (FONT, size, "bold" if bold else "normal")
        box = tk.Frame(parent, bg=C["card"])

        def label(master, value):
            if isinstance(value, tk.StringVar):
                return tk.Label(master, textvariable=value, bg=C["card"],
                                fg=color, font=font)
            return tk.Label(master, text=value, bg=C["card"], fg=color,
                            font=font)

        label(box, lhs).grid(row=0, column=0, sticky="w")

        if num is not None and den is not None:
            frac = tk.Frame(box, bg=C["card"])
            frac.grid(row=0, column=1, padx=(5, 5))
            label(frac, num).pack()
            tk.Frame(frac, bg=color, height=1).pack(fill="x", pady=1)
            label(frac, den).pack()

            if rhs != "":
                label(box, rhs).grid(row=0, column=2, sticky="w")

        return box

    def make_tile(self, parent, name, var, unit, color, compact=False,
                  class_var=None, formula=None, calc=None):
        tile = tk.Frame(
            parent, bg=C["card"],
            highlightbackground=C["border"], highlightthickness=1
        )
        tk.Frame(tile, bg=color, height=2 if compact else 4).pack(fill="x")

        if compact:
            row = tk.Frame(tile, bg=C["card"])
            row.pack(fill="x", padx=8, pady=3)

            tk.Label(
                row, text=name, bg=C["card"], fg=C["muted"],
                font=(FONT, 8), anchor="w"
            ).pack(anchor="w")

            val_row = tk.Frame(row, bg=C["card"])
            val_row.pack(anchor="w", fill="x")

            value = tk.Label(
                val_row, textvariable=var, bg=C["card"], fg=color,
                font=(FONT, 13, "bold"), anchor="w"
            )
            value.pack(side="left")

            if unit:
                tk.Label(
                    val_row, text=f" {unit}", bg=C["card"], fg=C["muted"],
                    font=(FONT, 8), anchor="sw"
                ).pack(side="left", pady=(2, 0))
        else:
            ttk.Label(tile, text=name, style="TileName.TLabel").pack(
                anchor="w", padx=14, pady=(10, 0))

            value = tk.Label(
                tile, textvariable=var, bg=C["card"], fg=color,
                font=(FONT, 24, "bold"), anchor="w"
            )
            value.pack(anchor="w", padx=14)

            ttk.Label(tile, text=unit if unit else " ",
                      style="TileUnit.TLabel").pack(
                anchor="w", padx=14, pady=(0, 10))

        value.class_label = None

        if class_var is not None:
            value.class_label = tk.Label(
                tile, textvariable=class_var, bg=C["card"], fg=color,
                font=(FONT, 9 if compact else 11, "bold"), anchor="w")
            value.class_label.pack(
                anchor="w", padx=8 if compact else 14,
                pady=(0, 4 if compact else 8))

        if formula is not None:
            pad = 6 if compact else 14

            tk.Frame(tile, bg=C["border"], height=1).pack(
                fill="x", padx=pad, pady=(2, 5))

            formula(tile).pack(anchor="w", padx=pad)

            if calc is not None:
                calc(tile, color).pack(anchor="w", padx=pad, pady=(4, 0))

            tk.Frame(tile, bg=C["card"], height=8).pack()

        return tile, value

    def make_inline_metric(self, parent, name, var, unit, color,
                           class_var=None):
        """One 'Name  value unit  Level' group on a single line.
        Returns (box, value_label); value_label.class_label holds the level."""

        box = tk.Frame(parent, bg=C["card"])

        tk.Label(box, text=name, bg=C["card"], fg=C["muted"],
                 font=(FONT, 10)).pack(side="left", padx=(0, 8))

        value = tk.Label(box, textvariable=var, bg=C["card"], fg=color,
                         font=(FONT, 16, "bold"))
        value.pack(side="left")

        tk.Label(box, text=f" {unit}", bg=C["card"], fg=C["muted"],
                 font=(FONT, 9)).pack(side="left")

        value.class_label = None

        if class_var is not None:
            value.class_label = tk.Label(
                box, textvariable=class_var, bg=C["card"], fg=color,
                font=(FONT, 11, "bold"))
            value.class_label.pack(side="left", padx=(8, 0))

        return box, value

    def make_pill(self, parent, var, color_func):
        pill = tk.Label(
            parent, textvariable=var, fg="#FFFFFF",
            font=(FONT, 9, "bold"), padx=14, pady=5
        )

        def refresh(*_):
            pill.config(bg=color_func(var.get()))

        var.trace_add("write", refresh)
        refresh()
        return pill

    @staticmethod
    def serial_color(text):
        if "Connected" in text:
            return C["pill_ok"]
        return C["pill_bad"]

    @staticmethod
    def live_color(text):
        if text.strip().endswith("OFF"):
            return C["pill_off"]
        return C["pill_ok"]

    @staticmethod
    def ml_color(text):
        if any(k in text for k in ("failed", "not connected", "Error")):
            return C["pill_bad"]
        if "Loading" in text or "Waiting" in text:
            return C["pill_off"]
        return C["pill_ok"]

    def insert_row(self, tree, values, level=0):
        """level 1 = warning row, level 2 = danger row."""
        index = len(tree.get_children())

        if level >= 2:
            tag = "crit"
        elif level == 1:
            tag = "warn"
        else:
            tag = "odd" if index % 2 else "even"

        tree.insert("", "end", values=values, tags=(tag,))

    def style_tree(self, tree):
        tree.tag_configure("even", background="#FFFFFF")
        tree.tag_configure("odd", background=C["zebra"])
        tree.tag_configure("warn", background=C["row_warn"])
        tree.tag_configure("crit", background=C["row_crit"])

    def make_table(self, parent, columns, headings, widths, left_cols=(),
                   height=8):
        wrap = ttk.Frame(parent, style="Card.TFrame")
        wrap.pack(fill="both", expand=True, pady=(6, 0))

        tree = ttk.Treeview(wrap, columns=columns, show="headings",
                            height=height)

        for col in columns:
            tree.heading(col, text=headings[col])
            tree.column(col, width=widths[col],
                        anchor="w" if col in left_cols else "center")

        self.style_tree(tree)
        tree.pack(side="left", fill="both", expand=True)

        return tree

    # ========================================================
    # GUI
    # ========================================================

    def create_gui(self):

        # ----- Header -----
        header = tk.Frame(self.root, bg=C["ink"])
        header.pack(fill="x")

        left = tk.Frame(header, bg=C["ink"])
        left.pack(side="left", padx=24, pady=14)

        tk.Label(
            left, text="Hospital Support Staff Workload & Workflow System",
            bg=C["ink"], fg="#FFFFFF", font=(FONT, 18, "bold")
        ).pack(anchor="w")

        tk.Label(
            left, text="Physiological workload analysis by activity and time",
            bg=C["ink"], fg="#9FB8BF", font=(FONT, 10)
        ).pack(anchor="w", pady=(2, 0))

        right = tk.Frame(header, bg=C["ink"])
        right.pack(side="right", padx=24)

        self.make_pill(
            right, self.ml_status_var, self.ml_color
        ).pack(side="right", padx=(8, 0))

        self.make_pill(
            right, self.live_status_var, self.live_color
        ).pack(side="right", padx=(8, 0))

        self.make_pill(
            right, self.serial_status_var, self.serial_color
        ).pack(side="right")

        tk.Frame(self.root, bg=C["primary"], height=3).pack(fill="x")

        # ----- Workload alert banner (visible on every tab) -----
        self.alert_label = tk.Label(
            self.root, textvariable=self.alert_var,
            bg=C["alert_ok_bg"], fg=C["alert_ok_fg"],
            font=(FONT, 11, "bold"), anchor="w", justify="left",
            padx=24, pady=7)
        self.alert_label.pack(fill="x")
        self.alert_label.bind(
            "<Configure>",
            lambda e: self.alert_label.config(
                wraplength=max(300, e.width - 48)))

        self.root.after(500, self.blink_alert)

        # ----- Notebook -----
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=16, pady=(12, 12))

        self.worker_tab = ttk.Frame(self.notebook)
        self.rest_tab = ttk.Frame(self.notebook)
        self.work_tab = ttk.Frame(self.notebook)
        self.results_tab = ttk.Frame(self.notebook)

        self.notebook.add(self.worker_tab, text="  Worker Database  ")
        self.notebook.add(self.rest_tab, text="  Resting HR  ")
        self.notebook.add(self.work_tab, text="  Workload Measurement  ")
        self.notebook.add(self.results_tab, text="  Results & Graphs  ")

        self.build_worker_tab()
        self.build_rest_tab()
        self.build_work_tab()
        self.build_results_tab()

        self.notebook.bind("<<NotebookTabChanged>>", self.on_tab_changed)

    # ========================================================
    # WORKER TAB
    # ========================================================

    def build_worker_tab(self):

        frame = ttk.Frame(self.worker_tab, padding=(0, 14, 0, 0))
        frame.pack(fill="both", expand=True)

        # ----- Form -----
        form_outer, form = self.make_card(frame, "Worker information")
        form_outer.pack(fill="x")

        for col in (1, 3):
            form.columnconfigure(col, weight=1)

        def field(row, col, label, widget):
            ttk.Label(form, text=label, style="Card.TLabel").grid(
                row=row, column=col, sticky="w", padx=(0, 10), pady=8)
            widget.grid(row=row, column=col + 1, sticky="ew",
                        padx=(0, 28), pady=8)

        field(0, 0, "Person ID",
              ttk.Entry(form, textvariable=self.person_id_var))
        field(0, 2, "Name",
              ttk.Entry(form, textvariable=self.name_var))
        field(1, 0, "Age",
              ttk.Entry(form, textvariable=self.age_var))
        field(1, 2, "Gender",
              ttk.Combobox(form, textvariable=self.gender_var,
                           values=["Male", "Female", "Other"],
                           state="readonly"))

        buttons = ttk.Frame(form, style="Card.TFrame")
        buttons.grid(row=2, column=0, columnspan=4, sticky="w", pady=(10, 0))

        ttk.Button(buttons, text="Register / Update Worker",
                   style="Action.TButton",
                   command=self.save_worker).pack(side="left", padx=(0, 8))
        ttk.Button(buttons, text="Clear",
                   command=self.clear_worker).pack(side="left", padx=4)
        ttk.Button(buttons, text="Refresh",
                   command=self.load_workers).pack(side="left", padx=4)
        ttk.Button(buttons, text="Delete Worker", style="Danger.TButton",
                   command=self.delete_worker).pack(side="left", padx=4)

        # ----- Table -----
        table_outer, table_frame = self.make_card(
            frame, "Registered workers", padding=14)
        table_outer.pack(fill="both", expand=True, pady=(14, 0))

        ttk.Label(
            table_frame,
            text="Double-click a worker to select them and open the resting HR tab.",
            style="Muted.TLabel"
        ).pack(anchor="w", pady=(0, 8))

        wrap = ttk.Frame(table_frame, style="Card.TFrame")
        wrap.pack(fill="both", expand=True)

        columns = ("person_id", "name", "age", "gender",
                   "resting_hr", "hrmax", "created")

        self.worker_tree = ttk.Treeview(
            wrap, columns=columns, show="headings")

        headings = {
            "person_id": "Person ID", "name": "Name", "age": "Age",
            "gender": "Gender", "resting_hr": "Resting HR",
            "hrmax": "HR Max", "created": "Created"
        }
        widths = {
            "person_id": 120, "name": 220, "age": 70, "gender": 100,
            "resting_hr": 120, "hrmax": 110, "created": 170
        }

        for col in columns:
            self.worker_tree.heading(col, text=headings[col])
            self.worker_tree.column(
                col, width=widths[col],
                anchor="w" if col in ("person_id", "name") else "center")

        self.style_tree(self.worker_tree)
        self.worker_tree.pack(side="left", fill="both", expand=True)

        scrollbar = ttk.Scrollbar(wrap, orient="vertical",
                                  command=self.worker_tree.yview)
        scrollbar.pack(side="right", fill="y")
        self.worker_tree.configure(yscrollcommand=scrollbar.set)

        self.worker_tree.bind("<Double-1>", self.select_worker)

    # ========================================================
    # RESTING HR TAB
    # ========================================================

    def build_rest_tab(self):

        frame = ttk.Frame(self.rest_tab, padding=(0, 14, 0, 0))
        frame.pack(fill="both", expand=True)

        # ----- Selected worker banner -----
        info_outer, info = self.make_card(frame, padding=12)
        info_outer.pack(fill="x")

        self.rest_worker_label = ttk.Label(
            info, text="No worker selected", style="Bold.TLabel")
        self.rest_worker_label.pack(anchor="w")

        # ----- Two columns -----
        columns = ttk.Frame(frame)
        columns.pack(fill="both", expand=True, pady=(14, 0))
        columns.columnconfigure(0, weight=3, uniform="rest")
        columns.columnconfigure(1, weight=2, uniform="rest")
        columns.rowconfigure(0, weight=1)

        # ----- Recorder -----
        rec_outer, recorder = self.make_card(
            columns, "Automatic resting heart rate recorder")
        rec_outer.grid(row=0, column=0, sticky="nsew", padx=(0, 7))

        procedure = ttk.Label(
            recorder,
            text=("Sit quietly for 10 minutes without walking or talking. "
                  "After the rest period, HR is recorded for 3 minutes. "
                  "One average is calculated for each minute, and the three "
                  "values are averaged to give the resting HR."),
            style="Muted.TLabel", wraplength=560, justify="left"
        )
        procedure.pack(anchor="w", pady=(0, 10), fill="x")
        recorder.bind(
            "<Configure>",
            lambda e: procedure.config(wraplength=max(200, e.width - 10)))

        status_row = ttk.Frame(recorder, style="Card.TFrame")
        status_row.pack(fill="x")

        ttk.Label(status_row, text="Status",
                  style="Muted.TLabel").pack(side="left")
        ttk.Label(status_row, textvariable=self.rest_record_status_var,
                  style="Bold.TLabel").pack(side="left", padx=10)

        timer_row = ttk.Frame(recorder, style="Card.TFrame")
        timer_row.pack(fill="x", pady=(6, 0))

        ttk.Label(timer_row, textvariable=self.rest_timer_var,
                  style="Timer.TLabel").pack(side="left")

        live_box = ttk.Frame(timer_row, style="Card.TFrame")
        live_box.pack(side="right")
        ttk.Label(live_box, text="Live HR",
                  style="Muted.TLabel").pack(anchor="e")
        tk.Label(live_box, textvariable=self.rest_live_bpm_var,
                 bg=C["card"], fg=C["heart"],
                 font=(FONT, 22, "bold")).pack(anchor="e")

        self.rest_progress = ttk.Progressbar(
            recorder, style="Rest.Horizontal.TProgressbar",
            orient="horizontal", mode="determinate", maximum=100)
        self.rest_progress.pack(fill="x", pady=(8, 12))

        button_frame = ttk.Frame(recorder, style="Card.TFrame")
        button_frame.pack(fill="x")

        self.rest_start_button = ttk.Button(
            button_frame, text="Start resting HR recorder",
            style="Action.TButton", command=self.start_resting_recorder)
        self.rest_start_button.pack(side="left", padx=(0, 8))

        self.rest_stop_button = ttk.Button(
            button_frame, text="Stop recorder",
            command=self.stop_resting_recorder, state="disabled")
        self.rest_stop_button.pack(side="left", padx=4)

        ttk.Button(button_frame, text="Clear recorder",
                   command=self.clear_resting).pack(side="left", padx=4)

        # ----- Three minute tiles -----
        tiles = ttk.Frame(recorder, style="Card.TFrame")
        tiles.pack(fill="x", pady=(16, 0))
        for i in range(3):
            tiles.columnconfigure(i, weight=1, uniform="min")

        for i, (label, var) in enumerate([
            ("Minute 1", self.rest_min1_var),
            ("Minute 2", self.rest_min2_var),
            ("Minute 3", self.rest_min3_var),
        ]):
            tile = tk.Frame(tiles, bg="#F3F7F6",
                            highlightbackground=C["border"],
                            highlightthickness=1)
            tile.grid(row=0, column=i, sticky="ew",
                      padx=(0 if i == 0 else 6, 0 if i == 2 else 6))
            tk.Label(tile, text=label, bg="#F3F7F6", fg=C["muted"],
                     font=(FONT, 9)).pack(pady=(8, 0))
            tk.Label(tile, textvariable=var, bg="#F3F7F6", fg=C["ink"],
                     font=(FONT, 14, "bold")).pack(pady=(0, 8))

        # ----- Right column -----
        right = ttk.Frame(columns)
        right.grid(row=0, column=1, sticky="nsew", padx=(7, 0))

        res_outer, result = self.make_card(right, "Resting HR result")
        res_outer.pack(fill="x")
        result.columnconfigure(0, weight=1)
        result.columnconfigure(1, weight=1)

        for col, (label, var, color) in enumerate([
            ("Resting HR", self.rest_hr_var, C["primary"]),
            ("HR maximum", self.hrmax_var, C["heart"]),
        ]):
            ttk.Label(result, text=label,
                      style="Muted.TLabel").grid(row=0, column=col, sticky="w")
            tk.Label(result, textvariable=var, bg=C["card"], fg=color,
                     font=(FONT, 18, "bold")).grid(
                row=1, column=col, sticky="w", pady=(2, 0))

        ttk.Separator(result, orient="horizontal").grid(
            row=2, column=0, columnspan=2, sticky="ew", pady=(10, 6))

        self.make_fraction(
            result, "HR_rest =", "Min 1 + Min 2 + Min 3", "3"
        ).grid(row=3, column=0, sticky="w", padx=(0, 8))

        self.make_fraction(
            result, "HR_max = 208 \u2212 0.7 \u00d7 age"
        ).grid(row=3, column=1, sticky="w", padx=(0, 8))

        for col, note in enumerate([
            "Mean of the three one-minute average heart rates "
            "measured after the 10-minute rest.",
            "Maximum heart rate estimated from the worker's age.",
        ]):
            tk.Label(result, text=note, bg=C["card"], fg=C["muted"],
                     font=(FONT, 7), anchor="w", justify="left",
                     wraplength=210).grid(
                row=4, column=col, sticky="nw", padx=(0, 8), pady=(4, 0))

        ttk.Label(right, textvariable=self.rest_status_var,
                  style="Status.TLabel", wraplength=380,
                  justify="left").pack(anchor="w", pady=(12, 0))

    # ========================================================
    # AUTOMATIC RESTING HR RECORDER
    # ========================================================

    def start_resting_recorder(self):

        person_id = self.person_id_var.get().strip()

        if not person_id:
            messagebox.showwarning(
                "No Worker", "Register/select a worker first.")
            return

        age_text = self.age_var.get().strip()

        if not age_text:
            messagebox.showwarning(
                "Missing Age",
                "Worker age is required before recording resting HR.")
            return

        try:
            age = int(age_text)
            if age <= 0 or age > 120:
                raise ValueError
        except ValueError:
            messagebox.showwarning("Invalid Age", "Enter a valid worker age.")
            return

        if self.rest_recording:
            return

        self.resting_values.clear()
        self.rest_minute_values = [[], [], []]

        self.rest_min1_var.set("-- BPM")
        self.rest_min2_var.set("-- BPM")
        self.rest_min3_var.set("-- BPM")
        self.rest_live_bpm_var.set("-- BPM")
        self.rest_timer_var.set("10:00")
        self.rest_progress["value"] = 0
        self.rest_record_status_var.set(
            "Resting period: remain seated and relaxed")
        self.rest_status_var.set("10-minute resting period started.")

        self.rest_recording = True
        self.rest_phase = "rest"
        self.rest_start_time = time.monotonic()
        self.rest_measure_start_time = None

        self.rest_start_button.config(state="disabled")
        self.rest_stop_button.config(state="normal")

        self.update_resting_timer()

    def update_resting_timer(self):

        if not self.rest_recording:
            return

        now = time.monotonic()

        if self.rest_phase == "rest":

            elapsed = now - self.rest_start_time
            remaining = max(0, 600.0 - elapsed)

            minutes = int(remaining // 60)
            seconds = int(remaining % 60)

            self.rest_timer_var.set(f"{minutes:02d}:{seconds:02d}")
            self.rest_progress["value"] = min(100, elapsed / 600.0 * 100)

            if remaining <= 0:
                self.rest_phase = "measurement"
                self.rest_measure_start_time = now
                self.rest_progress["value"] = 0
                self.rest_record_status_var.set(
                    "Measurement started: record HR for 3 minutes")
                self.rest_status_var.set("3-minute HR measurement started.")
                self.rest_timer_var.set("03:00")
            else:
                self.root.after(250, self.update_resting_timer)
                return

        if self.rest_phase == "measurement":

            elapsed = now - self.rest_measure_start_time
            remaining = max(0, 180.0 - elapsed)

            minutes = int(remaining // 60)
            seconds = int(remaining % 60)

            self.rest_timer_var.set(f"{minutes:02d}:{seconds:02d}")
            self.rest_progress["value"] = min(100, elapsed / 180.0 * 100)

            current_minute = min(2, int(elapsed // 60))

            if remaining <= 0:
                self.finish_resting_recorder()
                return

            self.update_resting_minute_display(current_minute)

            self.root.after(250, self.update_resting_timer)

    def record_resting_bpm(self, bpm):

        if not self.rest_recording:
            return

        self.rest_live_bpm_var.set(f"{bpm:.1f} BPM")

        if self.rest_phase != "measurement":
            return

        if self.rest_measure_start_time is None:
            return

        elapsed = time.monotonic() - self.rest_measure_start_time
        minute_index = int(elapsed // 60)

        if 0 <= minute_index < 3:
            self.rest_minute_values[minute_index].append(float(bpm))
            self.update_resting_minute_display(minute_index)

    def update_resting_minute_display(self, minute_index):

        if minute_index < 0 or minute_index > 2:
            return

        values = self.rest_minute_values[minute_index]

        if not values:
            return

        average = sum(values) / len(values)
        variable = [
            self.rest_min1_var, self.rest_min2_var, self.rest_min3_var
        ][minute_index]

        variable.set(f"{average:.1f} BPM")

    def finish_resting_recorder(self):

        if not self.rest_recording:
            return

        minute_averages = []

        for values in self.rest_minute_values:
            if not values:
                self.stop_resting_recorder(silent=True)
                messagebox.showwarning(
                    "Incomplete HR Data",
                    "A complete BPM value was not received for all three "
                    "minutes. Check the chest strap connection and repeat "
                    "the measurement."
                )
                return

            minute_averages.append(sum(values) / len(values))

        resting_hr = sum(minute_averages) / len(minute_averages)

        self.resting_values = list(minute_averages)

        self.rest_recording = False
        self.rest_phase = "idle"
        self.rest_start_time = None
        self.rest_measure_start_time = None

        self.rest_timer_var.set("00:00")
        self.rest_progress["value"] = 100
        self.rest_record_status_var.set("Measurement complete")
        self.rest_status_var.set(
            f"Resting HR calculated: {resting_hr:.1f} BPM")

        self.rest_start_button.config(state="normal")
        self.rest_stop_button.config(state="disabled")

        self.save_resting_hr_result(resting_hr, minute_averages)

    def save_resting_hr_result(self, resting_hr, minute_averages=None):

        person_id = self.person_id_var.get().strip()

        if not person_id:
            messagebox.showwarning("No Worker", "No worker is selected.")
            return

        try:
            age = int(self.age_var.get().strip())
        except ValueError:
            messagebox.showwarning("Invalid Age", "Worker age is required.")
            return

        hrmax = 208 - (0.7 * age)

        con = get_db()
        cur = con.cursor()
        cur.execute("""
            UPDATE workers SET resting_hr=?, hrmax=? WHERE person_id=?
        """, (resting_hr, hrmax, person_id))
        con.commit()
        con.close()

        self.hr_ref = None

        self.rest_hr_var.set(f"{resting_hr:.1f} BPM")
        self.hrmax_var.set(f"{hrmax:.1f} BPM")

        self.load_workers()
        self.update_selected_worker_labels()

        if minute_averages is None:
            minute_averages = []

        if len(minute_averages) == 3:
            message = (
                f"Person: {person_id}\n"
                f"Minute 1: {minute_averages[0]:.1f} BPM\n"
                f"Minute 2: {minute_averages[1]:.1f} BPM\n"
                f"Minute 3: {minute_averages[2]:.1f} BPM\n\n"
                f"Resting HR: {resting_hr:.1f} BPM\n"
                f"HR Max: {hrmax:.1f} BPM"
            )
        else:
            message = (
                f"Person: {person_id}\n"
                f"Resting HR: {resting_hr:.1f} BPM\n"
                f"HR Max: {hrmax:.1f} BPM"
            )

        messagebox.showinfo("Resting HR Saved", message)

    def stop_resting_recorder(self, silent=False):

        was_recording = self.rest_recording

        self.rest_recording = False
        self.rest_phase = "idle"
        self.rest_start_time = None
        self.rest_measure_start_time = None

        self.rest_timer_var.set("00:00")
        self.rest_progress["value"] = 0
        self.rest_record_status_var.set("Stopped")

        self.rest_start_button.config(state="normal")
        self.rest_stop_button.config(state="disabled")

        if was_recording and not silent:
            self.rest_status_var.set(
                "Resting HR recorder stopped. No result was saved.")

    # ========================================================
    # WORKLOAD TAB
    # ========================================================

    def build_work_tab(self):

        frame = ttk.Frame(self.work_tab, padding=(0, 14, 0, 0))
        frame.pack(fill="both", expand=True)

        # ----- Worker banner -----
        worker_outer, worker_frame = self.make_card(frame, padding=12)
        worker_outer.pack(fill="x")

        self.work_worker_label = ttk.Label(
            worker_frame, text="No worker selected", style="Bold.TLabel")
        self.work_worker_label.pack(side="left")

        ttk.Button(
            worker_frame, text="Select worker",
            command=lambda: self.notebook.select(self.worker_tab)
        ).pack(side="right")

        # ----- Controls -----
        ctl_outer, control_frame = self.make_card(
            frame, "Workload recording")
        ctl_outer.pack(fill="x", pady=(14, 0))

        row1 = ttk.Frame(control_frame, style="Card.TFrame")
        row1.pack(fill="x")

        ttk.Label(row1, text="Activity (ML)",
                  style="Card.TLabel").pack(side="left")

        tk.Label(
            row1, textvariable=self.activity_var, bg=C["card"],
            fg=C["primary"], font=(FONT, 14, "bold"), width=19, anchor="w"
        ).pack(side="left", padx=(8, 0))

        ttk.Label(row1, textvariable=self.activity_conf_var,
                  style="Muted.TLabel", width=20).pack(
            side="left", padx=(0, 24))

        ttk.Label(row1, text="Manual activity",
                  style="Card.TLabel").pack(side="left")

        self.activity_combo = ttk.Combobox(
            row1, textvariable=self.manual_activity_var,
            values=[AUTO_ACTIVITY] + DEFAULT_ACTIVITIES, width=18)
        self.activity_combo.pack(side="left", padx=8)

        ttk.Button(
            row1, text="Use ML activity",
            command=lambda: self.manual_activity_var.set(AUTO_ACTIVITY)
        ).pack(side="left", padx=4)

        ttk.Label(
            row1, text="Overrides the ML result.",
            style="Muted.TLabel").pack(side="left", padx=10)

        row2 = ttk.Frame(control_frame, style="Card.TFrame")
        row2.pack(fill="x", pady=(12, 0))

        self.start_live_button = ttk.Button(
            row2, text="Start live HR", style="Action.TButton",
            command=self.start_live_hr)
        self.start_live_button.pack(side="left", padx=(0, 8))

        self.stop_live_button = ttk.Button(
            row2, text="Stop live HR", style="Danger.TButton",
            command=self.stop_live_hr, state="disabled")
        self.stop_live_button.pack(side="left", padx=4)

        ttk.Label(
            row2, text="COOSPO H6 + Hip/Wrist IMUs via ESP32-S3", style="Muted.TLabel"
        ).pack(side="right")

        # ----- Current task -----
        cur_outer, cur_card = self.make_card(frame, padding=16)
        cur_outer.pack(fill="x", pady=(14, 0))

        ttk.Label(cur_card, textvariable=self.task_title_var,
                  style="CardTitle.TLabel").pack(anchor="w", pady=(0, 10))

        tiles = ttk.Frame(cur_card, style="Card.TFrame")
        tiles.pack(fill="x")

        specs = [
            ("Duration", self.dur_var, "min:sec", C["ink_soft"]),
            ("Average HR", self.avg_hr_var, "BPM", C["heart"]),
            ("CVL", self.cvl_var, "% of HR reserve", C["cvl_ok"]),
            ("EE", self.ee_var, "kJ/min", C["energy"]),
        ]

        class_vars = {"CVL": self.cvl_class_var, "EE": self.ee_class_var}

        # (formula, live calculation with the real numbers)
        formulas = {
            "CVL": (
                lambda p: self.make_fraction(
                    p, "CVL =", "HR_task \u2212 HR_rest",
                    "HR_max \u2212 HR_rest", "\u00d7 100"),
                lambda p, c: self.make_fraction(
                    p, "=", self.cvl_num_var, self.cvl_den_var,
                    self.cvl_res_var, bold=False, color=C["ink_soft"])),
            "EE": (
                lambda p: self.make_fraction(
                    p, "EE = 0.159 \u00d7 HR_task \u2212 8.72"),
                lambda p, c: self.make_fraction(
                    p, self.ee_calc_var, bold=False, color=C["ink_soft"])),
        }

        for i, (name, var, unit, color) in enumerate(specs):
            tiles.columnconfigure(i, weight=1, uniform="tile")
            formula, calc = formulas.get(name, (None, None))
            tile, value_label = self.make_tile(
                tiles, name, var, unit, color,
                class_var=class_vars.get(name),
                formula=formula, calc=calc)
            tile.grid(row=0, column=i, sticky="nsew",
                      padx=(0 if i == 0 else 6,
                            0 if i == len(specs) - 1 else 6))
            if name == "CVL":
                self.cvl_value_label = value_label
            if name == "EE":
                self.ee_value_label = value_label

        # ----- Previous 2 tasks -----
        prev_outer, prev_card = self.make_card(
            frame, "Previous 2 tasks", padding=14)
        prev_outer.pack(fill="x", pady=(14, 0))

        self.prev_tree = self.make_table(
            prev_card,
            ("task", "activity", "duration", "hr", "ee", "ee_class",
             "cvl", "cvl_class"),
            {"task": "Task", "activity": "Activity",
             "duration": "Duration", "hr": "Avg HR (BPM)",
             "ee": "EE (kJ/min)", "ee_class": "EE level",
             "cvl": "CVL (%)", "cvl_class": "CVL level"},
            {"task": 55, "activity": 190, "duration": 100, "hr": 120,
             "ee": 105, "ee_class": 160, "cvl": 90, "cvl_class": 190},
            left_cols=("activity",), height=2)

        ttk.Label(frame, textvariable=self.work_status_var,
                  style="Status.TLabel").pack(anchor="w", pady=(10, 0))

    # ========================================================
    # RESULTS TAB
    # ========================================================

    def build_results_tab(self):

        frame = ttk.Frame(self.results_tab, padding=(0, 6, 0, 0))
        frame.pack(fill="both", expand=True)

        # ----- Toolbar -----
        bar_outer, bar = self.make_card(frame, padding=6)
        bar_outer.pack(fill="x")

        ttk.Button(bar, text="Export session CSV", style="Action.TButton",
                   command=self.export_session).pack(side="left", padx=(0, 8))
        ttk.Button(bar, text="Load saved records",
                   command=self.load_saved_records).pack(side="left", padx=4)

        ttk.Label(
            bar,
            text=("Updates live while recording. Bar chart updates "
                  "automatically with every HR sample and completed task."),
            style="Muted.TLabel").pack(side="right")

        # ----- Total workload: full-width strip at the BOTTOM -----
        # (packed before the table/chart so it always keeps its place)
        sum_outer, sum_card = self.make_card(frame, padding=8)
        sum_outer.pack(side="bottom", fill="x", pady=(6, 0))

        sum_hdr = tk.Frame(sum_card, bg=C["card"])
        sum_hdr.pack(fill="x")

        tk.Label(
            sum_hdr, text="Total workload (time-weighted)",
            bg=C["card"], fg=C["ink"], font=(FONT, 11, "bold")
        ).pack(side="left")

        tk.Label(
            sum_hdr, textvariable=self.sum_note_var,
            bg=C["card"], fg=C["muted"], font=(FONT, 9)
        ).pack(side="right")

        strip = tk.Frame(sum_card, bg=C["card"])
        strip.pack(fill="x", pady=(6, 0))

        specs = [
            ("Total time", self.sum_time_var, "min:sec", C["ink_soft"], None),
            ("HR (time-weighted)", self.sum_hr_var, "BPM", C["heart"], None),
            ("Total EE", self.sum_ee_var, "kJ/min", C["energy"],
             self.sum_ee_class_var),
            ("Total CVL", self.sum_cvl_var, "%", C["cvl_ok"],
             self.sum_cvl_class_var),
            ("Total energy", self.sum_energy_var, "kJ", C["primary"], None),
        ]

        for i, (name, var, unit, color, class_var) in enumerate(specs):
            if i:
                tk.Frame(strip, bg=C["border"], width=1, height=26).pack(
                    side="left")

            box, value_label = self.make_inline_metric(
                strip, name, var, unit, color, class_var)

            # expand=True shares the free width equally, so the groups
            # spread over the whole length of the bar
            box.pack(side="left", expand=True)

            if name == "Total CVL":
                self.sum_cvl_label = value_label
            if name == "Total EE":
                self.sum_ee_label = value_label

        # ----- Table + live bar chart: top, side by side, same size -----
        lower = ttk.Frame(frame)
        lower.pack(fill="both", expand=True, pady=(6, 0))
        lower.columnconfigure(0, weight=1, uniform="res")
        lower.columnconfigure(1, weight=1, uniform="res")
        lower.rowconfigure(0, weight=1)

        t_outer, t_card = self.make_card(
            lower, "Completed tasks", padding=8)
        t_outer.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        self.results_tree = self.make_table(
            t_card,
            ("task", "activity", "duration", "hr", "ee", "ee_level",
             "cvl", "cvl_level"),
            {"task": "#", "activity": "Activity",
             "duration": "Dur.", "hr": "HR",
             "ee": "EE", "ee_level": "EE level",
             "cvl": "CVL %", "cvl_level": "CVL level"},
            {"task": 30, "activity": 100, "duration": 50, "hr": 42,
             "ee": 46, "ee_level": 84, "cvl": 50, "cvl_level": 92},
            left_cols=("activity",), height=8)

        sb = ttk.Scrollbar(self.results_tree.master, orient="vertical",
                           command=self.results_tree.yview)
        sb.pack(side="right", fill="y")
        self.results_tree.configure(yscrollcommand=sb.set)

        c_outer, c_card = self.make_card(
            lower, "Live workload  (EE and CVL per task)", padding=4)
        c_outer.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        if PLOT_AVAILABLE:
            self.live_fig = Figure(figsize=(6.4, 5.2), dpi=100,
                                   facecolor=C["card"])
            self.ax_ee, self.ax_cvl = self.live_fig.subplots(
                2, 1, sharex=True)
            self.live_fig.subplots_adjust(
                left=0.11, right=0.98, top=0.93, bottom=0.2, hspace=0.3)

            self.live_canvas = FigureCanvasTkAgg(
                self.live_fig, master=c_card)
            self.live_canvas.get_tk_widget().pack(fill="both", expand=True)

            self.redraw_live_chart()
        else:
            ttk.Label(
                c_card,
                text="Install matplotlib to see the live chart:\n\n"
                     "pip install matplotlib",
                style="Muted.TLabel", justify="center"
            ).pack(expand=True)

    # ========================================================
    # SERIAL CONNECTION
    # ========================================================

    def start_serial_connection(self):

        global serial_connection
        global serial_thread
        global serial_running

        try:
            serial_connection = serial.Serial(
                SERIAL_PORT, BAUD_RATE, timeout=1)
            serial_connection.reset_input_buffer()
            enlarge_rx_buffer(serial_connection)

            serial_running = True

            self.serial_status_var.set(f"Serial: Connected to {SERIAL_PORT}")
            print("Connected to:", SERIAL_PORT)

            serial_thread = threading.Thread(
                target=self.read_serial, daemon=True)
            serial_thread.start()

        except Exception as e:

            serial_connection = None
            serial_running = False

            self.serial_status_var.set(
                f"Serial: Connection failed ({SERIAL_PORT})")

            print("Serial connection failed:")
            print(e)

    # ========================================================
    # ACTIVITY RECOGNITION (LSTM MODEL + IMU STREAM)
    # ========================================================

    def load_activity_model_async(self):
        """Load TensorFlow + model in the background so the GUI opens fast."""

        def worker():
            try:
                import tensorflow as tf

                model = tf.keras.models.load_model(MODEL_FILE, compile=False)
                scaler = joblib.load(SCALER_FILE)
                label_encoder = joblib.load(ENCODER_FILE)

                # Make sure the files belong to the 24-feature model
                scaler_features = getattr(scaler, "n_features_in_", NUM_FEATURES)
                if scaler_features != NUM_FEATURES:
                    raise ValueError(
                        f"scaler.pkl expects {scaler_features} features but "
                        f"this model uses {NUM_FEATURES}. Use the scaler "
                        "saved with best_har_lstm.keras.")

                in_shape = model.input_shape
                if isinstance(in_shape, tuple) and len(in_shape) == 3:
                    if in_shape[2] not in (None, NUM_FEATURES) or \
                            in_shape[1] not in (None, WINDOW_SIZE):
                        raise ValueError(
                            f"Model input shape is {in_shape}; expected "
                            f"(None, {WINDOW_SIZE}, {NUM_FEATURES}).")

                out_shape = model.output_shape
                if isinstance(out_shape, tuple) and out_shape[-1] is not None:
                    if out_shape[-1] != len(label_encoder.classes_):
                        raise ValueError(
                            f"The model has {out_shape[-1]} outputs but "
                            f"label_encoder.pkl has "
                            f"{len(label_encoder.classes_)} classes. The "
                            "encoder does not belong to this model.")

                self.har_predictor.set_artifacts(model, scaler, label_encoder)
                self.activity_classes = list(self.har_predictor.classes)

                # Show exactly which files are used (stale copies are a
                # common cause of wrong labels)
                for path in (MODEL_FILE, SCALER_FILE, ENCODER_FILE):
                    print("HAR file:", path, "| modified",
                          time.ctime(os.path.getmtime(path)))
                print("HAR classes (index order):",
                      list(enumerate(self.activity_classes)))

                # Warm-up: the first call is slow and would stall the stream
                model(np.zeros((1, WINDOW_SIZE, NUM_FEATURES),
                               dtype=np.float32), training=False)

                print("Activity model ready:", self.activity_classes)
                self.root.after(0, self.on_activity_model_ready)

            except Exception as e:
                print("Activity model failed to load:", e)
                self.root.after(0, self.on_activity_model_failed, str(e))

        threading.Thread(target=worker, daemon=True).start()

    def on_activity_model_ready(self):
        self.start_har_worker()

        # Offer the model's own classes in the manual-activity dropdown
        self.activity_combo["values"] = (
            [AUTO_ACTIVITY]
            + [display_activity(c) for c in self.activity_classes])

        if IMU_SERIAL_PORT:
            self.ml_status_var.set("Activity: Waiting for IMU...")
            self.activity_conf_var.set("waiting for IMU")
            self.start_imu_connection()
        else:
            self.ml_status_var.set(f"Activity: Ready ({SERIAL_PORT})")
            self.activity_conf_var.set(f"listening on {SERIAL_PORT}")

    def on_activity_model_failed(self, message):
        self.ml_status_var.set("Activity: Model failed")
        self.activity_conf_var.set("model not loaded")
        messagebox.showerror(
            "Activity Model Error",
            "The activity-recognition model could not be loaded.\n"
            "Activities will be saved as 'Unknown' unless you enter them "
            "manually.\n\n"
            "Check that tensorflow and joblib are installed and that "
            "best_har_lstm.keras, scaler.pkl and label_encoder.pkl (the "
            "24-feature set) are in the same folder as this script.\n\n"
            + message)

    def start_imu_connection(self):

        global imu_connection
        global imu_running

        if not IMU_SERIAL_PORT:
            return

        try:
            imu_connection = serial.Serial(
                IMU_SERIAL_PORT, IMU_BAUD_RATE, timeout=1)
            enlarge_rx_buffer(imu_connection)
            time.sleep(2)

            imu_running = True
            print("IMU connected to:", IMU_SERIAL_PORT)

            threading.Thread(
                target=self.read_imu_serial, daemon=True).start()

        except Exception as e:
            imu_connection = None
            imu_running = False
            self.ml_status_var.set("Activity: IMU not connected")
            self.activity_conf_var.set(f"no IMU on {IMU_SERIAL_PORT}")
            print(f"IMU connection failed ({IMU_SERIAL_PORT}):", e)

    def start_har_worker(self):
        global har_running

        if har_running:
            return

        har_running = True
        threading.Thread(target=self.har_worker_loop, daemon=True).start()

    def har_worker_loop(self):
        """Runs the LSTM so the serial reader never waits for it."""

        while har_running:

            try:
                window = self.har_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                activity, confidence, wrist_swing, hip_bounce = \
                    self.har_predictor.predict(window)
            except Exception as e:
                print("HAR inference error:", e)
                continue

            print(
                f"[{time.strftime('%H:%M:%S')}] Activity: {activity:20s} | "
                f"Conf: {confidence * 100:5.1f}% | "
                f"WristSwing: {wrist_swing:5.1f} | HipBounce: {hip_bounce:.3f}")

            self.root.after(0, self.update_activity,
                            display_activity(activity), confidence * 100.0)

    def handle_imu_parts(self, parts):
        """
        Parses HIP/WRIST CSV fields:
        0:Tag, 1:Packet, 2:Time_ms, 3:AX, 4:AY, 5:AZ, 6:GX, 7:GY, 8:GZ, 9:Pitch, 10:Roll, 11:Yaw, 12:RSSI
        """
        tag = parts[0].strip().upper()
        if tag not in ("HIP", "WRIST") or len(parts) < 11:
            return

        try:
            selected_8_features = [float(x) for x in parts[3:11]]
        except ValueError:
            return

        window = self.har_predictor.add_packet(tag, selected_8_features)

        report = self.har_predictor.stats_report()
        if report:
            print(report)

        if window is not None:
            try:
                self.har_queue.put_nowait(window)
            except queue.Full:
                try:
                    self.har_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    self.har_queue.put_nowait(window)
                except queue.Full:
                    pass

    def read_imu_serial(self):
        """Read HIP + WRIST readings from a dedicated IMU port if configured."""

        global imu_connection
        global imu_running

        while imu_running:

            try:
                line = imu_connection.readline().decode(
                    "utf-8", errors="ignore").strip()

                if not line:
                    continue

                if line.startswith("ESP32:"):
                    line = line.split("ESP32:", 1)[1].strip()

                parts = [p.strip() for p in line.split(",")]
                self.handle_imu_parts(parts)

            except Exception as e:
                if imu_running:
                    print("IMU error:", e)
                    time.sleep(1)

    def update_activity(self, activity, confidence_pct):

        self.current_activity = activity
        self.activity_var.set(activity.upper())
        self.activity_conf_var.set(f"{confidence_pct:.1f}% confidence")
        self.ml_status_var.set(f"Activity: {activity.upper()}")

    def get_current_activity(self):
        """Manual activity if one is set, otherwise the ML prediction."""
        manual = self.manual_activity_var.get().strip()
        if manual and manual != AUTO_ACTIVITY:
            return manual
        return self.current_activity

    # ========================================================
    # SERIAL READING THREAD (UNIFIED HR + HIP + WRIST)
    # ========================================================

    def read_serial(self):

        global serial_connection
        global serial_running
        global latest_bpm

        while serial_running:

            if serial_connection is None:
                time.sleep(1)
                continue

            try:
                raw_line = serial_connection.readline().decode(
                    "utf-8", errors="ignore").strip()

                if raw_line == "":
                    continue

                line = raw_line
                if line.startswith("ESP32:"):
                    line = line.split("ESP32:", 1)[1].strip()

                parts = [p.strip() for p in line.split(",")]
                tag = parts[0].upper()

                # Printing every IMU line (100+ per second) slows the reader
                if tag not in ("HIP", "WRIST"):
                    print("ESP32:", raw_line)

                # 1. Handle Heart Rate lines: "HR,<timestamp>,<bpm>" or "BPM,<timestamp>,<bpm>"
                if len(parts) >= 3 and tag in ("HR", "BPM"):
                    try:
                        bpm = float(parts[2])
                        if 30 <= bpm <= 220:
                            latest_bpm = bpm
                            self.root.after(0, self.receive_live_bpm, bpm)
                    except ValueError:
                        pass

                # Fallback for legacy "BPM: 67" format
                elif "BPM:" in line:
                    match = re.search(r"BPM:\s*(\d+(?:\.\d+)?)", line)
                    if match:
                        bpm = float(match.group(1))
                        if 30 <= bpm <= 220:
                            latest_bpm = bpm
                            self.root.after(0, self.receive_live_bpm, bpm)

                # 2. Handle HIP / WRIST IMU lines on the unified serial port
                elif IMU_SERIAL_PORT is None and tag in ("HIP", "WRIST"):
                    self.handle_imu_parts(parts)

            except Exception as e:

                if serial_running:
                    print("Serial error:", e)
                    time.sleep(1)

    # ========================================================
    # RECEIVE LIVE BPM
    # ========================================================

    def receive_live_bpm(self, bpm):

        self.latest_live_bpm = bpm

        self.live_status_var.set(f"Live HR: {bpm:.1f} BPM")

        # Feed the same stream to the automatic resting-HR recorder.
        self.record_resting_bpm(bpm)

        if self.live_hr_enabled:

            now = datetime.now()

            if self.last_live_sample_time is None:
                self.last_live_sample_time = now
                self.process_work_sample(bpm, now)
            else:
                elapsed = (now - self.last_live_sample_time).total_seconds()

                if elapsed >= LIVE_SAMPLE_INTERVAL:
                    self.last_live_sample_time = now
                    self.process_work_sample(bpm, now)

    # ========================================================
    # START / STOP LIVE HR
    # ========================================================

    def start_live_hr(self):

        person_id = self.person_id_var.get().strip()

        if not person_id:
            messagebox.showwarning("No Worker", "Select a worker first.")
            return

        con = get_db()
        cur = con.cursor()
        cur.execute("""
            SELECT resting_hr, hrmax FROM workers WHERE person_id=?
        """, (person_id,))
        worker = cur.fetchone()
        con.close()

        if not worker:
            messagebox.showwarning(
                "Worker Not Found", "Register the worker first.")
            return

        if worker[0] is None:
            messagebox.showwarning(
                "Resting HR Required",
                "Measure and save the worker's resting HR first.")
            return

        # Every start begins a new session
        self.work_records = []
        self.work_start_time = None
        self.last_sample_time = None
        self.reset_task_state()
        self.alert_hold_until = 0.0
        self.reset_current_display()
        self.on_tasks_changed()

        self.live_hr_enabled = True
        self.last_live_sample_time = None

        self.start_live_button.config(state="disabled")
        self.stop_live_button.config(state="normal")

        self.live_status_var.set("Live HR: Waiting for BPM...")
        self.work_status_var.set("Live HR recording started")

    def stop_live_hr(self):

        self.live_hr_enabled = False
        self.last_live_sample_time = None

        self.start_live_button.config(state="normal")
        self.stop_live_button.config(state="disabled")

        self.live_status_var.set("Live HR: OFF")

        self.flush_current_task()

        self.work_status_var.set(
            f"Recording stopped. {len(self.work_records)} samples and "
            f"{len(self.tasks)} tasks saved.")

    # ========================================================
    # TASK LOGIC (workload by activity and time)
    # ========================================================

    def reset_task_state(self):
        self.tasks = []
        self.task_number = 0
        self.cur_task = None       # running task
        self.pending = None        # unconfirmed activity change

    @staticmethod
    def new_task(activity, start):
        return {"activity": activity, "start": start, "last": start,
                "sum": 0.0, "count": 0}

    @staticmethod
    def task_add(task, when, bpm):
        task["sum"] += bpm
        task["count"] += 1
        task["last"] = when

    def close_task(self, ctx, end_time):

        t = self.cur_task

        if not t or t["count"] == 0:
            self.cur_task = None
            return

        hr_avg = t["sum"] / t["count"]
        duration_min = max(
            0.0, (end_time - t["start"]).total_seconds()) / 60.0

        ee, energy_kj, cvl = task_metrics(
            hr_avg, duration_min, ctx["hrrest"], ctx["hrmax"])

        self.task_number += 1

        base = self.work_start_time or t["start"]

        task = {
            "task_no": self.task_number,
            "activity": t["activity"],
            "start_time": t["start"].strftime("%Y-%m-%d %H:%M:%S"),
            "end_time": end_time.strftime("%Y-%m-%d %H:%M:%S"),
            "start_min": (t["start"] - base).total_seconds() / 60.0,
            "end_min": (end_time - base).total_seconds() / 60.0,
            "duration_min": duration_min,
            "hr_avg": hr_avg,
            "ee": ee,
            "energy_kj": energy_kj,
            "cvl": cvl
        }

        self.tasks.append(task)
        self.cur_task = None

        level = alert_level(ee, cvl)
        if level:
            self.hold_alert(
                level,
                "Task finished.  " + alert_message(
                    level, t["activity"], ee, cvl))

        ctx["cur"].execute(
            INSERT_TASK_SQL, task_to_row(ctx["person_id"], task))

        self.hr_ref = (ctx["person_id"], ctx["hrrest"], ctx["hrmax"])

        # Table, totals and chart update every time a task finishes
        self.on_tasks_changed()

    def update_task_tracking(self, ctx, activity, bpm, now):

        t = self.cur_task

        if t is None:
            self.cur_task = self.new_task(activity, now)
            self.task_add(self.cur_task, now, bpm)
            self.pending = None
            return

        # Samples recorded before the first prediction (the model needs
        # about 3 s of data) belong to the first real activity
        if t["activity"] == UNKNOWN_ACTIVITY and activity != UNKNOWN_ACTIVITY:
            t["activity"] = activity

        if activity == t["activity"]:
            if self.pending:
                for when, value in self.pending["samples"]:
                    self.task_add(t, when, value)
                self.pending = None
            self.task_add(t, now, bpm)
            return

        # Activity differs from the running task
        if self.pending and self.pending["activity"] == activity:
            self.pending["samples"].append((now, bpm))
        else:
            if self.pending:
                # A different short-lived activity: keep it in the task
                for when, value in self.pending["samples"]:
                    self.task_add(t, when, value)
            self.pending = {"activity": activity, "samples": [(now, bpm)]}

        first_time = self.pending["samples"][0][0]

        if (now - first_time).total_seconds() >= MIN_TASK_SECONDS:
            samples = self.pending["samples"]
            new_activity = self.pending["activity"]
            self.pending = None

            self.close_task(ctx, first_time)

            self.cur_task = self.new_task(new_activity, first_time)
            for when, value in samples:
                self.task_add(self.cur_task, when, value)

    def flush_current_task(self):
        """On stop: close the running task at its last sample."""

        t = self.cur_task
        self.pending = None

        if not t:
            self.reset_current_display()
            return

        person_id = self.person_id_var.get().strip()

        if person_id:
            con = get_db()
            cur = con.cursor()
            cur.execute("""
                SELECT resting_hr, hrmax FROM workers WHERE person_id=?
            """, (person_id,))
            worker = cur.fetchone()

            if worker and worker[0] is not None:
                self.close_task({
                    "person_id": person_id,
                    "hrrest": worker[0],
                    "hrmax": worker[1],
                    "cur": cur
                }, t["last"])
                con.commit()

            con.close()

        self.cur_task = None
        self.reset_current_display()

    # ========================================================
    # DISPLAY HELPERS
    # ========================================================

    def cvl_color(self, cvl):
        return classify_cvl(cvl)[2]

    def ee_color(self, ee):
        return classify_ee(ee)[2]

    def style_level(self, value_label, color):
        value_label.config(fg=color)
        label = getattr(value_label, "class_label", None)
        if label is not None:
            label.config(fg=color)

    def reset_current_display(self):
        self.task_title_var.set("Current task: waiting for data")
        self.dur_var.set("--")
        self.avg_hr_var.set("--")
        self.ee_var.set("--")
        self.cvl_var.set("--")
        self.ee_class_var.set("")
        self.cvl_class_var.set("")
        self.cvl_num_var.set("--")
        self.cvl_den_var.set("--")
        self.cvl_res_var.set("")
        self.ee_calc_var.set("= --")
        self.style_level(self.cvl_value_label, C["cvl_ok"])
        self.style_level(self.ee_value_label, C["energy"])

        self.live_alert = (0, None)
        self.refresh_alert()

    def update_current_display(self, now, hrrest, hrmax):

        t = self.cur_task

        if not t or t["count"] == 0:
            return

        duration_min = max(0.0, (now - t["start"]).total_seconds()) / 60.0
        hr_avg = t["sum"] / t["count"]

        ee, energy_kj, cvl = task_metrics(
            hr_avg, duration_min, hrrest, hrmax)

        _, ee_label, ee_color = classify_ee(ee)
        _, cvl_label, cvl_color = classify_cvl(cvl)

        self.task_title_var.set(f"Current task: {t['activity'].upper()}")
        self.dur_var.set(format_duration(duration_min))
        self.avg_hr_var.set(f"{hr_avg:.1f}")
        self.ee_var.set(f"{ee:.2f}")
        self.cvl_var.set(f"{cvl:.1f}")
        self.ee_class_var.set(ee_label)
        self.cvl_class_var.set(cvl_label)
        self.style_level(self.ee_value_label, ee_color)
        self.style_level(self.cvl_value_label, cvl_color)

        # The same formulas with the live numbers filled in
        self.cvl_num_var.set(f"{hr_avg:.1f} \u2212 {hrrest:.1f}")
        self.cvl_den_var.set(f"{hrmax:.1f} \u2212 {hrrest:.1f}")
        self.cvl_res_var.set(f"\u00d7 100 = {cvl:.1f} %")
        self.ee_calc_var.set(
            f"= 0.159 \u00d7 {hr_avg:.1f} \u2212 8.72 = {ee:.2f} kJ/min")

        # Alert for the running task (the average needs a little time to
        # settle, so very young tasks do not raise alerts)
        level = (alert_level(ee, cvl)
                 if duration_min * 60.0 >= ALERT_MIN_TASK_SECONDS else 0)

        self.live_alert = (
            level, alert_message(level, t["activity"], ee, cvl)
            if level else None)

        self.refresh_alert()

    # ========================================================
    # WORKLOAD ALERT BANNER
    # ========================================================

    def hold_alert(self, level, message):
        """Keep the alert of a finished task on screen for a while."""
        self.alert_hold_level = level
        self.alert_hold_msg = message
        self.alert_hold_until = time.monotonic() + ALERT_HOLD_SECONDS
        self.refresh_alert()

    def refresh_alert(self):

        now = time.monotonic()

        level, message = self.live_alert

        if level == 0 and now < self.alert_hold_until:
            level, message = self.alert_hold_level, self.alert_hold_msg

        if level == 0 or not message:
            level, message = 0, ALERT_OK_TEXT

        escalated = level > self.alert_level
        self.alert_level = level

        self.alert_var.set(message)

        if level >= 2:
            bg = (C["alert_crit_bg"] if self.blink_on
                  else C["alert_crit_bg2"])
            fg = C["alert_crit_fg"]
        elif level == 1:
            bg, fg = C["alert_warn_bg"], C["alert_warn_fg"]
        else:
            bg, fg = C["alert_ok_bg"], C["alert_ok_fg"]

        self.alert_label.config(bg=bg, fg=fg)

        if level > 0:
            repeat = (level >= 2 and
                      now - self.last_alert_beep >= ALERT_REPEAT_SECONDS)

            if escalated or repeat:
                self.last_alert_beep = now

                if escalated:
                    print("WORKLOAD ALERT:", message)

                if ALERT_BEEP:
                    try:
                        self.root.bell()
                    except Exception:
                        pass

    def blink_alert(self):
        """Makes the danger banner flash and lets finished-task alerts
        expire."""
        self.blink_on = not self.blink_on
        self.refresh_alert()
        self.root.after(500, self.blink_alert)

    def task_row_values(self, t):
        return (
            t["task_no"],
            t["activity"],
            format_duration(t["duration_min"]),
            f"{t['hr_avg']:.1f}",
            f"{t['ee']:.2f}",
            classify_ee(t["ee"])[1],
            f"{t['cvl']:.1f}",
            classify_cvl(t["cvl"])[1]
        )

    def refresh_prev_table(self):
        """Show the two most recently completed tasks, newest first."""

        for item in self.prev_tree.get_children():
            self.prev_tree.delete(item)

        for t in reversed(self.tasks[-2:]):
            self.insert_row(self.prev_tree, self.task_row_values(t),
                            level=alert_level(t["ee"], t["cvl"]))

    # ========================================================
    # PROCESS WORK SAMPLE
    # ========================================================

    def process_work_sample(self, bpm, now=None):

        person_id = self.person_id_var.get().strip()

        if not person_id:
            return

        if now is None:
            now = datetime.now()

        try:
            bpm = float(bpm)
        except (TypeError, ValueError):
            return

        if bpm < 30 or bpm > 220:
            return

        # Manual activity if set, otherwise the ML prediction
        activity = self.get_current_activity()

        con = get_db()
        cur = con.cursor()
        cur.execute("""
            SELECT resting_hr, hrmax FROM workers WHERE person_id=?
        """, (person_id,))
        worker = cur.fetchone()

        if not worker or worker[0] is None:
            con.close()
            return

        hrrest, hrmax = worker
        self.hr_ref = (person_id, hrrest, hrmax)

        try:
            if self.work_start_time is None:
                self.work_start_time = now

            elapsed_min = (now - self.work_start_time).total_seconds() / 60.0

            record = {
                "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
                "elapsed_min": elapsed_min,
                "activity": activity,
                "bpm": bpm,
                "ee": None,     # EE and CVL are calculated per task
                "cvl": None
            }

            self.work_records.append(record)
            self.last_sample_time = now

            cur.execute(INSERT_RECORD_SQL, record_to_row(person_id, record))

            ctx = {"person_id": person_id, "hrrest": hrrest,
                   "hrmax": hrmax, "cur": cur}

            self.update_task_tracking(ctx, activity, bpm, now)

            con.commit()
        finally:
            con.close()

        self.update_current_display(now, hrrest, hrmax)
        self.refresh_live_results()

        self.work_status_var.set(
            f"Recording: {len(self.work_records)} samples | "
            f"Live BPM: {bpm:.1f} | Tasks completed: {len(self.tasks)}")

    # ========================================================
    # WORKER DATABASE FUNCTIONS
    # ========================================================

    def save_worker(self):

        person_id = self.person_id_var.get().strip()
        name = self.name_var.get().strip()
        age_text = self.age_var.get().strip()
        gender = self.gender_var.get()

        if not person_id or not name or not age_text:
            messagebox.showwarning(
                "Missing Information",
                "Please enter Person ID, Name and Age.")
            return

        try:
            age = int(age_text)
            if age <= 0 or age > 100:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid Age", "Please enter a valid age.")
            return

        hrmax = 208 - (0.7 * age)

        con = get_db()
        cur = con.cursor()
        cur.execute("""
            INSERT INTO workers
            (person_id, name, age, gender, resting_hr, hrmax, created_at)
            VALUES (?, ?, ?, ?, NULL, ?, ?)
            ON CONFLICT(person_id)
            DO UPDATE SET
                name=excluded.name,
                age=excluded.age,
                gender=excluded.gender,
                hrmax=excluded.hrmax
        """, (person_id, name, age, gender, hrmax,
              datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        con.commit()
        con.close()

        self.hr_ref = None

        self.hrmax_var.set(f"{hrmax:.1f} BPM")

        self.load_workers()
        self.update_selected_worker_labels()

        messagebox.showinfo(
            "Saved", f"{person_id} has been registered/updated.")

    def load_workers(self):

        if hasattr(self, "worker_tree"):
            for item in self.worker_tree.get_children():
                self.worker_tree.delete(item)

        con = get_db()
        cur = con.cursor()
        cur.execute("""
            SELECT person_id, name, age, gender, resting_hr, hrmax, created_at
            FROM workers ORDER BY person_id
        """)
        rows = cur.fetchall()
        con.close()

        for row in rows:
            display = list(row)

            if display[4] is not None:
                display[4] = f"{display[4]:.1f}"

            if display[5] is not None:
                display[5] = f"{display[5]:.1f}"

            self.insert_row(self.worker_tree, display)

    def select_worker(self, event=None):

        selected = self.worker_tree.selection()

        if not selected:
            return

        values = self.worker_tree.item(selected[0], "values")

        self.person_id_var.set(values[0])
        self.name_var.set(values[1])
        self.age_var.set(values[2])
        self.gender_var.set(values[3])

        if values[4] and values[4] != "None":
            self.rest_hr_var.set(f"{float(values[4]):.1f} BPM")
        else:
            self.rest_hr_var.set("Not measured")

        if values[5] and values[5] != "None":
            self.hrmax_var.set(f"{float(values[5]):.1f} BPM")

        self.update_selected_worker_labels()
        self.notebook.select(self.rest_tab)

    def clear_worker(self):

        self.person_id_var.set("")
        self.name_var.set("")
        self.age_var.set("")
        self.gender_var.set("Male")

        self.rest_hr_var.set("Not measured")
        self.hrmax_var.set("--")

        self.update_selected_worker_labels()

    def delete_worker(self):

        person_id = self.person_id_var.get().strip()

        if not person_id:
            messagebox.showwarning("No Worker", "Select a worker first.")
            return

        answer = messagebox.askyesno(
            "Delete Worker",
            f"Delete {person_id} and all associated records?")

        if not answer:
            return

        con = get_db()
        cur = con.cursor()
        cur.execute(
            "DELETE FROM workload_records WHERE person_id=?", (person_id,))
        cur.execute(
            "DELETE FROM workload_tasks WHERE person_id=?", (person_id,))
        cur.execute("DELETE FROM workers WHERE person_id=?", (person_id,))
        con.commit()
        con.close()

        self.clear_worker()
        self.load_workers()

    def clear_resting(self):

        if self.rest_recording:
            self.stop_resting_recorder(silent=True)

        self.resting_values.clear()
        self.rest_minute_values = [[], [], []]

        self.rest_hr_var.set("Not measured")
        self.hrmax_var.set("--")

        self.rest_timer_var.set("00:00")
        self.rest_progress["value"] = 0
        self.rest_record_status_var.set("Ready to start")
        self.rest_live_bpm_var.set("-- BPM")
        self.rest_min1_var.set("-- BPM")
        self.rest_min2_var.set("-- BPM")
        self.rest_min3_var.set("-- BPM")

        self.rest_status_var.set("Ready")

    # ========================================================
    # SAVED RECORDS
    # ========================================================

    def load_saved_records(self):

        person_id = self.person_id_var.get().strip()

        if not person_id:
            messagebox.showwarning("No Worker", "Select a worker first.")
            return

        con = get_db()
        cur = con.cursor()
        cur.execute("""
            SELECT timestamp, elapsed_min, activity, bpm
            FROM workload_records
            WHERE person_id=?
            ORDER BY record_id
        """, (person_id,))
        rows = cur.fetchall()

        cur.execute("""
            SELECT task_no, activity, start_time, end_time, start_min,
                   end_min, duration_min, hr_avg, ee, energy_kj, cvl
            FROM workload_tasks
            WHERE person_id=?
            ORDER BY task_id
        """, (person_id,))
        task_rows = cur.fetchall()
        con.close()

        self.work_records = [{
            "timestamp": r[0], "elapsed_min": r[1], "activity": r[2],
            "bpm": r[3]
        } for r in rows]

        self.tasks = [{
            "task_no": t[0], "activity": t[1], "start_time": t[2],
            "end_time": t[3], "start_min": t[4], "end_min": t[5],
            "duration_min": t[6], "hr_avg": t[7], "ee": t[8],
            "energy_kj": t[9], "cvl": t[10]
        } for t in task_rows]

        self.on_tasks_changed()

        messagebox.showinfo(
            "Records Loaded",
            f"{len(rows)} samples and {len(task_rows)} tasks loaded "
            f"for {person_id}.")

    # ========================================================
    # RESULTS: TABLE, TOTALS (TIME-WEIGHTED) AND LIVE BAR CHART
    # ========================================================

    def get_hr_ref(self):
        """Return (HRrest, HRmax) of the selected worker, or None."""

        person_id = self.person_id_var.get().strip()

        if not person_id:
            return None

        if self.hr_ref and self.hr_ref[0] == person_id:
            return self.hr_ref[1], self.hr_ref[2]

        con = get_db()
        cur = con.cursor()
        cur.execute("""
            SELECT resting_hr, hrmax FROM workers WHERE person_id=?
        """, (person_id,))
        worker = cur.fetchone()
        con.close()

        if worker and worker[0] is not None and worker[1] is not None:
            self.hr_ref = (person_id, worker[0], worker[1])
            return worker[0], worker[1]

        return None

    def on_tasks_changed(self):
        """Called when a task is completed (or the task list is reset or
        loaded): refresh every table, the totals and the chart."""

        self.refresh_prev_table()
        self.refresh_results_table()
        self.update_summary()
        self.redraw_live_chart()

    def on_tab_changed(self, event=None):
        if self.notebook.select() == str(self.results_tab):
            self.redraw_live_chart()

    def refresh_live_results(self):
        """Called for every new HR sample."""

        if INCLUDE_RUNNING_TASK_IN_TOTAL:
            self.update_summary()

        if self.notebook.select() == str(self.results_tab):
            self.redraw_live_chart()

    def results_row_values(self, t):
        return (
            t["task_no"],
            t["activity"],
            format_duration(t["duration_min"]),
            f"{t['hr_avg']:.1f}",
            f"{t['ee']:.2f}",
            EE_LEVELS[classify(t["ee"], EE_BOUNDS)][1],
            f"{t['cvl']:.1f}",
            CVL_LEVELS[classify(t["cvl"], CVL_BOUNDS)][1]
        )

    def refresh_results_table(self):

        for item in self.results_tree.get_children():
            self.results_tree.delete(item)

        for t in self.tasks:
            self.insert_row(self.results_tree, self.results_row_values(t),
                            level=alert_level(t["ee"], t["cvl"]))

        children = self.results_tree.get_children()
        if children:
            self.results_tree.see(children[-1])

    def running_task_values(self):
        """(hr_avg, duration_min, start_min, end_min, activity) of the running task."""

        t = self.cur_task

        if not t or t["count"] == 0 or self.work_start_time is None:
            return None

        base = self.work_start_time
        start_min = (t["start"] - base).total_seconds() / 60.0
        end_min = (t["last"] - base).total_seconds() / 60.0

        return (t["sum"] / t["count"], max(0.0, end_min - start_min),
                start_min, end_min, t["activity"])

    def update_summary(self):

        ref = self.get_hr_ref()

        items = [(t["hr_avg"], t["duration_min"]) for t in self.tasks]

        if INCLUDE_RUNNING_TASK_IN_TOTAL:
            run = self.running_task_values()
            if run:
                items.append((run[0], run[1]))

        summary = (time_weighted_summary(items, ref[0], ref[1])
                   if ref and items else None)

        if not summary:
            for var in (self.sum_time_var, self.sum_hr_var, self.sum_ee_var,
                        self.sum_cvl_var, self.sum_energy_var):
                var.set("--")
            self.sum_ee_class_var.set("")
            self.sum_cvl_class_var.set("")
            self.style_level(self.sum_ee_label, C["energy"])
            self.style_level(self.sum_cvl_label, C["cvl_ok"])
            self.sum_note_var.set("No completed task yet.")
            return

        self.sum_time_var.set(format_duration(summary["total_min"]))
        self.sum_hr_var.set(f"{summary['hr_twa']:.1f}")
        self.sum_ee_var.set(f"{summary['ee']:.2f}")
        self.sum_cvl_var.set(f"{summary['cvl']:.1f}")
        self.sum_energy_var.set(f"{summary['energy_kj']:.1f}")
        _, ee_label, ee_color = classify_ee(summary["ee"])
        _, cvl_label, cvl_color = classify_cvl(summary["cvl"])

        self.sum_ee_class_var.set(ee_label)
        self.sum_cvl_class_var.set(cvl_label)
        self.style_level(self.sum_ee_label, ee_color)
        self.style_level(self.sum_cvl_label, cvl_color)

        self.sum_note_var.set(
            f"Based on {summary['tasks']} completed task(s)")

    def style_axis(self, ax, title, unit):
        ax.set_facecolor(C["card"])
        ax.set_title(title, loc="left", fontsize=11,
                     fontweight="bold", color=C["ink"], pad=6)
        ax.set_ylabel(unit, fontsize=10, color=C["muted"])
        ax.tick_params(colors=C["muted"], labelsize=9)
        ax.grid(True, axis="y", color="#E3EAE8", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(C["border"])

    def redraw_live_chart(self):
        """Automatically updating bar chart of EE and CVL per task.
        Completed tasks are solid bars; the active running task is a
        hatched bar that updates with every incoming HR sample."""

        if not PLOT_AVAILABLE or not hasattr(self, "live_canvas"):
            return

        bars_data = []
        for t in self.tasks:
            label = (f"#{t['task_no']} {t['activity']}\n"
                     f"({format_duration(t['duration_min'])})")
            bars_data.append((label, t["ee"], t["cvl"], False))

        ref = self.get_hr_ref()
        run = self.running_task_values()

        if run and ref:
            ee, _, cvl = task_metrics(run[0], run[1], ref[0], ref[1])
            next_no = len(self.tasks) + 1
            label = (f"#{next_no} {run[4]} [Live]\n"
                     f"({format_duration(run[1])})")
            bars_data.append((label, ee, cvl, True))

        self.ax_ee.clear()
        self.ax_cvl.clear()

        self.style_axis(self.ax_ee, "Energy expenditure (EE) per task", "kJ/min")
        self.style_axis(self.ax_cvl, "Cardiovascular load (CVL) per task", "%")
        self.ax_cvl.set_xlabel("Tasks (chronological order)", fontsize=10,
                               color=C["muted"])

        if not bars_data:
            for ax in (self.ax_ee, self.ax_cvl):
                ax.text(0.5, 0.5, "Waiting for the first task...",
                        transform=ax.transAxes, ha="center", va="center",
                        color=C["muted"], fontsize=11)
            self.live_canvas.draw_idle()
            return

        x = np.arange(len(bars_data))
        labels = [b[0] for b in bars_data]
        ee_vals = [max(0.0, b[1]) for b in bars_data]
        cvl_vals = [max(0.0, b[2]) for b in bars_data]
        is_live = [b[3] for b in bars_data]

        bar_width = 0.52 if len(bars_data) > 2 else 0.36

        ee_colors = [classify_ee(v)[2] for v in ee_vals]

        # ----- Top Bar Chart: Energy Expenditure (EE) -----
        ee_bars = self.ax_ee.bar(
            x, ee_vals, width=bar_width, color=ee_colors,
            edgecolor=C["ink_soft"], linewidth=0.8
        )
        for rect, val, live in zip(ee_bars, [b[1] for b in bars_data], is_live):
            if live:
                rect.set_alpha(0.75)
                rect.set_hatch("//")
                rect.set_linestyle("--")
            self.ax_ee.text(
                rect.get_x() + rect.get_width() / 2.0,
                rect.get_height(),
                f"{val:.2f}",
                ha="center", va="bottom", fontsize=9,
                fontweight="bold", color=C["ink"]
            )

        # ----- Bottom Bar Chart: Cardiovascular Load (CVL) -----
        cvl_colors = [self.cvl_color(v) for v in cvl_vals]
        cvl_bars = self.ax_cvl.bar(
            x, cvl_vals, width=bar_width, color=cvl_colors,
            edgecolor=C["ink_soft"], linewidth=0.8
        )
        for rect, val, live in zip(cvl_bars, [b[2] for b in bars_data], is_live):
            if live:
                rect.set_alpha(0.75)
                rect.set_hatch("//")
                rect.set_linestyle("--")
            self.ax_cvl.text(
                rect.get_x() + rect.get_width() / 2.0,
                rect.get_height(),
                f"{val:.1f}%",
                ha="center", va="bottom", fontsize=9,
                fontweight="bold", color=C["ink"]
            )

        # Warning / danger thresholds taken from the classification tables
        ee_warn = EE_BOUNDS[ALERT_WARN_EE_LEVEL - 1]
        ee_crit = EE_BOUNDS[ALERT_CRIT_EE_LEVEL - 1]
        cvl_warn = CVL_BOUNDS[ALERT_WARN_CVL_LEVEL - 1]
        cvl_crit = CVL_BOUNDS[ALERT_CRIT_CVL_LEVEL - 1]

        self.ax_ee.axhline(ee_warn, color=EE_LEVELS[ALERT_WARN_EE_LEVEL][2],
                           linewidth=1.2, linestyle=":",
                           label=f"Warning ({ee_warn:g})")
        self.ax_ee.axhline(ee_crit, color=EE_LEVELS[ALERT_CRIT_EE_LEVEL][2],
                           linewidth=1.2, linestyle=":",
                           label=f"Danger ({ee_crit:g})")
        self.ax_cvl.axhline(cvl_warn,
                            color=CVL_LEVELS[ALERT_WARN_CVL_LEVEL][2],
                            linewidth=1.2, linestyle=":",
                            label=f"Warning ({cvl_warn:g}%)")
        self.ax_cvl.axhline(cvl_crit,
                            color=CVL_LEVELS[ALERT_CRIT_CVL_LEVEL][2],
                            linewidth=1.2, linestyle=":",
                            label=f"Danger ({cvl_crit:g}%)")

        # Y-axis headroom so bar value labels never clip
        ee_top = max(max(ee_vals) * 1.25, ee_crit + 2.0)
        cvl_top = max(max(cvl_vals) * 1.25, cvl_crit + 15.0)
        self.ax_ee.set_ylim(0, ee_top)
        self.ax_cvl.set_ylim(0, cvl_top)

        self.ax_cvl.set_xticks(x)
        self.ax_cvl.set_xticklabels(labels, fontsize=8.5, color=C["text"])
        self.ax_ee.legend(loc="upper right", fontsize=8.5, frameon=False)
        self.ax_cvl.legend(loc="upper right", fontsize=8.5, frameon=False)

        self.live_canvas.draw_idle()

    # ========================================================
    # EXPORT
    # ========================================================

    def export_session(self):

        if not self.work_records:
            messagebox.showwarning(
                "No Data", "There are no workload records to export.")
            return

        person_id = self.person_id_var.get().strip()

        filename = filedialog.asksaveasfilename(
            title="Save Workload CSV",
            defaultextension=".csv",
            initialfile=f"{person_id}_workload_results.csv",
            filetypes=[("CSV files", "*.csv")])

        if not filename:
            return

        fields = ["timestamp", "elapsed_min", "activity", "bpm"]

        with open(filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.work_records)

        saved = f"Saved:\n{filename}"

        if self.tasks:
            base = (filename[:-4] if filename.lower().endswith(".csv")
                    else filename)
            task_file = base + "_tasks.csv"

            task_fields = ["task_no", "activity", "start_time", "end_time",
                           "duration_min", "hr_avg", "ee", "ee_level",
                           "energy_kj", "cvl", "cvl_level", "alert"]

            rows = []
            for t in self.tasks:
                row = dict(t)
                row["ee_level"] = classify_ee(t["ee"])[1]
                row["cvl_level"] = classify_cvl(t["cvl"])[1]
                row["alert"] = ["none", "warning", "danger"][
                    alert_level(t["ee"], t["cvl"])]
                rows.append(row)

            with open(task_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f, fieldnames=task_fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)

            saved += f"\n{task_file}"

        messagebox.showinfo("Export Complete", saved)

    # ========================================================
    # LABEL UPDATES
    # ========================================================

    def update_selected_worker_labels(self):

        person_id = self.person_id_var.get().strip()

        if not person_id:
            self.rest_worker_label.config(text="No worker selected")
            self.work_worker_label.config(text="No worker selected")
            return

        text = (
            f"Person ID: {person_id}     |     "
            f"Name: {self.name_var.get()}     |     "
            f"Age: {self.age_var.get()}     |     "
            f"Resting HR: {self.rest_hr_var.get()}"
        )

        self.rest_worker_label.config(text=text)
        self.work_worker_label.config(text=text)

    # ========================================================
    # CLOSE PROGRAM
    # ========================================================

    def close_program(self):

        global serial_running
        global serial_connection

        self.live_hr_enabled = False

        self.rest_recording = False
        self.rest_phase = "idle"

        serial_running = False

        global imu_connection
        global imu_running
        global har_running
        har_running = False
        imu_running = False

        if imu_connection is not None:
            try:
                imu_connection.close()
            except Exception:
                pass
            imu_connection = None

        if serial_connection is not None:
            try:
                serial_connection.close()
            except Exception:
                pass
            serial_connection = None

        self.root.destroy()


# ============================================================
# START APPLICATION
# ============================================================

if __name__ == "__main__":

    init_database()

    root = tk.Tk()
    app = WorkloadGUI(root)
    root.mainloop()
