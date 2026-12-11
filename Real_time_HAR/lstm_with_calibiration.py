import os
import time
from collections import deque
import joblib
import numpy as np
import serial
import tensorflow as tf

# ==============================================================================
# 1. SETTINGS
# ==============================================================================
SERIAL_PORT = "COM14"
BAUD_RATE = 115200

MODEL_DIR = "."
MODEL_PATH = os.path.join(MODEL_DIR, "best_har_lstm.keras")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")

WINDOW_SIZE = 150          # 3.0 seconds at 50 Hz
PREDICT_STRIDE = 25        # Updates every 0.5 seconds
SMOOTHING_WINDOW = 2       # Smooths across last 2 windows (1.0 second)
CONFIDENCE_THRESHOLD = 0.50
MAX_GAP_S = 0.15

# ==============================================================================
# 2. LOAD MODEL & HELPER FILES
# ==============================================================================
print("Loading orientation-proof model and helper files...")
model = tf.keras.models.load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
label_encoder = joblib.load(ENCODER_PATH)
CLASSES = [str(c).strip().lower() for c in label_encoder.classes_]
print(f"Ready! Loaded {len(CLASSES)} activities: {CLASSES}\n")

# ==============================================================================
# 3. PARSE ESP32 SERIAL LINES
# ==============================================================================
def parse_esp32_line(raw_line: str):
    line = raw_line.strip()
    if not line:
        return None
    if line.startswith("ESP32:"):
        line = line.split("ESP32:", 1)[1].strip()

    parts = [p.strip() for p in line.split(",")]
    tag = parts[0].upper()

    if tag not in ("HIP", "WRIST") or len(parts) < 11:
        return None

    try:
        selected_8 = [float(x) for x in parts[3:11]]
        return tag, selected_8
    except ValueError:
        return None

# ==============================================================================
# 4. ORIENTATION-PROOF FEATURE CALCULATION (24 FEATURES - MATCHES COLAB)
# ==============================================================================
def enrich_features(X_3d: np.ndarray) -> np.ndarray:
    hip_acc_mag = np.linalg.norm(X_3d[:, :, 0:3], axis=2, keepdims=True)    # Index 12
    hip_gyr_mag = np.linalg.norm(X_3d[:, :, 3:6], axis=2, keepdims=True)    # Index 13
    wrist_acc_mag = np.linalg.norm(X_3d[:, :, 8:11], axis=2, keepdims=True) # Index 14
    wrist_gyr_mag = np.linalg.norm(X_3d[:, :, 11:14], axis=2, keepdims=True)# Index 15

    hip_acc_abs = np.abs(X_3d[:, :, 0:3])       # Indices 0..2
    hip_gyr_abs = np.abs(X_3d[:, :, 3:6])       # Indices 3..5
    wrist_acc_abs = np.abs(X_3d[:, :, 8:11])    # Indices 6..8
    wrist_gyr_abs = np.abs(X_3d[:, :, 11:14])   # Indices 9..11

    hip_pitch_dyn = np.abs(X_3d[:, :, 6:7] - np.mean(X_3d[:, :, 6:7], axis=1, keepdims=True))       # Index 16
    hip_roll_dyn = np.abs(X_3d[:, :, 7:8] - np.mean(X_3d[:, :, 7:8], axis=1, keepdims=True))         # Index 17
    wrist_pitch_dyn = np.abs(X_3d[:, :, 14:15] - np.mean(X_3d[:, :, 14:15], axis=1, keepdims=True)) # Index 18
    wrist_roll_dyn = np.abs(X_3d[:, :, 15:16] - np.mean(X_3d[:, :, 15:16], axis=1, keepdims=True))   # Index 19

    hip_bounce_ch = np.abs(hip_acc_mag - np.mean(hip_acc_mag, axis=1, keepdims=True))               # Index 20
    wrist_swing_ch = np.abs(wrist_gyr_mag - np.mean(wrist_gyr_mag, axis=1, keepdims=True))          # Index 21
    wrist_gyr_diff = np.abs(np.diff(wrist_gyr_mag, axis=1, prepend=wrist_gyr_mag[:, :1, :]))        # Index 22
    wrist_hip_ratio = wrist_gyr_mag / (hip_gyr_mag + 5.0)                                           # Index 23

    return np.concatenate([
        hip_acc_abs, hip_gyr_abs,
        wrist_acc_abs, wrist_gyr_abs,
        hip_acc_mag, hip_gyr_mag,
        wrist_acc_mag, wrist_gyr_mag,
        hip_pitch_dyn, hip_roll_dyn,
        wrist_pitch_dyn, wrist_roll_dyn,
        hip_bounce_ch, wrist_swing_ch,
        wrist_gyr_diff, wrist_hip_ratio
    ], axis=2)  # Total = 24 features

# ==============================================================================
# 5. REAL-TIME HAR PREDICTOR
# ==============================================================================
class RealTimeHARPredictor:
    def __init__(self):
        self.latest_hip = None
        self.latest_wrist = None
        self.hip_arrival_time = None
        self.wrist_arrival_time = None
        self.sample_buffer = deque(maxlen=WINDOW_SIZE)
        self.prob_history = deque(maxlen=SMOOTHING_WINDOW)
        self.samples_since_pred = 0
        self.last_pair_time = None
        self.current_activity = "Buffering..."
        self.current_confidence = 0.0

    def process_packet(self, tag: str, features_8: list):
        now = time.monotonic()

        if tag == "HIP":
            self.latest_hip = features_8
            self.hip_arrival_time = now
        elif tag == "WRIST":
            self.latest_wrist = features_8
            self.wrist_arrival_time = now

        if self.latest_hip is None or self.latest_wrist is None:
            return None

        if abs(self.hip_arrival_time - self.wrist_arrival_time) > 0.10:
            if self.hip_arrival_time < self.wrist_arrival_time:
                self.latest_hip = None
            else:
                self.latest_wrist = None
            return None

        if self.last_pair_time is not None and (now - self.last_pair_time) > MAX_GAP_S:
            self.sample_buffer.clear()
            self.prob_history.clear()
            self.samples_since_pred = 0
        self.last_pair_time = now

        self.sample_buffer.append(self.latest_hip + self.latest_wrist)
        self.latest_hip = None
        self.latest_wrist = None
        self.samples_since_pred += 1

        if len(self.sample_buffer) < WINDOW_SIZE or self.samples_since_pred < PREDICT_STRIDE:
            return None

        self.samples_since_pred = 0

        # Enrich (1, 150, 16) -> (1, 150, 24) and scale
        raw_win = np.array(self.sample_buffer, dtype=np.float32)[np.newaxis, :, :]
        enriched_win = enrich_features(raw_win)
        scaled_win = scaler.transform(enriched_win.reshape(-1, 24)).reshape(1, WINDOW_SIZE, 24)

        probs = model(scaled_win, training=False).numpy()[0].copy()

        # Live movement speed numbers
        hip_bounce = float(np.std(enriched_win[0, :, 12]))   # hip_acc_mag std
        wrist_swing = float(np.std(enriched_win[0, :, 15]))  # wrist_gyr_mag std

        # Stationary-Hip Rule: When hips are still (HipBounce < 0.025g),
        # suppress walking/pushing (and casual hand waving < 38.0) so standing stays standing.
        if hip_bounce < 0.025:
            moving_classes = {"walking", "pusing_trolly", "pushing_wheelchair", "carring_equpment"}
            if wrist_swing < 38.0:
                moving_classes.add("sweeping")

            for idx, name in enumerate(CLASSES):
                if name in moving_classes:
                    probs[idx] = 0.0

            total = np.sum(probs)
            if total > 0:
                probs = probs / total
            elif "standing" in CLASSES:
                probs[CLASSES.index("standing")] = 1.0

        self.prob_history.append(probs)

        avg_probs = np.mean(self.prob_history, axis=0)
        best_idx = int(np.argmax(avg_probs))
        confidence = float(avg_probs[best_idx])

        if confidence >= CONFIDENCE_THRESHOLD:
            self.current_activity = CLASSES[best_idx]
            self.current_confidence = confidence

        return self.current_activity, self.current_confidence, wrist_swing, hip_bounce

# ==============================================================================
# 6. MAIN SERIAL LOOP
# ==============================================================================
def run_realtime_har():
    predictor = RealTimeHARPredictor()
    print(f"Connecting to {SERIAL_PORT} at {BAUD_RATE} baud...")

    with serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1) as ser:
        ser.reset_input_buffer()
        print("Connected! Waiting 3 seconds to fill first buffer...\n")

        while True:
            try:
                raw_bytes = ser.readline()
                if not raw_bytes:
                    continue

                parsed = parse_esp32_line(raw_bytes.decode("utf-8", errors="ignore"))
                if parsed is None:
                    continue

                tag, features_8 = parsed
                result = predictor.process_packet(tag, features_8)

                if result is not None:
                    activity, conf, w_swing, h_bounce = result
                    print(
                        f"[{time.strftime('%H:%M:%S')}] Activity: {activity:20s} | "
                        f"Conf: {conf*100:5.1f}% | WristSwing: {w_swing:5.1f} | HipBounce: {h_bounce:.3f}"
                    )

            except KeyboardInterrupt:
                print("\nStopped.")
                break

if __name__ == "__main__":
    run_realtime_har()
