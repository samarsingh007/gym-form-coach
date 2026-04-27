from ultralytics import YOLO
import cv2
import numpy as np
import threading
import queue
import time
import json
import os
from collections import deque
from datetime import datetime

# ── MODEL ─────────────────────────────────────────────────────────────────────
model = YOLO("yolo11n-pose.pt")

# ── PATHS ─────────────────────────────────────────────────────────────────────
PROFILE_PATH = "user_profile.json"
SESSIONS_DIR = "sessions"

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
CONF_THRESHOLD   = 0.4    # min keypoint confidence to trust a landmark
STAND_ANGLE      = 155    # knee angle above this → standing
DESCENT_START    = 145    # knee angle drops below this → rep started
DEPTH_TOLERANCE  = 10     # degrees of slack added above calibrated depth
CUE_COOLDOWN     = 3.0    # seconds between audio cues
CALIB_REPS       = 3
READY_FRAMES_REQ = 45     # consecutive standing frames before activating (~1.5s)
MIN_REP_DURATION = 0.5    # seconds — faster completions are false detections
MAX_TORSO_LEAN   = 65     # degrees from vertical — above this = "chest up" cue

# ── AUDIO ─────────────────────────────────────────────────────────────────────
_audio_q = queue.Queue()

def _audio_worker():
    import pyttsx3
    engine = pyttsx3.init()
    engine.setProperty('rate', 155)
    while True:
        msg = _audio_q.get()
        if msg is None:
            break
        engine.say(msg)
        engine.runAndWait()

threading.Thread(target=_audio_worker, daemon=True).start()

def speak(msg):
    if _audio_q.empty():
        _audio_q.put(msg)

# ── TEMPORAL SMOOTHER ─────────────────────────────────────────────────────────
class TemporalSmoother:
    """Outlier-rejecting EMA smoother for joint angle time series.

    Single-frame pose estimation errors in gym conditions (baggy clothing,
    partial occlusion, fluorescent lighting) produce angle spikes. This class
    maintains a sliding window and discards frames that deviate more than
    `outlier_thresh` degrees from the recent median before applying EMA.
    """
    def __init__(self, window=7, alpha=0.35, outlier_thresh=25.0):
        self.buf = deque(maxlen=window)
        self.alpha = alpha
        self.outlier_thresh = outlier_thresh
        self.value = None

    def update(self, raw):
        if raw is None:
            return self.value
        if len(self.buf) >= 3:
            median = float(np.median(self.buf))
            if abs(raw - median) > self.outlier_thresh:
                return self.value  # reject outlier, return last good value
        self.buf.append(raw)
        self.value = raw if self.value is None else \
                     self.alpha * raw + (1 - self.alpha) * self.value
        return self.value

    def reset(self):
        self.buf.clear()
        self.value = None

# ── GEOMETRY ──────────────────────────────────────────────────────────────────
def joint_angle(a, b, c):
    """Angle in degrees at vertex b, from points a-b-c."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

def landmarks_ok(kp, conf, *indices):
    """True if all landmarks are confident and have non-zero coordinates."""
    return all(
        conf[i] > CONF_THRESHOLD and kp[i][0] > 0 and kp[i][1] > 0
        for i in indices
    )

def bilateral_knee_angle(kp, conf):
    """Confidence-weighted average of left and right knee angles.

    Using both sides and weighting by the minimum landmark confidence on each
    side gives a more stable reading than committing to one side — if the left
    knee is partially occluded, the right side carries more weight automatically.
    """
    angles, weights = [], []
    for hip_i, knee_i, ankle_i in [(11, 13, 15), (12, 14, 16)]:
        if not landmarks_ok(kp, conf, hip_i, knee_i, ankle_i):
            continue
        hip, knee, ankle = kp[hip_i], kp[knee_i], kp[ankle_i]
        if not (hip[1] < knee[1] < ankle[1]):  # anatomical ordering check
            continue
        angles.append(joint_angle(hip, knee, ankle))
        weights.append(min(conf[hip_i], conf[knee_i], conf[ankle_i]))
    if not angles:
        return None
    return sum(a * w for a, w in zip(angles, weights)) / sum(weights)

def torso_lean_angle(kp, conf):
    """Forward lean of torso from vertical (degrees).

    Computed from the mid-shoulder → mid-hip vector. Zero = perfectly upright,
    larger = more forward lean. Works from a side-on camera view.
    """
    if not landmarks_ok(kp, conf, 5, 6, 11, 12):
        return None
    sh_mid = ((kp[5][0] + kp[6][0]) / 2, (kp[5][1] + kp[6][1]) / 2)
    hi_mid = ((kp[11][0] + kp[12][0]) / 2, (kp[11][1] + kp[12][1]) / 2)
    dx = sh_mid[0] - hi_mid[0]
    dy = hi_mid[1] - sh_mid[1]  # positive = shoulder is above hip (correct)
    return float(np.degrees(np.arctan2(abs(dx), max(dy, 1e-6))))

def lr_symmetry_diff(kp, conf):
    """Absolute difference between left and right knee angles (degrees).

    Lower = more symmetric movement. Only meaningful when both sides are visible.
    """
    left_ok  = landmarks_ok(kp, conf, 11, 13, 15) and kp[11][1] < kp[13][1] < kp[15][1]
    right_ok = landmarks_ok(kp, conf, 12, 14, 16) and kp[12][1] < kp[14][1] < kp[16][1]
    if not (left_ok and right_ok):
        return None
    return abs(joint_angle(kp[11], kp[13], kp[15]) -
               joint_angle(kp[12], kp[14], kp[16]))

# ── SCORING ───────────────────────────────────────────────────────────────────
def compute_rep_score(min_angle, good_depth, torso_samples, symmetry_samples):
    """Composite 0-100 quality score for a single rep.

    Depth     (60 pts): full if min_angle < good_depth, partial if close.
    Torso     (25 pts): full if avg lean < 45°, zero at 70°.
    Symmetry  (15 pts): full if avg L/R diff < 5°, zero at 20°.
    """
    # Depth component
    if min_angle < good_depth:
        depth_score = 60.0
    else:
        depth_score = max(0.0, 60.0 * (1.0 - (min_angle - good_depth) / 30.0))

    # Torso component
    if torso_samples:
        avg_lean = float(np.mean(torso_samples))
        torso_score = min(25.0, max(0.0, 25.0 * (1.0 - (avg_lean - 45.0) / 25.0)))
    else:
        torso_score = 25.0  # no shoulder data → no penalty

    # Symmetry component
    if symmetry_samples:
        avg_sym = float(np.mean(symmetry_samples))
        sym_score = min(15.0, max(0.0, 15.0 * (1.0 - (avg_sym - 5.0) / 15.0)))
    else:
        sym_score = 15.0  # single-side view → no penalty

    return round(depth_score + torso_score + sym_score)

# ── SESSION LOGGING ───────────────────────────────────────────────────────────
os.makedirs(SESSIONS_DIR, exist_ok=True)

def log_rep(data):
    today = datetime.now().strftime("%Y-%m-%d")
    path = os.path.join(SESSIONS_DIR, f"{today}.json")
    session = json.load(open(path)) if os.path.exists(path) else \
              {"date": today, "reps": []}
    session["reps"].append(data)
    with open(path, "w") as f:
        json.dump(session, f, indent=2)

# ── PROFILE ───────────────────────────────────────────────────────────────────
def load_profile():
    if os.path.exists(PROFILE_PATH):
        with open(PROFILE_PATH) as f:
            return json.load(f)
    return None

def save_profile(data):
    with open(PROFILE_PATH, "w") as f:
        json.dump(data, f, indent=2)

# ── STATE ─────────────────────────────────────────────────────────────────────
profile    = load_profile()
mode       = "LIVE" if profile else "CALIBRATION"
good_depth = profile["good_depth"] if profile else 90

state             = "WAITING"
ready_frame_count = 0
rep_count         = 0
min_angle_this_rep = 180.0
rep_start_time    = 0.0
last_cue_t        = 0.0
last_rep_score    = None
last_rep_good     = None

torso_samples     = []
symmetry_samples  = []

calib_angles      = []
calib_done_time   = None

smoother = TemporalSmoother()

# ── MAIN LOOP ─────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Calibration-complete transition screen (3 s hold)
    if calib_done_time is not None:
        if time.time() - calib_done_time > 3.0:
            mode       = "LIVE"
            good_depth = profile["good_depth"]
            state      = "WAITING"
            ready_frame_count = 0
            rep_count  = 0
            min_angle_this_rep = 180.0
            last_rep_score = None
            last_rep_good  = None
            calib_done_time = None
            smoother.reset()
        else:
            h, w = frame.shape[:2]
            ann = frame.copy()
            cv2.rectangle(ann, (w//2-220, h//2-75), (w//2+220, h//2+75), (0, 0, 0), -1)
            cv2.putText(ann, "Calibration complete!", (w//2-190, h//2-20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.putText(ann, f"Depth target: < {profile['good_depth']:.0f} deg",
                        (w//2-190, h//2+20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
            cv2.putText(ann, "Starting live session...", (w//2-190, h//2+55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
            cv2.imshow("Squat Analyzer", ann)
            cv2.waitKey(1)
            continue

    results  = model(frame, verbose=False)
    annotated = results[0].plot()

    kp_data = results[0].keypoints
    angle   = None
    lean    = None
    sym     = None
    landmarks_valid = False

    if kp_data is not None and len(kp_data.xy) > 0:
        kp   = kp_data.xy[0].tolist()
        conf = kp_data.conf[0].tolist() if kp_data.conf is not None else [1.0] * 17

        raw_angle = bilateral_knee_angle(kp, conf)
        angle     = smoother.update(raw_angle)
        lean      = torso_lean_angle(kp, conf)
        sym       = lr_symmetry_diff(kp, conf)
        landmarks_valid = angle is not None

        if landmarks_valid:
            now = time.time()

            # ── WAITING ───────────────────────────────────────────────────────
            if state == "WAITING":
                if angle > STAND_ANGLE:
                    ready_frame_count += 1
                    if ready_frame_count >= READY_FRAMES_REQ:
                        state = "STANDING"
                        speak("Ready")
                else:
                    ready_frame_count = 0

            # ── STANDING ──────────────────────────────────────────────────────
            elif state == "STANDING":
                min_angle_this_rep = 180.0
                torso_samples.clear()
                symmetry_samples.clear()
                if angle < DESCENT_START:
                    state = "IN_REP"
                    rep_start_time = now

            # ── IN_REP ────────────────────────────────────────────────────────
            else:
                min_angle_this_rep = min(min_angle_this_rep, angle)
                if lean is not None:
                    torso_samples.append(lean)
                if sym is not None:
                    symmetry_samples.append(sym)

                # Mid-rep torso cue (fires during descent, not after)
                if mode == "LIVE" and lean is not None and \
                   lean > MAX_TORSO_LEAN and now - last_cue_t > CUE_COOLDOWN:
                    speak("Keep your chest up")
                    last_cue_t = now

                # Rep completion
                if angle > STAND_ANGLE:
                    duration = now - rep_start_time
                    if duration >= MIN_REP_DURATION:
                        if mode == "CALIBRATION":
                            calib_angles.append(min_angle_this_rep)
                            speak(f"Rep {len(calib_angles)} done")
                            if len(calib_angles) >= CALIB_REPS:
                                avg_depth = float(np.mean(calib_angles))
                                profile = {
                                    "good_depth": round(avg_depth + DEPTH_TOLERANCE, 1),
                                    "calibrated_at": time.strftime("%Y-%m-%d %H:%M"),
                                    "calib_rep_angles": [round(a, 1) for a in calib_angles],
                                }
                                save_profile(profile)
                                speak("Calibration complete")
                                calib_done_time = now
                        else:  # LIVE
                            rep_count    += 1
                            last_rep_good  = min_angle_this_rep < good_depth
                            last_rep_score = compute_rep_score(
                                min_angle_this_rep, good_depth,
                                torso_samples, symmetry_samples
                            )
                            log_rep({
                                "rep": rep_count,
                                "timestamp": datetime.now().isoformat(),
                                "min_knee_angle": round(min_angle_this_rep, 1),
                                "good_depth": last_rep_good,
                                "score": last_rep_score,
                                "avg_torso_lean": round(float(np.mean(torso_samples)), 1)
                                                  if torso_samples else None,
                                "avg_symmetry_diff": round(float(np.mean(symmetry_samples)), 1)
                                                     if symmetry_samples else None,
                                "duration_s": round(duration, 2),
                            })
                            if not last_rep_good and now - last_cue_t > CUE_COOLDOWN:
                                speak("Go lower")
                                last_cue_t = now
                    state = "STANDING"
        else:
            angle = None
            if state == "WAITING":
                ready_frame_count = 0

    # ── HUD ───────────────────────────────────────────────────────────────────
    if state == "WAITING":
        pct = int(100 * ready_frame_count / READY_FRAMES_REQ)
        cv2.rectangle(annotated, (0, 0), (360, 80), (40, 40, 0), -1)
        cv2.putText(annotated, "Stand still, getting ready...", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2)
        status = "OK" if landmarks_valid else "get in frame"
        cv2.putText(annotated, f"Stability: {pct}%  ({status})", (10, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    elif mode == "CALIBRATION":
        done = len(calib_angles)
        cv2.rectangle(annotated, (0, 0), (420, 120), (0, 0, 80), -1)
        cv2.putText(annotated, "CALIBRATION MODE", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (100, 200, 255), 2)
        cv2.putText(annotated, f"Rep {done}/{CALIB_REPS}  —  squat at YOUR best form", (10, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(annotated, f"State: {state}", (10, 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 220, 0), 2)
        if angle is not None:
            lean_str = f"  Lean: {lean:.0f}" if lean is not None else ""
            cv2.putText(annotated, f"Knee: {angle:.0f}  Min: {min_angle_this_rep:.0f}{lean_str}",
                        (10, 103), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)

    else:  # LIVE
        score_color = (0, 210, 0) if (last_rep_score or 0) >= 80 else \
                      (0, 200, 255) if (last_rep_score or 0) >= 60 else (0, 80, 255)

        cv2.rectangle(annotated, (0, 0), (330, 168), (0, 0, 0), -1)
        cv2.putText(annotated, f"Reps: {rep_count}", (10, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)
        if last_rep_score is not None:
            cv2.putText(annotated, f"Score: {last_rep_score}/100", (10, 68),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, score_color, 2)
        cv2.putText(annotated, f"State: {state}", (10, 94),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 220, 0), 1)
        if angle is not None:
            cv2.putText(annotated, f"Knee: {angle:.0f}  Min: {min_angle_this_rep:.0f}", (10, 116),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)
        if lean is not None:
            lean_color = (0, 210, 0) if lean < 45 else \
                         (0, 200, 255) if lean < MAX_TORSO_LEAN else (0, 80, 255)
            cv2.putText(annotated, f"Lean: {lean:.0f}  Target: <{good_depth:.0f}", (10, 138),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, lean_color, 1)
        if last_rep_good is not None:
            label = "Good depth" if last_rep_good else "Too shallow"
            color = (0, 255, 0) if last_rep_good else (0, 100, 255)
            cv2.putText(annotated, label, (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

    cv2.imshow("Squat Analyzer", annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
_audio_q.put(None)
