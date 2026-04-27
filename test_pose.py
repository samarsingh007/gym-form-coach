from ultralytics import YOLO
import cv2
import numpy as np
import threading
import queue
import time
import json
import os

model = YOLO("yolo11n-pose.pt")
PROFILE_PATH = "user_profile.json"

# Audio runs in a background thread so it never blocks the video loop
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

def joint_angle(a, b, c):
    """Angle in degrees at vertex b, from points a-b-c."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

def load_profile():
    if os.path.exists(PROFILE_PATH):
        with open(PROFILE_PATH) as f:
            return json.load(f)
    return None

def save_profile(data):
    with open(PROFILE_PATH, "w") as f:
        json.dump(data, f, indent=2)

# Thresholds
STAND_ANGLE        = 155   # knee angle above this → standing
DESCENT_START      = 145   # knee angle drops below this → rep started
DEPTH_TOLERANCE    = 10    # degrees of slack above calibrated depth
CONF_THRESHOLD     = 0.4   # min keypoint confidence to trust a landmark
CUE_COOLDOWN       = 3.0   # seconds between audio cues
CALIB_REPS         = 3
READY_FRAMES_REQ   = 45    # consecutive good standing frames before activating (~1.5s at 30fps)
MIN_REP_DURATION   = 0.5   # seconds — anything faster is a false detection

profile = load_profile()
mode = "LIVE" if profile else "CALIBRATION"
good_depth = profile["good_depth"] if profile else 90

# Shared state
# WAITING: startup — require stable full-body standing before counting
# STANDING: ready to detect a rep
# IN_REP: rep in progress
state = "WAITING"
ready_frame_count = 0      # frames of stable standing seen so far
rep_count = 0
min_angle_this_rep = 180.0
rep_start_time = 0.0
last_cue_t = 0.0
last_rep_good = None

# Calibration state
calib_angles = []
calib_done_time = None

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Calibration-complete transition screen (3 second hold)
    if calib_done_time is not None:
        if time.time() - calib_done_time > 3.0:
            mode = "LIVE"
            good_depth = profile["good_depth"]
            state = "STANDING"
            rep_count = 0
            min_angle_this_rep = 180.0
            last_rep_good = None
            calib_done_time = None
        else:
            h, w = frame.shape[:2]
            annotated = frame.copy()
            cv2.rectangle(annotated, (w//2-220, h//2-75), (w//2+220, h//2+75), (0, 0, 0), -1)
            cv2.putText(annotated, "Calibration complete!", (w//2-190, h//2-20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.putText(annotated, f"Your depth target: < {profile['good_depth']:.0f} deg",
                        (w//2-190, h//2+20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
            cv2.putText(annotated, "Starting live session...", (w//2-190, h//2+55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)
            cv2.imshow("Squat Analyzer", annotated)
            cv2.waitKey(1)
            continue

    results = model(frame, verbose=False)
    annotated = results[0].plot()

    kp_data = results[0].keypoints
    angle = None
    landmarks_valid = False

    landmarks_valid = False
    if kp_data is not None and len(kp_data.xy) > 0:
        kp   = kp_data.xy[0].tolist()
        conf = kp_data.conf[0].tolist() if kp_data.conf is not None else [1.0] * 17

        hip, knee, ankle = kp[11], kp[13], kp[15]
        hip_c, knee_c, ankle_c = conf[11], conf[13], conf[15]

        # Confidence check
        confident = all(c > CONF_THRESHOLD for c in (hip_c, knee_c, ankle_c))
        # Coordinate presence check
        present = all(p[0] > 0 and p[1] > 0 for p in (hip, knee, ankle))
        # Anatomical sanity: in image coords y increases downward, so hip.y < knee.y < ankle.y
        anatomical = hip[1] < knee[1] < ankle[1]

        if confident and present and anatomical:
            landmarks_valid = True
            angle = joint_angle(hip, knee, ankle)

            # ── WAITING: require stable standing for READY_FRAMES_REQ frames ──
            if state == "WAITING":
                if angle > STAND_ANGLE:
                    ready_frame_count += 1
                    if ready_frame_count >= READY_FRAMES_REQ:
                        state = "STANDING"
                        speak("Ready")
                else:
                    ready_frame_count = 0  # reset if they're not standing stably

            elif state == "STANDING":
                min_angle_this_rep = 180.0
                if angle < DESCENT_START:
                    state = "IN_REP"
                    rep_start_time = time.time()

            else:  # IN_REP
                min_angle_this_rep = min(min_angle_this_rep, angle)
                if angle > STAND_ANGLE:
                    # Ignore reps that completed too fast — likely a false detection
                    if time.time() - rep_start_time >= MIN_REP_DURATION:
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
                                calib_done_time = time.time()
                        else:  # LIVE
                            rep_count += 1
                            last_rep_good = min_angle_this_rep < good_depth
                            now = time.time()
                            if not last_rep_good and now - last_cue_t > CUE_COOLDOWN:
                                speak("Go lower")
                                last_cue_t = now
                    state = "STANDING"
        else:
            # Landmarks lost or invalid — hold current state, don't transition
            angle = None
            if state == "WAITING":
                ready_frame_count = 0  # reset readiness if we lose the person

    # HUD
    if state == "WAITING":
        pct = int(100 * ready_frame_count / READY_FRAMES_REQ)
        cv2.rectangle(annotated, (0, 0), (350, 80), (40, 40, 0), -1)
        cv2.putText(annotated, "Stand still, getting ready...", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2)
        cv2.putText(annotated, f"Stability: {pct}%  ({'OK' if landmarks_valid else 'get in frame'})", (10, 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    elif mode == "CALIBRATION":
        done = len(calib_angles)
        cv2.rectangle(annotated, (0, 0), (400, 118), (0, 0, 80), -1)
        cv2.putText(annotated, "CALIBRATION MODE", (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (100, 200, 255), 2)
        cv2.putText(annotated, f"Rep {done}/{CALIB_REPS}  -  squat at YOUR best form", (10, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(annotated, f"State: {state}", (10, 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 220, 0), 2)
        if angle is not None:
            cv2.putText(annotated, f"Knee: {angle:.0f}  Min this rep: {min_angle_this_rep:.0f}", (10, 103),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)
    else:  # LIVE
        cv2.rectangle(annotated, (0, 0), (300, 135), (0, 0, 0), -1)
        cv2.putText(annotated, f"Reps: {rep_count}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)
        cv2.putText(annotated, f"State: {state}", (10, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 220, 0), 2)
        if angle is not None:
            cv2.putText(annotated, f"Knee: {angle:.0f}  Min: {min_angle_this_rep:.0f}", (10, 92),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        cv2.putText(annotated, f"Depth target: < {good_depth:.0f} deg", (10, 113),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (130, 130, 130), 1)
        if last_rep_good is not None:
            label = "Good depth" if last_rep_good else "Too shallow"
            color = (0, 255, 0) if last_rep_good else (0, 100, 255)
            cv2.putText(annotated, label, (10, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

    cv2.imshow("Squat Analyzer", annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
_audio_q.put(None)
