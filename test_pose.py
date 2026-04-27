from ultralytics import YOLO
import cv2
import numpy as np
import threading
import queue
import time

model = YOLO("yolo11n-pose.pt")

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
    if _audio_q.empty():  # don't stack cues while one is playing
        _audio_q.put(msg)

def joint_angle(a, b, c):
    """Angle in degrees at vertex b, from points a-b-c."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba, bc = a - b, c - b
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))

# Thresholds
STAND_ANGLE   = 155   # knee angle above this → standing
DESCENT_START = 145   # knee angle drops below this → rep started
GOOD_DEPTH    = 90    # knee angle must reach below this for a good rep
CUE_COOLDOWN  = 3.0   # seconds between audio cues

state = "STANDING"    # STANDING | IN_REP
rep_count = 0
min_angle_this_rep = 180.0
last_cue_t = 0.0
last_rep_good = None  # track whether the last completed rep was deep enough

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)
    annotated = results[0].plot()

    kp_data = results[0].keypoints
    angle = None

    if kp_data is not None and len(kp_data.xy) > 0:
        kp = kp_data.xy[0].tolist()
        hip, knee, ankle = kp[11], kp[13], kp[15]

        if all(p[0] > 0 and p[1] > 0 for p in (hip, knee, ankle)):
            angle = joint_angle(hip, knee, ankle)

            if state == "STANDING":
                min_angle_this_rep = 180.0
                if angle < DESCENT_START:
                    state = "IN_REP"
            else:  # IN_REP
                min_angle_this_rep = min(min_angle_this_rep, angle)
                if angle > STAND_ANGLE:
                    rep_count += 1
                    last_rep_good = min_angle_this_rep < GOOD_DEPTH
                    now = time.time()
                    if not last_rep_good and now - last_cue_t > CUE_COOLDOWN:
                        speak("Go lower")
                        last_cue_t = now
                    state = "STANDING"

    # HUD overlay
    cv2.rectangle(annotated, (0, 0), (280, 115), (0, 0, 0), -1)
    cv2.putText(annotated, f"Reps: {rep_count}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)
    cv2.putText(annotated, f"State: {state}", (10, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 220, 0), 2)
    if angle is not None:
        cv2.putText(annotated, f"Knee: {angle:.0f}  Min: {min_angle_this_rep:.0f}", (10, 92),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    if last_rep_good is not None:
        label = "Good depth" if last_rep_good else "Too shallow"
        color = (0, 255, 0) if last_rep_good else (0, 100, 255)
        cv2.putText(annotated, label, (10, 113),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

    cv2.imshow("Squat Analyzer", annotated)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
_audio_q.put(None)
