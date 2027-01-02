# haar_attendance.py - live attendance (Haar Cascade detection + LBPH recognition)
# A name is logged only after it is recognised on several frames in a row, and only
# when the best match clearly beats the next closest person (otherwise "Unknown").
import csv
import sys
import time
from datetime import datetime

import cv2

from haar_config import (
    ATTENDANCE_CSV,
    DETECT_NEIGHBORS,
    DETECT_SCALE,
    FACE_CONFIRM_FRAMES,
    FACE_SIZE,
    MIN_FACE_SIZE,
    MIN_MARGIN,
    RECOGNITION_THRESHOLD,
    identify,
    load_face_cascade,
    load_trained_recognizer,
    rank_labels,
)

CSV_HEADER = ["Student Name", "Date", "Time of Detection"]


def log_attendance(name):
    ATTENDANCE_CSV.parent.mkdir(parents=True, exist_ok=True)
    new_file = not ATTENDANCE_CSV.is_file() or ATTENDANCE_CSV.stat().st_size == 0
    now = datetime.now()
    with ATTENDANCE_CSV.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        if new_file:
            writer.writerow(CSV_HEADER)
        writer.writerow([name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")])


def update_streaks(streaks, seen):
    """Count consecutive frames per name; a name missing from this frame restarts at 0."""
    for name in list(streaks):
        if name not in seen:
            streaks[name] = 0
    for name in seen:
        streaks[name] = streaks.get(name, 0) + 1


def main():
    cascade = load_face_cascade()
    recognizer, labels = load_trained_recognizer()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.", file=sys.stderr)
        return 1

    logged = set()   # one entry per person per session
    streaks = {}     # consecutive frames each name has been recognised
    previous = time.time()
    fps = 0.0
    print(f"Starting Model B attendance (distance < {RECOGNITION_THRESHOLD}, margin >= {MIN_MARGIN}, "
          f"{FACE_CONFIRM_FRAMES} frames to confirm). Press Esc to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Error: Could not read a frame from the webcam.", file=sys.stderr)
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(
                gray, DETECT_SCALE, DETECT_NEIGHBORS, minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE)
            )
            seen = set()
            detections = []
            for (x, y, w, h) in faces:
                roi = cv2.resize(gray[y:y + h, x:x + w], FACE_SIZE)
                name, dist, _margin = identify(rank_labels(recognizer, roi), labels)
                detections.append((x, y, w, h, name, dist))
                if name != "Unknown":
                    seen.add(name)
            update_streaks(streaks, seen)

            for (x, y, w, h, name, dist) in detections:
                known = name != "Unknown"
                color = (0, 255, 0) if known else (0, 0, 255)
                text = f"{name} ({dist:.0f})"
                if known and name not in logged:
                    text += f" {min(streaks[name], FACE_CONFIRM_FRAMES)}/{FACE_CONFIRM_FRAMES}"
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, text, (x, max(y - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                if known and name not in logged and streaks[name] >= FACE_CONFIRM_FRAMES:
                    log_attendance(name)
                    logged.add(name)

            now = time.time()
            instant = 1 / max(now - previous, 1e-6)
            previous = now
            fps = 0.9 * fps + 0.1 * instant if fps else instant
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
            cv2.imshow("Attendance (Haar + LBPH)", frame)
            if cv2.waitKey(1) == 27:  # Esc
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
