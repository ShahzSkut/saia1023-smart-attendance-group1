# haar_attendance.py - live attendance (Haar Cascade detection + LBPH recognition)
import csv
import sys
import time
from datetime import datetime

import cv2

from haar_config import (
    ATTENDANCE_CSV,
    DETECT_NEIGHBORS,
    DETECT_SCALE,
    FACE_SIZE,
    MIN_FACE_SIZE,
    RECOGNITION_THRESHOLD,
    load_face_cascade,
    load_trained_recognizer,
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


def main():
    cascade = load_face_cascade()
    recognizer, labels = load_trained_recognizer()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.", file=sys.stderr)
        return 1

    logged = set()  # one entry per person per session
    previous = time.time()
    fps = 0.0
    print(f"Starting Model B attendance (threshold {RECOGNITION_THRESHOLD}). Press Esc to quit.")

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
            for (x, y, w, h) in faces:
                roi = cv2.resize(gray[y:y + h, x:x + w], FACE_SIZE)
                idx, dist = recognizer.predict(roi)
                name = labels[idx] if dist < RECOGNITION_THRESHOLD else "Unknown"
                known = name != "Unknown"
                color = (0, 255, 0) if known else (0, 0, 255)
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, f"{name} ({dist:.0f})", (x, max(y - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                if known and name not in logged:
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
