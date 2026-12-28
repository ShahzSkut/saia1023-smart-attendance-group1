import csv
import json
import sys
from datetime import datetime

import cv2

from haar_config import (
    ATTENDANCE_CSV,
    LABELS_PATH,
    MODEL_PATH,
    OUTPUT_DIR,
    RECOGNITION_THRESHOLD,
    create_lbph_recognizer,
    load_face_cascade,
)


def main():
    if not MODEL_PATH.is_file() or not LABELS_PATH.is_file():
        print(
            "Model files are missing. Run haar_train.py, or restore the "
            "bundled model and labels under Model B/models/.",
            file=sys.stderr,
        )
        return 1

    face_cascade = load_face_cascade()
    recognizer = create_lbph_recognizer()
    recognizer.read(str(MODEL_PATH))
    with LABELS_PATH.open(encoding="utf-8") as labels_file:
        labels = {int(key): value for key, value in json.load(labels_file).items()}

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not ATTENDANCE_CSV.is_file() or ATTENDANCE_CSV.stat().st_size == 0:
        with ATTENDANCE_CSV.open("w", newline="", encoding="utf-8") as csv_file:
            csv.writer(csv_file).writerow(["Name", "Date", "Time"])

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        print("Error: Could not open webcam.", file=sys.stderr)
        return 1

    logged = set()
    print("Model B is running. Press Esc to stop.")
    try:
        while True:
            success, frame = camera.read()
            if not success:
                print("Error: Could not read a frame from the webcam.", file=sys.stderr)
                return 1

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, 1.2, 5, minSize=(80, 80)
            )
            for x, y, width, height in faces:
                roi = cv2.resize(
                    gray[y : y + height, x : x + width], (200, 200)
                )
                label, distance = recognizer.predict(roi)
                name = (
                    labels.get(label, "Unknown")
                    if distance < RECOGNITION_THRESHOLD
                    else "Unknown"
                )
                color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(
                    frame, (x, y), (x + width, y + height), color, 2
                )
                cv2.putText(
                    frame,
                    f"{name} ({distance:.0f})",
                    (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                )
                if name != "Unknown" and name not in logged:
                    now = datetime.now()
                    with ATTENDANCE_CSV.open(
                        "a", newline="", encoding="utf-8"
                    ) as csv_file:
                        csv.writer(csv_file).writerow(
                            [
                                name,
                                now.strftime("%Y-%m-%d"),
                                now.strftime("%H:%M:%S"),
                            ]
                        )
                    logged.add(name)

            cv2.imshow("Attendance (Haar + LBPH)", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
