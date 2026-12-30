# haar_collect.py - capture webcam training crops and test frames
# Usage: python haar_collect.py <Name> [condition]    e.g. python haar_collect.py Muaz dim
# Training crops -> Model B/data/dataset_faces/<Name>/   Test frames -> Model B/data/test/<Name>/
import re
import sys
import time

import cv2

from haar_config import (
    DETECT_NEIGHBORS,
    DETECT_SCALE,
    FACE_SIZE,
    MIN_FACE_SIZE,
    TEST_DIR,
    TRAINING_DIR,
    largest_face,
    load_face_cascade,
)

TARGET = 50  # every 5th capture is a full test frame, the rest are training crops


def main():
    if len(sys.argv) < 2:
        sys.exit("Usage: python haar_collect.py <Name> [condition]")
    name = re.sub(r"[^A-Za-z0-9_-]", "", sys.argv[1].replace(" ", "_"))
    condition = re.sub(r"[^A-Za-z0-9-]", "", sys.argv[2]) if len(sys.argv) > 2 else "normal"
    if not name:
        sys.exit("Invalid name.")

    train_dir = TRAINING_DIR / name
    test_dir = TEST_DIR / name
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    cascade = load_face_cascade()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("Error: Could not open webcam.")

    saved = 0
    try:
        while saved < TARGET:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(
                gray, DETECT_SCALE, DETECT_NEIGHBORS, minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE)
            )
            if len(faces) > 0:
                x, y, w, h = largest_face(faces)
                stamp = int(time.time() * 1000)
                if saved % 5 == 4:
                    cv2.imwrite(str(test_dir / f"{condition}_{stamp}.jpg"), frame)
                else:
                    cv2.imwrite(str(train_dir / f"{condition}_{stamp}.jpg"),
                                cv2.resize(gray[y:y + h, x:x + w], FACE_SIZE))
                saved += 1
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{name} [{condition}] {saved}/{TARGET}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            cv2.imshow("Collecting (Esc to stop)", frame)
            if cv2.waitKey(150) == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    print("Saved", saved, "images for", name, "-", condition)


if __name__ == "__main__":
    main()
