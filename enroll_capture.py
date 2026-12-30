# enroll_capture.py - guided webcam capture of reference photos for a new student
# Usage: python enroll_capture.py <Name> <output_dir>
# Photos go to known_faces/<Name>/ and are used by BOTH models.
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent / "Model B" / "attendance"))
from haar_config import (  # noqa: E402
    DETECT_NEIGHBORS,
    DETECT_SCALE,
    MIN_FACE_SIZE,
    load_face_cascade,
)

POSES = [
    "Look straight at the camera", "Look straight (neutral face)", "Smile",
    "Turn head slightly LEFT", "Turn head slightly RIGHT",
    "Tilt chin slightly UP", "Tilt chin slightly DOWN",
    "Move a little closer", "Move a little farther", "Look straight (different light)",
]
MIN_PHOTOS = 5


def main():
    name, out_dir = sys.argv[1], Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    cascade = load_face_cascade()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return 1

    saved, message, message_until = 0, "", 0.0
    try:
        while saved < len(POSES):
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(
                gray, DETECT_SCALE, DETECT_NEIGHBORS, minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE)
            )
            show = frame.copy()  # the saved photo stays clean (no box drawn on it)
            for (x, y, w, h) in faces:
                cv2.rectangle(show, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(show, f"{name}: {POSES[saved]} ({saved + 1}/{len(POSES)})", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(show, "SPACE = capture   Esc = finish", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            if time.time() < message_until:
                cv2.putText(show, message, (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow("Enroll new student", show)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            if key == 32:
                if len(faces) == 0:
                    message, message_until = "No face detected - try again", time.time() + 2
                    continue
                cv2.imwrite(str(out_dir / f"enroll_{int(time.time() * 1000)}.jpg"), frame)
                saved += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"Saved {saved} photos for {name}")
    return 0 if saved >= MIN_PHOTOS else 1


if __name__ == "__main__":
    raise SystemExit(main())
