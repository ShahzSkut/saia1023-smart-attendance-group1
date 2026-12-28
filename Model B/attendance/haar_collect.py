import argparse
import re
import sys
import time

import cv2

from haar_config import DATA_DIR, load_face_cascade


def main():
    parser = argparse.ArgumentParser(
        description="Collect LBPH training crops and labeled benchmark frames."
    )
    parser.add_argument("name", help="Student name; becomes the folder and label")
    parser.add_argument("condition", nargs="?", default="normal")
    parser.add_argument("--target", type=int, default=50)
    args = parser.parse_args()

    if not args.name.strip() or args.name in {".", ".."} or "/" in args.name or "\\" in args.name:
        parser.error("name must be a non-empty folder name")
    if not re.fullmatch(r"[A-Za-z0-9-]+", args.condition):
        parser.error("condition may contain only letters, numbers, and hyphens")
    if args.target <= 0:
        parser.error("--target must be greater than zero")

    training_dir = DATA_DIR / "dataset_faces" / args.name
    test_dir = DATA_DIR / "test" / args.name
    training_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    face_cascade = load_face_cascade()
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        print("Error: Could not open webcam.", file=sys.stderr)
        return 1

    saved = 0
    try:
        while saved < args.target:
            success, frame = camera.read()
            if not success:
                print("Error: Could not read a frame from the webcam.", file=sys.stderr)
                return 1

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, 1.2, 5, minSize=(80, 80)
            )
            if len(faces) > 0:
                x, y, width, height = max(faces, key=lambda box: box[2] * box[3])
                timestamp = time.time_ns()
                if saved % 5 == 4:
                    image_path = test_dir / f"{args.condition}_{timestamp}.jpg"
                    image = frame
                else:
                    image_path = training_dir / f"{args.condition}_{timestamp}.jpg"
                    image = cv2.resize(
                        gray[y : y + height, x : x + width], (200, 200)
                    )
                if not cv2.imwrite(str(image_path), image):
                    raise OSError(f"Could not save captured image: {image_path}")
                saved += 1
                cv2.rectangle(
                    frame, (x, y), (x + width, y + height), (0, 255, 0), 2
                )

            cv2.putText(
                frame,
                f"{args.name} [{args.condition}] {saved}/{args.target}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2,
            )
            cv2.imshow("Collecting (Esc to stop)", frame)
            if cv2.waitKey(150) & 0xFF == 27:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()

    print(f"Saved {saved} images for {args.name} ({args.condition}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
