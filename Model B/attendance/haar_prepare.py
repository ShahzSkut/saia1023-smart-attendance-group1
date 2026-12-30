# haar_prepare.py - crop faces from the shared reference photos in known_faces/<Name>/
# Output: Model B/data/dataset_faces/<Name>/prep_N.jpg (200x200 grayscale, 4 copies per photo)
import sys

import cv2

from haar_config import (
    FACE_SIZE,
    IMAGE_EXTENSIONS,
    PREPARE_MIN_FACE_SIZE,
    PREPARE_SCALE,
    DETECT_NEIGHBORS,
    SOURCE_DIR,
    TRAINING_DIR,
    largest_face,
    load_face_cascade,
    shrink,
)


def main():
    if not SOURCE_DIR.is_dir():
        sys.exit(f"Reference photo folder not found: {SOURCE_DIR}")

    cascade = load_face_cascade()
    for person_dir in sorted(p for p in SOURCE_DIR.iterdir() if p.is_dir()):
        photos = [f for f in sorted(person_dir.iterdir()) if f.is_file() and f.name != ".gitkeep"]
        if not photos:
            continue  # nothing new: keep any crops already prepared for this person

        dest = TRAINING_DIR / person_dir.name
        dest.mkdir(parents=True, exist_ok=True)
        for old in dest.glob("prep_*.jpg"):  # rebuild prepared crops, keep webcam crops
            old.unlink()

        count = 0
        for photo in photos:
            if photo.suffix.lower() not in IMAGE_EXTENSIONS:
                print("Skipped (unsupported):", person_dir.name, photo.name)
                continue
            image = cv2.imread(str(photo))
            if image is None:
                print("Unreadable:", person_dir.name, photo.name)
                continue
            gray = cv2.cvtColor(shrink(image), cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(
                gray, PREPARE_SCALE, DETECT_NEIGHBORS,
                minSize=(PREPARE_MIN_FACE_SIZE, PREPARE_MIN_FACE_SIZE),
            )
            if len(faces) == 0:
                print("No face found:", person_dir.name, photo.name)
                continue
            x, y, w, h = largest_face(faces)
            face = cv2.resize(gray[y:y + h, x:x + w], FACE_SIZE)
            variants = [
                face,
                cv2.flip(face, 1),                                    # mirrored
                cv2.convertScaleAbs(face, alpha=1.0, beta=40),        # brighter
                cv2.convertScaleAbs(face, alpha=1.0, beta=-40),       # darker
            ]
            for variant in variants:
                cv2.imwrite(str(dest / f"prep_{count}.jpg"), variant)
                count += 1
        print(person_dir.name, "->", count, "images")


if __name__ == "__main__":
    main()
