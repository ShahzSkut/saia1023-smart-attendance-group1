import cv2

from haar_config import (
    IMAGE_EXTENSIONS,
    REPOSITORY_DIR,
    TRAINING_DIR,
    load_face_cascade,
)


def main():
    source_dir = REPOSITORY_DIR / "known_faces"
    if not source_dir.is_dir():
        raise SystemExit(f"Reference photos folder does not exist: {source_dir}")

    face_cascade = load_face_cascade()
    people = sorted(path for path in source_dir.iterdir() if path.is_dir())
    if not people:
        raise SystemExit(f"No student folders found in {source_dir}")

    for person_dir in people:
        destination = TRAINING_DIR / person_dir.name
        destination.mkdir(parents=True, exist_ok=True)
        saved = 0
        for image_path in sorted(person_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"Skipped unreadable image: {image_path}")
                continue

            scale = 800 / max(image.shape[:2])
            if scale < 1:
                image = cv2.resize(image, None, fx=scale, fy=scale)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(
                gray, 1.1, 5, minSize=(60, 60)
            )
            if len(faces) == 0:
                print(f"No face found: {image_path}")
                continue

            x, y, width, height = max(faces, key=lambda box: box[2] * box[3])
            face = cv2.resize(
                gray[y : y + height, x : x + width], (200, 200)
            )
            variants = (
                face,
                cv2.flip(face, 1),
                cv2.convertScaleAbs(face, alpha=1.0, beta=40),
                cv2.convertScaleAbs(face, alpha=1.0, beta=-40),
            )
            for variant in variants:
                output_path = destination / f"prep_{saved:04d}.jpg"
                if not cv2.imwrite(str(output_path), variant):
                    raise OSError(f"Could not save prepared face: {output_path}")
                saved += 1
        print(f"{person_dir.name}: prepared {saved} face images")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
