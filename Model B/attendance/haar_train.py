# haar_train.py - train the LBPH recognizer from Model B/data/dataset_faces/<Name>/
# Small images (<= 300 px) are treated as ready-made face crops. Larger photos are
# cropped to the largest detected face first, so background never enters the model.
import json
import sys

import cv2
import numpy as np

from haar_config import (
    CROP_MAX_SIDE,
    DETECT_NEIGHBORS,
    FACE_SIZE,
    LABELS_PATH,
    MODEL_DIR,
    MODEL_PATH,
    PREPARE_MIN_FACE_SIZE,
    PREPARE_SCALE,
    TRAINING_DIR,
    create_lbph_recognizer,
    largest_face,
    list_images,
    load_face_cascade,
    shrink,
)


def face_from_image(image, cascade):
    """Return a 200x200 grayscale face, or None if no face can be found."""
    height, width = image.shape
    if max(height, width) <= CROP_MAX_SIDE:
        return cv2.resize(image, FACE_SIZE)
    image = shrink(image)
    faces = cascade.detectMultiScale(
        image, PREPARE_SCALE, DETECT_NEIGHBORS,
        minSize=(PREPARE_MIN_FACE_SIZE, PREPARE_MIN_FACE_SIZE),
    )
    if len(faces) == 0:
        return None
    x, y, w, h = largest_face(faces)
    return cv2.resize(image[y:y + h, x:x + w], FACE_SIZE)


def main():
    if not TRAINING_DIR.is_dir():
        sys.exit(f"Training folder not found: {TRAINING_DIR}\nRun haar_prepare.py or haar_collect.py first.")

    people = [p for p in sorted(TRAINING_DIR.iterdir()) if p.is_dir() and list_images(p)]
    if len(people) < 2:
        sys.exit(f"Need training images for at least 2 people, found {len(people)} in {TRAINING_DIR}.")

    cascade = load_face_cascade()
    faces, labels, label_map = [], [], {}
    for idx, person in enumerate(people):
        label_map[idx] = person.name
        count = skipped = 0
        for path in list_images(person):
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            face = None if image is None else face_from_image(image, cascade)
            if face is None:
                skipped += 1
                print(f"  skipped (no face): {person.name}/{path.name}")
                continue
            faces.append(face)
            labels.append(idx)
            count += 1
        print(f"  {person.name}: {count} images" + (f" ({skipped} skipped)" if skipped else ""))

    recognizer = create_lbph_recognizer()
    recognizer.train(faces, np.array(labels))
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    recognizer.save(str(MODEL_PATH))
    LABELS_PATH.write_text(json.dumps(label_map, indent=2), encoding="utf-8")
    print("Trained on", len(faces), "images,", len(label_map), "people ->", MODEL_PATH)


if __name__ == "__main__":
    main()
