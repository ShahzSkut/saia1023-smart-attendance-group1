import json

import cv2
import numpy as np

from haar_config import (
    IMAGE_EXTENSIONS,
    LABELS_PATH,
    MODEL_DIR,
    MODEL_PATH,
    TRAINING_DIR,
    create_lbph_recognizer,
)


def main():
    if not TRAINING_DIR.is_dir():
        raise SystemExit(
            f"No prepared training data at {TRAINING_DIR}. "
            "Run haar_prepare.py or haar_collect.py first."
        )

    faces = []
    labels = []
    label_map = {}
    people = sorted(path for path in TRAINING_DIR.iterdir() if path.is_dir())
    for label, person_dir in enumerate(people):
        image_paths = sorted(
            path
            for path in person_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        valid_count = 0
        for image_path in image_paths:
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                print(f"Skipped unreadable training image: {image_path}")
                continue
            faces.append(cv2.resize(image, (200, 200)))
            labels.append(label)
            valid_count += 1
        if valid_count:
            label_map[str(label)] = person_dir.name

    if not faces:
        raise SystemExit(
            f"No usable training images in {TRAINING_DIR}. "
            "Add face photos and run haar_prepare.py or haar_collect.py."
        )

    recognizer = create_lbph_recognizer()
    recognizer.train(faces, np.asarray(labels, dtype=np.int32))
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    recognizer.save(str(MODEL_PATH))
    with LABELS_PATH.open("w", encoding="utf-8") as labels_file:
        json.dump(label_map, labels_file, indent=2)
        labels_file.write("\n")

    print(f"Trained on {len(faces)} images across {len(label_map)} students.")
    print(f"Model: {MODEL_PATH}")
    print(f"Labels: {LABELS_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
