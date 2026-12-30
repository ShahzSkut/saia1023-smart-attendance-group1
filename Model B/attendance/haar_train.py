# haar_train.py - train the LBPH recognizer from Model B/data/dataset_faces/<Name>/
import json
import sys

import cv2
import numpy as np

from haar_config import (
    FACE_SIZE,
    LABELS_PATH,
    MODEL_DIR,
    MODEL_PATH,
    TRAINING_DIR,
    create_lbph_recognizer,
    list_images,
)


def main():
    if not TRAINING_DIR.is_dir():
        sys.exit(f"Training folder not found: {TRAINING_DIR}\nRun haar_prepare.py or haar_collect.py first.")

    people = [p for p in sorted(TRAINING_DIR.iterdir()) if p.is_dir() and list_images(p)]
    if len(people) < 2:
        sys.exit(f"Need training images for at least 2 people, found {len(people)} in {TRAINING_DIR}.")

    faces, labels, label_map = [], [], {}
    for idx, person in enumerate(people):
        label_map[idx] = person.name
        count = 0
        for path in list_images(person):
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                continue
            faces.append(cv2.resize(image, FACE_SIZE))
            labels.append(idx)
            count += 1
        print(f"  {person.name}: {count} images")

    recognizer = create_lbph_recognizer()
    recognizer.train(faces, np.array(labels))
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    recognizer.save(str(MODEL_PATH))
    LABELS_PATH.write_text(json.dumps(label_map, indent=2), encoding="utf-8")
    print("Trained on", len(faces), "images,", len(label_map), "people ->", MODEL_PATH)


if __name__ == "__main__":
    main()
