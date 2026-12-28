import json
import time

import cv2
import matplotlib.pyplot as plt
import pandas as pd

from haar_config import (
    BENCHMARK_OUTPUT_DIR,
    IMAGE_EXTENSIONS,
    LABELS_PATH,
    MODEL_PATH,
    RECOGNITION_THRESHOLD,
    TEST_DIR,
    create_lbph_recognizer,
    load_face_cascade,
)


RESULT_COLUMNS = [
    "image",
    "condition",
    "true",
    "detected",
    "pred",
    "dist",
    "correct",
]


def main():
    if not MODEL_PATH.is_file() or not LABELS_PATH.is_file():
        raise SystemExit(
            "Model files are missing. Run haar_train.py or restore "
            "Model B/models/haar_lbph.yml and labels.json."
        )
    if not TEST_DIR.is_dir():
        raise SystemExit(
            f"No benchmark image folder at {TEST_DIR}. "
            "Capture labeled test frames with haar_collect.py first."
        )

    image_paths = sorted(
        path
        for path in TEST_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise SystemExit(
            f"No benchmark images found under {TEST_DIR}. "
            "Capture labeled test frames with haar_collect.py first."
        )

    face_cascade = load_face_cascade()
    recognizer = create_lbph_recognizer()
    recognizer.read(str(MODEL_PATH))
    with LABELS_PATH.open(encoding="utf-8") as labels_file:
        labels = {int(key): value for key, value in json.load(labels_file).items()}

    rows = []
    started_at = time.perf_counter()
    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Skipped unreadable image: {image_path}")
            continue

        scale = 800 / max(image.shape[:2])
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        detected_faces = face_cascade.detectMultiScale(
            gray, 1.1, 5, minSize=(60, 60)
        )
        condition = image_path.stem.split("_", 1)[0]
        true_name = image_path.parent.name
        image_name = str(image_path.relative_to(TEST_DIR.parent))
        if len(detected_faces) == 0:
            rows.append(
                {
                    "image": image_name,
                    "condition": condition,
                    "true": true_name,
                    "detected": False,
                    "pred": None,
                    "dist": None,
                    "correct": False,
                }
            )
            continue

        x, y, width, height = max(
            detected_faces, key=lambda box: box[2] * box[3]
        )
        roi = cv2.resize(gray[y : y + height, x : x + width], (200, 200))
        label, distance = recognizer.predict(roi)
        predicted_name = (
            labels.get(label, "Unknown")
            if distance < RECOGNITION_THRESHOLD
            else "Unknown"
        )
        rows.append(
            {
                "image": image_name,
                "condition": condition,
                "true": true_name,
                "detected": True,
                "pred": predicted_name,
                "dist": round(float(distance), 1),
                "correct": predicted_name == true_name,
            }
        )

    elapsed = time.perf_counter() - started_at
    if not rows:
        raise SystemExit("No readable benchmark images were found.")

    results = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    BENCHMARK_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(BENCHMARK_OUTPUT_DIR / "haar_results.csv", index=False)
    by_condition = (
        results.groupby("condition")
        .agg(
            images=("correct", "size"),
            detection=("detected", "mean"),
            accuracy=("correct", "mean"),
        )
        .round(3)
    )
    by_condition.to_csv(BENCHMARK_OUTPUT_DIR / "haar_by_condition.csv")
    by_condition[["detection", "accuracy"]].plot(kind="bar", ylim=(0, 1))
    plt.title("Haar + LBPH by condition")
    plt.ylabel("Rate")
    plt.tight_layout()
    plt.savefig(BENCHMARK_OUTPUT_DIR / "haar_by_condition.png", dpi=150)
    plt.close()

    print(f"Images tested: {len(results)}")
    print(f"Detection rate: {results['detected'].mean():.1%}")
    print(f"Recognition accuracy: {results['correct'].mean():.1%}")
    print(f"Speed: {len(results) / elapsed:.1f} images/sec")
    print("\nBy condition:")
    print(by_condition.to_string())
    failures = results.loc[
        ~results["correct"], ["image", "true", "pred", "dist"]
    ]
    if not failures.empty:
        print("\nFailures:")
        print(failures.to_string(index=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
