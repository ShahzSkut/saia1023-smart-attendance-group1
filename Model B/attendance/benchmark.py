# benchmark.py - Model B (Haar Cascade + LBPH) test-photo benchmark
#
# Test photos live in Model B/data/test/<Name>/ (use <Name> = Unknown for non-members).
# File names: <lighting>_<angle>_<number>.jpg, e.g. bright_front_01.jpg, dim_left_02.jpg.
# A name with only <condition>_<anything>.jpg (webcam collector) is read as lighting only.
#
# Metrics (same definitions as the report):
#   accuracy = correct names / total photos
#   errors   = wrong name | unknown (face found, distance too high) | no face
#   speed    = photos per second, averaged over RUNS passes over the whole test set
import sys
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from haar_config import (  # noqa: E402
    BENCHMARK_OUTPUT_DIR,
    DETECT_NEIGHBORS,
    DETECT_SCALE,
    FACE_SIZE,
    MIN_FACE_SIZE,
    RECOGNITION_THRESHOLD,
    TEST_DIR,
    largest_face,
    list_images,
    load_face_cascade,
    load_trained_recognizer,
    shrink,
)

RUNS = 3


def parse_condition(path):
    parts = path.stem.split("_")
    lighting = parts[0].lower()
    angle = parts[1].lower() if len(parts) >= 3 else "n/a"
    return lighting, angle


def collect_tests():
    if not TEST_DIR.is_dir():
        return []
    tests = []
    for person_dir in sorted(p for p in TEST_DIR.iterdir() if p.is_dir()):
        for path in list_images(person_dir):
            tests.append((path, person_dir.name))
    return tests


def evaluate(path, cascade, recognizer, labels):
    """Return the raw detector/recognizer result for one photo (threshold not applied)."""
    image = cv2.imread(str(path))
    if image is None:
        return None
    gray = cv2.cvtColor(shrink(image), cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(
        gray, DETECT_SCALE, DETECT_NEIGHBORS, minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE)
    )
    if len(faces) == 0:
        return {"detected": False, "raw": None, "dist": None}
    x, y, w, h = largest_face(faces)
    idx, dist = recognizer.predict(cv2.resize(gray[y:y + h, x:x + w], FACE_SIZE))
    return {"detected": True, "raw": labels[idx], "dist": float(dist)}


def outcome(true, detected, raw, dist, threshold):
    if not detected:
        return "no face"
    predicted = raw if dist < threshold else "Unknown"
    if predicted == true:
        return "correct"
    if predicted == "Unknown":
        return "unknown"
    return "wrong name"


def timed_pass(tests, cascade, recognizer, labels):
    start = time.perf_counter()
    for path, _ in tests:
        evaluate(path, cascade, recognizer, labels)
    return len(tests) / (time.perf_counter() - start)


def main():
    tests = collect_tests()
    if not tests:
        sys.exit(f"No test photos found in {TEST_DIR}/<Name>/. Add some and run again.")

    cascade = load_face_cascade()
    recognizer, labels = load_trained_recognizer()
    threshold = RECOGNITION_THRESHOLD

    rows = []
    start = time.perf_counter()
    for path, true in tests:
        result = evaluate(path, cascade, recognizer, labels)
        if result is None:
            print("Unreadable:", path)
            continue
        lighting, angle = parse_condition(path)
        pred = None
        if result["detected"]:
            pred = result["raw"] if result["dist"] < threshold else "Unknown"
        rows.append({
            "image": f"{true}/{path.name}", "true": true, "lighting": lighting, "angle": angle,
            "detected": result["detected"], "raw": result["raw"],
            "dist": None if result["dist"] is None else round(result["dist"], 1),
            "pred": pred,
            "outcome": outcome(true, result["detected"], result["raw"], result["dist"], threshold),
        })
    speeds = [len(tests) / (time.perf_counter() - start)]
    for _ in range(RUNS - 1):
        speeds.append(timed_pass(tests, cascade, recognizer, labels))
    photos_per_sec = sum(speeds) / len(speeds)

    df = pd.DataFrame(rows)
    df["correct"] = df["outcome"] == "correct"
    BENCHMARK_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(BENCHMARK_OUTPUT_DIR / "haar_results.csv", index=False)

    counts = df["outcome"].value_counts()
    summary = pd.DataFrame([{
        "photos": len(df),
        "threshold": threshold,
        "detection_rate_%": round(df["detected"].mean() * 100, 1),
        "accuracy_%": round(df["correct"].mean() * 100, 1),
        "wrong_name": int(counts.get("wrong name", 0)),
        "unknown": int(counts.get("unknown", 0)),
        "no_face": int(counts.get("no face", 0)),
        "photos_per_sec": round(photos_per_sec, 2),
    }])
    summary.to_csv(BENCHMARK_OUTPUT_DIR / "haar_summary.csv", index=False)
    print("\nSummary (Model B):")
    print(summary.to_string(index=False))
    print(f"(speed averaged over {RUNS} passes: {[round(s, 2) for s in speeds]})")

    def breakdown(keys):
        return df.groupby(keys).agg(
            photos=("correct", "size"),
            detection=("detected", "mean"),
            accuracy=("correct", "mean"),
            wrong_name=("outcome", lambda s: int((s == "wrong name").sum())),
            unknown=("outcome", lambda s: int((s == "unknown").sum())),
            no_face=("outcome", lambda s: int((s == "no face").sum())),
        ).round(3)

    by_condition = breakdown(["lighting", "angle"])
    by_person = breakdown(["true"])
    print("\nBy lighting and angle:")
    print(by_condition)
    print("\nBy person (image counts are unequal):")
    print(by_person)
    by_condition.to_csv(BENCHMARK_OUTPUT_DIR / "haar_by_condition.csv")
    by_person.to_csv(BENCHMARK_OUTPUT_DIR / "haar_by_person.csv")

    chart = by_condition[["detection", "accuracy"]].copy()
    chart.index = [f"{a}/{b}" for a, b in chart.index]
    chart.plot(kind="bar", ylim=(0, 1), figsize=(8, 4.5))
    plt.title(f"Model B (Haar + LBPH), threshold {threshold}")
    plt.ylabel("Rate")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(BENCHMARK_OUTPUT_DIR / "haar_by_condition.png", dpi=150)

    # Threshold sweep from the stored raw labels and distances (no retraining needed).
    detected = df[df["detected"]]
    sweep = []
    for t in sorted(set(range(40, 101, 10)) | {threshold}):
        outcomes = [
            outcome(r.true, True, r.raw, r.dist, t) for r in detected.itertuples()
        ]
        correct = outcomes.count("correct")
        sweep.append({
            "threshold": t,
            "accuracy_%": round(correct / len(df) * 100, 1),
            "wrong_name": outcomes.count("wrong name"),
            "unknown": outcomes.count("unknown"),
            "no_face": int((~df["detected"]).sum()),
        })
    sweep_df = pd.DataFrame(sweep)
    sweep_df.to_csv(BENCHMARK_OUTPUT_DIR / "haar_threshold_sweep.csv", index=False)
    print("\nThreshold sweep (report threshold =", threshold, "):")
    print(sweep_df.to_string(index=False))

    failures = df[~df["correct"]][["image", "true", "pred", "dist", "outcome"]]
    print("\nErrors:")
    print(failures.to_string(index=False) if len(failures) else "none")
    print("\nSaved results to", BENCHMARK_OUTPUT_DIR)


if __name__ == "__main__":
    main()
