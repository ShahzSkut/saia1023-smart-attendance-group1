import csv
from datetime import datetime
import os
import re
import sys
import time

import cv2
from deepface import DeepFace

from attendance_model_a import (
    DETECTOR_BACKEND,
    DISTANCE_THRESHOLD,
    KNOWN_FACES_DIR,
    MODEL_A_DIR,
    MODEL_NAME,
    draw_label,
    load_known_embeddings,
    recognize_face,
)

OUTPUT_DIR = MODEL_A_DIR / "outputs" / "benchmark"
SAMPLES_DIR = OUTPUT_DIR / "samples"
RESULTS_CSV = OUTPUT_DIR / "model_a_results.csv"
RESULT_FIELDS = [
    "Timestamp",
    "Model",
    "Expected Student",
    "Lighting",
    "Angle",
    "Recognize Every N",
    "Evaluated Frames",
    "Correct Frames",
    "Accuracy (%)",
    "False Positives",
    "False Negatives",
    "Average FPS",
]


def _save_sample(frame, lighting, angle):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    lighting_tag = re.sub(r"[^A-Za-z0-9_-]", "_", lighting)
    angle_tag = re.sub(r"[^A-Za-z0-9_-]", "_", angle)
    sample_name = f"modelA_{lighting_tag}_{angle_tag}_{timestamp}.jpg"
    sample_path = os.path.join(SAMPLES_DIR, sample_name)
    if not cv2.imwrite(sample_path, frame):
        raise OSError(f"Could not save benchmark sample: {sample_path}")
    return sample_name


def run_benchmark(
    expected_student: str,
    lighting: str,
    angle: str,
    max_frames: int = 100,
    recognize_every_n: int = 8,
):
    if max_frames <= 0:
        raise ValueError("max_frames must be greater than zero.")
    if recognize_every_n <= 0:
        raise ValueError("recognize_every_n must be greater than zero.")

    os.makedirs(SAMPLES_DIR, exist_ok=True)
    known_db = load_known_embeddings(KNOWN_FACES_DIR)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        print("Error: Could not open webcam.", file=sys.stderr)
        return

    total_eval_frames = 0
    correct_frames = 0
    false_negatives = 0
    false_positives = 0
    fps_samples = []
    detections = []
    saved_sample = False
    frame_idx = 0
    prev_time = time.time()
    fps = 0.0

    print(
        f"Benchmarking [{lighting} | {angle}] expected='{expected_student}' for "
        f"{max_frames} frames..."
    )
    print("Press 's' to save a sample screenshot early, or 'q' to stop.")

    try:
        while frame_idx < max_frames:
            ret, frame = cap.read()
            if not ret:
                print("Error: Could not read a frame from the webcam.", file=sys.stderr)
                break

            now = time.time()
            dt = now - prev_time
            if dt > 0:
                fps = 1.0 / dt
                fps_samples.append(fps)
            prev_time = now

            if frame_idx % recognize_every_n == 0:
                current_detections = []
                try:
                    results = DeepFace.represent(
                        img_path=frame,
                        model_name=MODEL_NAME,
                        detector_backend=DETECTOR_BACKEND,
                        enforce_detection=False,
                    )
                    matched_any = False
                    for face in results:
                        area = face.get("facial_area", {})
                        x, y, width, height = (
                            int(area.get("x", 0)),
                            int(area.get("y", 0)),
                            int(area.get("w", 0)),
                            int(area.get("h", 0)),
                        )
                        if width <= 0 or height <= 0:
                            continue

                        name, distance = recognize_face(
                            face["embedding"], known_db, DISTANCE_THRESHOLD
                        )
                        is_known = name != "Unknown"
                        label = f"{name} ({distance:.2f})" if is_known else "Unknown"
                        current_detections.append(
                            (x, y, width, height, label, is_known)
                        )

                        total_eval_frames += 1
                        matched_any = True
                        if name == expected_student:
                            correct_frames += 1
                        elif name == "Unknown":
                            false_negatives += 1
                        else:
                            false_positives += 1

                    if not matched_any:
                        total_eval_frames += 1
                        false_negatives += 1
                except Exception as exc:
                    total_eval_frames += 1
                    false_negatives += 1
                    print(f"Face recognition failed: {exc}", file=sys.stderr)

                detections = current_detections

            for detection in detections:
                draw_label(frame, detection)

            cv2.putText(
                frame,
                f"FPS: {fps:.1f} | {lighting} | {angle}",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2,
            )
            cv2.imshow("Model A Benchmark", frame)

            if not saved_sample and detections:
                sample_name = _save_sample(frame, lighting, angle)
                print(f"Saved automatic sample: {sample_name}")
                saved_sample = True

            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                sample_name = _save_sample(frame, lighting, angle)
                print(f"Saved manual sample: {sample_name}")
            elif key == ord("q"):
                break

            frame_idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()

    accuracy = (
        correct_frames / total_eval_frames * 100.0 if total_eval_frames else 0.0
    )
    avg_fps = sum(fps_samples) / len(fps_samples) if fps_samples else 0.0

    row = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Model": f"Model A ({MODEL_NAME} + {DETECTOR_BACKEND})",
        "Expected Student": expected_student,
        "Lighting": lighting,
        "Angle": angle,
        "Recognize Every N": recognize_every_n,
        "Evaluated Frames": total_eval_frames,
        "Correct Frames": correct_frames,
        "Accuracy (%)": round(accuracy, 2),
        "False Positives": false_positives,
        "False Negatives": false_negatives,
        "Average FPS": round(avg_fps, 2),
    }

    file_exists = os.path.exists(RESULTS_CSV)
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as results_file:
        writer = csv.DictWriter(results_file, fieldnames=RESULT_FIELDS)
        if not file_exists or os.path.getsize(RESULTS_CSV) == 0:
            writer.writeheader()
        writer.writerow(row)

    print("\n--- Benchmark Run Complete ---")
    for field, value in row.items():
        print(f"{field}: {value}")


if __name__ == "__main__":
    run_benchmark(
        expected_student="Shahizz",
        lighting="normal",
        angle="frontal",
        max_frames=100,
        recognize_every_n=8,
    )
