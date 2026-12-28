from pathlib import Path

import cv2


MODEL_B_DIR = Path(__file__).resolve().parents[1]
REPOSITORY_DIR = MODEL_B_DIR.parent
DATA_DIR = MODEL_B_DIR / "data"
TRAINING_DIR = DATA_DIR / "dataset_faces"
TEST_DIR = DATA_DIR / "test"
MODEL_DIR = MODEL_B_DIR / "models"
MODEL_PATH = MODEL_DIR / "haar_lbph.yml"
LABELS_PATH = MODEL_DIR / "labels.json"
OUTPUT_DIR = MODEL_B_DIR / "outputs"
BENCHMARK_OUTPUT_DIR = OUTPUT_DIR / "benchmark"
ATTENDANCE_CSV = OUTPUT_DIR / "attendance.csv"
RECOGNITION_THRESHOLD = 80
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_face_cascade():
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if cascade.empty():
        raise RuntimeError("OpenCV could not load its frontal-face Haar cascade.")
    return cascade


def create_lbph_recognizer():
    face_module = getattr(cv2, "face", None)
    factory = getattr(face_module, "LBPHFaceRecognizer_create", None)
    if factory is None:
        raise RuntimeError(
            "LBPH is unavailable. Install Model B dependencies from "
            "'Model B/requirements.txt' in its own virtual environment."
        )
    return factory()
