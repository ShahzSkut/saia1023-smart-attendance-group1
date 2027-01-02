import json
from pathlib import Path

import cv2


MODEL_B_DIR = Path(__file__).resolve().parents[1]
REPOSITORY_DIR = MODEL_B_DIR.parent
SOURCE_DIR = REPOSITORY_DIR / "known_faces"  # shared reference photos (Model A uses them too)
DATA_DIR = MODEL_B_DIR / "data"
TRAINING_DIR = DATA_DIR / "dataset_faces"
TEST_DIR = DATA_DIR / "test"
MODEL_DIR = MODEL_B_DIR / "models"
MODEL_PATH = MODEL_DIR / "haar_lbph.yml"
LABELS_PATH = MODEL_DIR / "labels.json"
OUTPUT_DIR = MODEL_B_DIR / "outputs"
BENCHMARK_OUTPUT_DIR = OUTPUT_DIR / "benchmark"
ATTENDANCE_CSV = OUTPUT_DIR / "attendance.csv"

# Settings quoted in the report. Change them here only.
RECOGNITION_THRESHOLD = 80            # LBPH distance: below = accepted, lower is better
FACE_SIZE = (200, 200)                # every face is cropped and resized to this
DETECT_SCALE = 1.2                    # Haar detectMultiScale scale factor
DETECT_NEIGHBORS = 5                  # Haar minimum neighbours
MIN_FACE_SIZE = 80                    # smallest face (pixels) accepted in live/benchmark
PREPARE_SCALE = 1.1                   # looser detector for still reference photos
PREPARE_MIN_FACE_SIZE = 60
MAX_IMAGE_SIDE = 800                  # large photos are shrunk to this before detection
FACE_CONFIRM_FRAMES = 3               # live: same name on this many frames in a row before logging
MIN_MARGIN = 10                       # live: best match must beat the next person by this distance
CROP_MAX_SIDE = 300                   # training images up to this size are treated as ready-made crops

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


def load_labels():
    with LABELS_PATH.open(encoding="utf-8") as label_file:
        return {int(key): value for key, value in json.load(label_file).items()}


def load_trained_recognizer():
    if not MODEL_PATH.is_file() or not LABELS_PATH.is_file():
        raise FileNotFoundError(
            f"Trained model not found in {MODEL_DIR}. Run haar_train.py first."
        )
    recognizer = create_lbph_recognizer()
    recognizer.read(str(MODEL_PATH))
    return recognizer, load_labels()


def list_images(folder):
    return sorted(
        path
        for path in Path(folder).iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def shrink(image):
    scale = MAX_IMAGE_SIDE / max(image.shape[:2])
    if scale < 1:
        return cv2.resize(image, None, fx=scale, fy=scale)
    return image


def largest_face(faces):
    return max(faces, key=lambda box: box[2] * box[3])


def rank_labels(recognizer, roi):
    """Best LBPH distance for every person, closest first: [(label, distance), ...]."""
    collector = cv2.face.StandardCollector_create()
    recognizer.predict_collect(roi, collector)
    best = {}
    for label, distance in collector.getResults(sorted=True):
        if label not in best or distance < best[label]:
            best[label] = distance
    return sorted(best.items(), key=lambda item: item[1])


def identify(ranked, labels):
    """Return (name, distance, margin). 'Unknown' if too far away or too close to call."""
    label, distance = ranked[0]
    margin = ranked[1][1] - distance if len(ranked) > 1 else float("inf")
    if distance < RECOGNITION_THRESHOLD and margin >= MIN_MARGIN:
        return labels[label], distance, margin
    return "Unknown", distance, margin
