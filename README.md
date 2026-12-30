# SAIA 1023 Smart Attendance System

A classroom attendance project comparing two webcam face-recognition
approaches:

- **Model A:** DeepFace embeddings with OpenCV detection.
- **Model B:** OpenCV Haar Cascade detection with LBPH recognition.

## Repository layout

```text
├── main.py                       # terminal menu (run either model, enroll a student)
├── enroll_capture.py             # guided webcam capture used by the menu
├── known_faces/                  # shared local reference photos (not published)
├── sample_outputs/               # example attendance CSV
├── Model A/
│   ├── attendance_model_a.py
│   ├── benchmark_model_a.py
│   ├── requirements.txt
│   └── outputs/archive/           # original tracked Model A CSV reports
└── Model B/
    ├── attendance/                # collection, preparation, train, demo, benchmark
    ├── models/                    # bundled LBPH model and label map
    ├── outputs/archive/           # reports retained from the original run
    └── requirements.txt
```

Each model has its own dependencies and generated output. `known_faces/` is
shared; keep real face images local and do not commit them.

## Menu launcher (`main.py`)

`main.py` is a terminal menu that runs both models, so nothing has to be typed
by path. Set up the two environments first (see the setup sections below), then
run it from the repository root:

```powershell
python main.py
```

Each model runs with its own `Model A\.venv` or `Model B\.venv`. If an
environment is missing, the menu falls back to the Python that started it,
which may not have the right libraries. Enter the number or letter of a menu
item; `0` goes back (or quits from the main menu).

### Main menu

| Key | Item | What it does |
|---|---|---|
| `1` | Model A | Opens the Model A menu (DeepFace + Facenet512). |
| `2` | Model B | Opens the Model B menu (Haar Cascade + LBPH). |
| `E` | Enroll new student | Captures reference photos for a new student and updates both models. |
| `0` | Quit | Exits. |

### Model A menu

| Key | Item | What it does |
|---|---|---|
| `1` | Run live attendance | Webcam recognition with labelled boxes and FPS. Logs to `Model A/outputs/attendance.csv` (60-second cool-down per person). Press `q` to stop. |
| `2` | Run webcam benchmark | Asks for the expected student, lighting and angle, then evaluates 100 frames. Results and samples go to `Model A/outputs/benchmark/`. Press `q` to stop early, `s` to save a sample. |

### Model B menu

| Key | Item | What it does |
|---|---|---|
| `1` | Run live attendance | Webcam recognition: green box with the name, red box for "Unknown", live FPS. Logs once per person per session to `Model B/outputs/attendance.csv`. Press `Esc` to stop. |
| `2` | Run benchmark (test photos) | Evaluates every photo in `Model B/data/test/<Name>/` and prints accuracy, error types (wrong name / unknown / no face), photos per second, tables by lighting and angle, and a threshold sweep. Results go to `Model B/outputs/benchmark/`. |
| `3` | Collect webcam images | Asks for a name and a condition (normal, dim, backlit, side), then captures 50 frames: 40 training crops (`Model B/data/dataset_faces/`) and 10 test photos (`Model B/data/test/`). |
| `4` | Prepare faces from known_faces/ | Crops the face from each reference photo in `known_faces/<Name>/` to 200x200 grayscale and adds mirrored, brighter and darker copies. Photos with no detectable face are skipped and listed. |
| `5` | Train recognizer | Trains LBPH on `Model B/data/dataset_faces/` and saves `Model B/models/haar_lbph.yml` and `labels.json`. Live attendance and the benchmark use the last trained model, so train again after the data changes. |

### Enroll a new student (`E`)

1. Type the student's name. It becomes the folder name and the name in both
   attendance CSVs, so use the same spelling for both models.
2. The webcam opens with 10 pose prompts (straight, smile, slight left and
   right, up, down, closer, farther). Press `Space` for each photo; a photo is
   only accepted when a face is detected. At least 5 photos are needed. `Esc`
   finishes early.
3. The photos are saved to `known_faces/<Name>/`, which both models share.
4. Model B is prepared and retrained automatically. If it has no existing
   training data, retraining is skipped so the model does not end up knowing
   only the new person.
5. Start live attendance again to pick up the new student. Model A reads
   `known_faces/` on every start, so it needs no retraining, but startup is
   slower with more photos.

Enrollment photos stay on the local machine. Enrolling changes Model B's
trained model, so re-run the Model B benchmark afterwards if you quote its
results.

### Typical workflow

1. Add reference photos to `known_faces/<Name>/` (or use `E`).
2. Model B: `4` Prepare, then `5` Train.
3. Run live attendance (`1`) for either model.
4. Run the benchmarks (`2`) and copy the result files into `sample_outputs/`.

## Model A setup and demo

Use Python 3.12 and a dedicated environment:

```powershell
py -3.12 -m venv "Model A\.venv"
& "Model A\.venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip
python -m pip install -r "Model A\requirements.txt"
```

Place reference photos in `known_faces/<Student_Name>/`, then run:

```powershell
python "Model A\attendance_model_a.py"
```

Press `q` to stop. New attendance is appended to
`Model A/outputs/attendance.csv`.

Run the Model A webcam benchmark with
`python "Model A\benchmark_model_a.py"`. Its expected student, lighting,
angle, frame limit, and recognition stride are configured at the bottom of
that script. Results and sample images are saved under
`Model A/outputs/benchmark/`.

## Model B setup and demo

Model B needs OpenCV contrib for LBPH. Keep its environment separate from
Model A's:

```powershell
py -3.12 -m venv "Model B\.venv"
& "Model B\.venv\Scripts\Activate.ps1"
python -m pip install --upgrade pip
python -m pip install -r "Model B\requirements.txt"
python "Model B\attendance\haar_attendance.py"
```

Press `Esc` to stop. New attendance is saved to
`Model B/outputs/attendance.csv`.

The bundled model loads, but a local spot check recognized only 3 of the 10
available `Muaz` and `Shahizz` reference photos. This is not a held-out
accuracy test; verify recognition with each intended participant and retrain
before relying on it. Its labels are `Farhan`, `Joey`, `Massafiya`, `Muaz`,
and `Shahizz`. Reference photos for `Adib`, `Chee`, and `Massafiya` are
currently absent.

### Train a fresh Model B model

Put each participant's reference photos in `known_faces/<Student_Name>/`.
From the repository root, with the Model B environment active, run:

```powershell
python "Model B\attendance\haar_prepare.py"
python "Model B\attendance\haar_train.py"
```

Prepared crops are stored in the ignored `Model B/data/dataset_faces/`;
the trained model and label map replace the files under `Model B/models/`.
Alternatively, collect webcam training/test frames with
`python "Model B\attendance\haar_collect.py" Muaz normal`. One out of every
five frames (10 of the default 50) is saved as a labeled test image.

### Benchmark Model B

Benchmark test photos are not included. Collect or add labeled images under
`Model B/data/test/<Student_Name>/`, named `<lighting>_<angle>_<number>.jpg` (for example
`dim_left_02.jpg`; use the folder `Unknown` for non-members), then run:

```powershell
python "Model B\attendance\benchmark.py"
```

CSV summaries and the condition chart are written to the ignored
`Model B/outputs/benchmark/`. Live recognition and the benchmark share the
threshold in `Model B/attendance/haar_config.py`.

## Group members

1. Muhammad Shahizz Ifwat Bin Shahrizal
2. Massafiya binti Khalid
3. Chee Joe Yee
4. Muhammad Adib Farhan bin Ahmad Kusairi
5. Muaz Hilman bin Sudin

## Privacy and generated files

The root `.gitignore` is the single source of ignore rules for the repository.
It excludes virtual environments, local reference/training/test photos, and
new runtime attendance and benchmark output. The original tracked CSV reports
are preserved under each model's `outputs/archive/`.
