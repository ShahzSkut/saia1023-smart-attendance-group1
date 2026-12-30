# SAIA 1023 Smart Attendance System

A classroom attendance project comparing two webcam face-recognition
approaches:

- **Model A:** DeepFace embeddings with OpenCV detection.
- **Model B:** OpenCV Haar Cascade detection with LBPH recognition.

## Repository layout

```text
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
`Model B/data/test/<Student_Name>/`, then run:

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
