# SAIA 1023: Smart Attendance System (Group A)

An automated classroom attendance system built with Python, OpenCV, and DeepFace face recognition. Model A detects and recognizes group members in real time via webcam, displays labeled bounding boxes, and logs attendance to a CSV file.

## Group Members

1. Muhammad Shahizz Ifwat Bin Shahrizal
2. Massafiya binti Khalid
3. Chee Joe Yee
4. Muhammad Adib Farhan bin Ahmad Kusairi
5. Muaz Hilman bin Sudin

## Features

- Real-time webcam face detection and recognition using OpenCV and DeepFace/Facenet512
- On-screen bounding boxes with student names and recognition distance
- Attendance logging to `attendance_log.csv`, with a duplicate-entry cooldown
- Model A benchmarking across lighting, angle, and recognition-stride conditions

## Project Structure

```text
saia1023-smart-attendance-group1/
├── known_faces/
│   ├── Shahizz/
│   ├── Massafiya/
│   ├── Chee/
│   ├── Adib/
│   └── Muaz/
├── sample_outputs/
│   └── sample_attendance.csv
├── attendance_model_a.py
├── benchmark_model_a.py
├── requirements.txt
├── .gitignore
└── README.md
```

`model_b_baseline.py` is not present yet; the current benchmark covers Model A only.

## Setup & Installation

1. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   Windows PowerShell:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

   macOS/Linux:

   ```bash
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   The webcam display requires the GUI-enabled `opencv-python` package, not `opencv-python-headless`.

3. Add clear reference photos to `known_faces/<Student_Name>/`. Member names must match the directory names.

## Usage

Run the primary attendance system:

```bash
python attendance_model_a.py
```

Press `q` to stop the webcam feed. Attendance records are appended to `attendance_log.csv`.

Run the Model A benchmark:

```bash
python benchmark_model_a.py
```

Edit the `run_benchmark` arguments at the bottom of `benchmark_model_a.py` to choose the expected student, lighting, angle, frame limit, and recognition stride. Press `s` to save a sample frame or `q` to stop early. Results are appended to `benchmark_outputs/model_a_results.csv`; annotated images are saved in `benchmark_outputs/samples/`.

`sample_outputs/sample_attendance.csv` is an example submission CSV. `.venv/`, Python bytecode/cache directories, and local `*.log` files are excluded by `.gitignore`.
