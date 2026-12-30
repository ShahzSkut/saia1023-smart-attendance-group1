# main.py - terminal menu for the Smart Attendance System (Model A and Model B)
# Run from the repository root:  python main.py
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KNOWN_FACES = ROOT / "known_faces"                    # shared reference photos
ENROLL_SCRIPT = ROOT / "enroll_capture.py"
MODEL_B_TRAINING = ROOT / "Model B" / "data" / "dataset_faces"

MODELS = {
    "1": {
        "title": "Model A: YuNet + Facenet512 (DeepFace)",
        "cwd": ROOT / "Model A",
        "env": {"TF_ENABLE_ONEDNN_OPTS": "0"},        # oneDNN off, as stated in the report
        "actions": [
            {"label": "Run live attendance", "script": "attendance_model_a.py",
             "hint": "Press q in the camera window to stop."},
            {"label": "Run webcam benchmark",
             "code": "import sys; from benchmark_model_a import run_benchmark; "
                     "run_benchmark(sys.argv[1], sys.argv[2], sys.argv[3])",
             "prompts": [("Expected student (folder name)", None),
                         ("Lighting (e.g. bright/dim)", "bright"),
                         ("Angle (e.g. front/left/right)", "front")],
             "hint": "Press q to stop early, s to save a sample."},
        ],
    },
    "2": {
        "title": "Model B: Haar Cascade + LBPH",
        "cwd": ROOT / "Model B" / "attendance",
        "env": {},
        "actions": [
            {"label": "Run live attendance", "script": "haar_attendance.py",
             "hint": "Press Esc in the camera window to stop."},
            {"label": "Run benchmark (test photos)", "script": "benchmark.py"},
            {"label": "Collect webcam images (training + test)", "script": "haar_collect.py",
             "prompts": [("Student name", None), ("Condition (normal/dim/backlit/side)", "normal")],
             "hint": "Press Esc to stop early."},
            {"label": "Prepare faces from known_faces/", "script": "haar_prepare.py"},
            {"label": "Train recognizer", "script": "haar_train.py"},
        ],
    },
}


def venv_python(start: Path) -> str:
    """Use the nearest .venv at or above the folder, else the Python running this menu."""
    exe = Path("Scripts/python.exe") if os.name == "nt" else Path("bin/python")
    for folder in [start, *start.parents]:
        candidate = folder / ".venv" / exe
        if candidate.exists():
            return str(candidate)
        if folder == ROOT:
            break
    return sys.executable


def ask(question, default):
    suffix = f" [{default}]" if default else ""
    while True:
        answer = input(f"{question}{suffix}: ").strip() or (default or "")
        if answer:
            return answer


def pause():
    input("\nPress Enter to return to the menu...")


def run_action(model, action):
    if "script" in action and not (model["cwd"] / action["script"]).exists():
        print(f"\nScript not found: {model['cwd'] / action['script']}")
        pause()
        return
    answers = [ask(q, d) for q, d in action.get("prompts", [])]
    py = venv_python(model["cwd"])
    if "code" in action:
        cmd = [py, "-c", action["code"], *answers]
    else:
        cmd = [py, action["script"], *answers]
    print(f"\n{action['label']} ...  {action.get('hint', '')}\n")
    try:
        subprocess.run(cmd, cwd=model["cwd"], env={**os.environ, **model["env"]})
    except KeyboardInterrupt:
        print("\nStopped.")
    pause()


def clean_name(raw):
    return re.sub(r"[^A-Za-z0-9 _-]", "", raw).strip().replace(" ", "_")


def trained_people():
    if not MODEL_B_TRAINING.is_dir():
        return 0
    return sum(1 for d in MODEL_B_TRAINING.iterdir() if d.is_dir() and any(d.iterdir()))


def enroll_student():
    print("\n=== Enroll new student ===")
    print("Use the same name for both models (it becomes the folder and CSV name).")
    name = clean_name(input("Student name (blank to cancel): "))
    if not name:
        print("Cancelled.")
        return

    known_dir = KNOWN_FACES / name
    existing = known_dir.is_dir() and any(f.name != ".gitkeep" for f in known_dir.iterdir())
    if existing and input(f"'{name}' already exists. Add more photos? (y/n): ").strip().lower() != "y":
        return

    b = MODELS["2"]
    py = venv_python(b["cwd"])  # Model B's environment has OpenCV

    print("\nThe camera will open. Press SPACE for each photo (10 poses, at least 5 needed).")
    if subprocess.run([py, str(ENROLL_SCRIPT), name, str(known_dir)]).returncode != 0:
        print("\nEnrollment cancelled or fewer than 5 photos taken.")
        pause()
        return

    # Safety: training replaces the model, so it must still know the existing students.
    if trained_people() < 2:
        print("\nPhotos saved to known_faces/, but Model B was NOT retrained:")
        print("Model B/data/dataset_faces/ has no existing students, so a new model would")
        print("only know this one person. Restore the training data first (see README), then")
        print("choose Model B > Prepare faces and Train recognizer.")
        pause()
        return

    for script in ("haar_prepare.py", "haar_train.py"):
        print(f"\nModel B: {script} ...")
        if subprocess.run([py, script], cwd=b["cwd"]).returncode != 0:
            print(f"{script} failed. See the message above.")
            pause()
            return

    print(f"\n'{name}' enrolled.")
    print(" - Model B is retrained. Restart its live attendance to load the new model.")
    print(" - Model A reads known_faces/ every time it starts, so it will pick them up.")
    pause()


def model_menu(model):
    while True:
        print(f"\n=== {model['title']} ===")
        for i, action in enumerate(model["actions"], 1):
            print(f"  {i}. {action['label']}")
        print("  0. Back")
        choice = input("Select: ").strip()
        if choice == "0":
            return
        if choice.isdigit() and 1 <= int(choice) <= len(model["actions"]):
            run_action(model, model["actions"][int(choice) - 1])
        else:
            print("Invalid choice.")


def main():
    while True:
        print("\n=== Smart Attendance System ===")
        for key, model in MODELS.items():
            print(f"  {key}. {model['title']}")
        print("  E. Enroll new student")
        print("  0. Quit")
        choice = input("Select: ").strip().lower()
        if choice == "0":
            print("Goodbye.")
            return
        if choice == "e":
            enroll_student()
        elif choice in MODELS:
            model_menu(MODELS[choice])
        else:
            print("Invalid choice.")


if __name__ == "__main__":
    main()
