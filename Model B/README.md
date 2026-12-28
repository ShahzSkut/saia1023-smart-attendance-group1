# Smart Attendance System: Model B (Haar Cascade + LBPH)

SAIA 1023 AI and Its Applications, Group Assignment.
Detects and recognizes group members from a webcam, draws a labelled bounding box, and logs attendance (Name, Date, Time) to a CSV file.

## Method
- **Detection:** Haar Cascade (`haarcascade_frontalface_default.xml`)
- **Recognition:** LBPH (Local Binary Patterns Histograms)
- Compared against Model A (DeepFace) in the project report.

## Requirements
- Python [your version]
- Install dependencies:

```bash
pip install -r requirements.txt
```

## Folder layout
```
attendance/
├── dataset/          # original photos per person (not included, private)
├── dataset_faces/    # cropped 200x200 grayscale faces (not included)
├── test/             # test photos named <condition>_<n>.jpg (not included)
├── haar_collect.py   # capture training and test images from the webcam
├── haar_prepare.py   # crop faces from existing photos
├── haar_train.py     # train the LBPH recognizer
├── haar_attendance.py# live recognition and CSV logging
├── benchmark.py      # evaluate on the test set
└── attendance.csv    # sample output
```

## How to run
```bash
cd attendance
python haar_collect.py <Name> <condition>   # e.g. Muaz normal
python haar_prepare.py                      # only for existing photos
python haar_train.py
python haar_attendance.py                   # Esc to quit
python benchmark.py
```

## Output
- `attendance.csv`: columns `Name, Date, Time` (one entry per person per session)
- `haar_results.csv`, `haar_by_condition.csv`, `haar_by_condition.png`: benchmark results

## Notes
- Face photos are not published for privacy reasons.
- `THRESHOLD` in `haar_attendance.py` and `benchmark.py` controls how strict recognition is (lower = stricter).

## Group members
Farhan, Joey, Massafiya, Muaz, Shahizz