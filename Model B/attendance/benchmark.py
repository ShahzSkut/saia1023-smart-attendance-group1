# benchmark.py  (Model B: Haar Cascade + LBPH)
import cv2, os, json, glob, time
import pandas as pd
import matplotlib.pyplot as plt

TEST_DIR = "test"
THRESHOLD = 70                       # must match haar_attendance.py
SCALE, NEIGHBORS, MIN_FACE = 1.2, 5, 80   # must match haar_attendance.py

cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
lbph = cv2.face.LBPHFaceRecognizer_create()
lbph.read("haar_lbph.yml")
labels = {int(k): v for k, v in json.load(open("labels.json")).items()}

rows = []
t0 = time.time()
for path in glob.glob(os.path.join(TEST_DIR, "*", "*.*")):
    if not path.lower().endswith((".jpg", ".jpeg", ".png")):
        continue
    true = os.path.basename(os.path.dirname(path))
    cond = os.path.basename(path).split("_")[0]
    img = cv2.imread(path)
    if img is None:
        continue
    scale = 800 / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, SCALE, NEIGHBORS, minSize=(MIN_FACE, MIN_FACE))
    if len(faces) == 0:
        rows.append(dict(image=path, condition=cond, true=true, detected=False,
                         raw=None, pred=None, dist=None, correct=False))
        continue
    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
    idx, dist = lbph.predict(cv2.resize(gray[y:y+h, x:x+w], (200, 200)))
    pred = labels[idx] if dist < THRESHOLD else "Unknown"
    rows.append(dict(image=path, condition=cond, true=true, detected=True,
                     raw=labels[idx], pred=pred, dist=round(dist, 1),
                     correct=(pred == true)))
elapsed = time.time() - t0

df = pd.DataFrame(rows)
df.to_csv("haar_results.csv", index=False)

print(f"Images tested: {len(df)}")
print(f"Detection rate: {df.detected.mean():.1%}")
print(f"Recognition accuracy: {df.correct.mean():.1%}")
print(f"Speed: {len(df)/elapsed:.1f} images/sec (detection + recognition, incl. file loading)")

by_cond = df.groupby("condition").agg(images=("correct", "size"),
                                      detection=("detected", "mean"),
                                      accuracy=("correct", "mean")).round(3)
print("\nBy condition:")
print(by_cond)
by_cond.to_csv("haar_by_condition.csv")

by_person = df.groupby("true").agg(images=("correct", "size"),
                                   accuracy=("correct", "mean")).round(3)
print("\nBy person (note: unequal image counts):")
print(by_person)

by_cond[["detection", "accuracy"]].plot(kind="bar", ylim=(0, 1))
plt.title("Haar + LBPH by condition")
plt.ylabel("Rate")
plt.tight_layout()
plt.savefig("haar_by_condition.png", dpi=150)

# ---- Threshold sweep (computed from stored raw labels and distances) ----
members = set(labels.values())
sweep = []
for t in range(40, 101, 10):
    correct = fa = fr = 0
    for r in df.itertuples():
        if not r.detected:
            continue
        p = r.raw if r.dist < t else "Unknown"
        correct += (p == r.true)
        fa += (p != "Unknown" and p != r.true)          # wrong name accepted
        fr += (p == "Unknown" and r.true in members)    # member rejected
    sweep.append(dict(threshold=t, accuracy=round(correct / len(df), 3),
                      false_accepts=fa, false_rejects=fr))
sweep_df = pd.DataFrame(sweep)
print("\nThreshold sweep:")
print(sweep_df.to_string(index=False))
sweep_df.to_csv("haar_threshold_sweep.csv", index=False)

print("\nFailures:")
print(df[~df.correct][["image", "true", "pred", "dist"]].to_string(index=False))