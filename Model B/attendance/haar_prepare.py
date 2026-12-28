# haar_prepare.py
import cv2, os

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
SRC, DST = "dataset", "dataset_faces"

for person in sorted(os.listdir(SRC)):
    os.makedirs(f"{DST}/{person}", exist_ok=True)
    n = 0
    for f in os.listdir(f"{SRC}/{person}"):
        if not f.lower().endswith((".jpg", ".jpeg", ".png")):
            print("Skipped (unsupported):", person, f); continue
        img = cv2.imread(f"{SRC}/{person}/{f}")
        if img is None: continue
        scale = 800 / max(img.shape[:2])
        if scale < 1: img = cv2.resize(img, None, fx=scale, fy=scale)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        if len(faces) == 0:
            print("No face found:", person, f); continue
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])   # biggest face
        face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
        variants = [face, cv2.flip(face, 1),
                    cv2.convertScaleAbs(face, alpha=1.0, beta=40),
                    cv2.convertScaleAbs(face, alpha=1.0, beta=-40)]
        for v in variants:
            cv2.imwrite(f"{DST}/{person}/prep_{n}.jpg", v); n += 1
    print(person, "->", n, "images")