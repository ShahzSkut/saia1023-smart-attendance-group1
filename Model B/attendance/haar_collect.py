# haar_collect.py
# Usage: python haar_collect.py <Name> [condition]   e.g. python haar_collect.py Muaz dim
import cv2, os, sys, time

SCALE, NEIGHBORS, MIN_FACE = 1.2, 5, 80

if len(sys.argv) < 2:
    sys.exit("Usage: python haar_collect.py <Name> [condition]")
name = sys.argv[1]
cond = sys.argv[2] if len(sys.argv) > 2 else "normal"

train_dir = f"dataset_faces/{name}"
test_dir = f"test/{name}"
os.makedirs(train_dir, exist_ok=True)
os.makedirs(test_dir, exist_ok=True)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cap = cv2.VideoCapture(0)
TARGET, saved = 50, 0

while saved < TARGET:
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, SCALE, NEIGHBORS, minSize=(MIN_FACE, MIN_FACE))
    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])   # biggest face only
        stamp = int(time.time() * 1000)
        if saved % 5 == 4:      # every 5th capture goes to the test set (full frame)
            cv2.imwrite(f"{test_dir}/{cond}_{stamp}.jpg", frame)
        else:                   # the rest are training crops
            cv2.imwrite(f"{train_dir}/{cond}_{stamp}.jpg",
                        cv2.resize(gray[y:y+h, x:x+w], (200, 200)))
        saved += 1
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.putText(frame, f"{name} [{cond}] {saved}/{TARGET}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.imshow("Collecting (Esc to stop)", frame)
    if cv2.waitKey(150) == 27:
        break

cap.release()
cv2.destroyAllWindows()
print("Saved", saved, "images for", name, "-", cond)