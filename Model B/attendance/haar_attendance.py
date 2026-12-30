# haar_attendance.py
import cv2, json, csv, os, time
from datetime import datetime

THRESHOLD = 70                       # LBPH: lower distance = better match
SCALE, NEIGHBORS, MIN_FACE = 1.2, 5, 80

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("haar_lbph.yml")
labels = {int(k): v for k, v in json.load(open("labels.json")).items()}

logged = set()                       # one entry per person per session
if not os.path.exists("attendance.csv"):
    with open("attendance.csv", "w", newline="") as f:
        csv.writer(f).writerow(["Name", "Date", "Time"])

cap = cv2.VideoCapture(0)
prev = time.time()
while True:
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for (x, y, w, h) in face_cascade.detectMultiScale(gray, SCALE, NEIGHBORS,
                                                      minSize=(MIN_FACE, MIN_FACE)):
        roi = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
        idx, dist = recognizer.predict(roi)
        name = labels[idx] if dist < THRESHOLD else "Unknown"
        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, f"{name} ({dist:.0f})", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        if name != "Unknown" and name not in logged:
            now = datetime.now()
            with open("attendance.csv", "a", newline="") as f:
                csv.writer(f).writerow([name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")])
            logged.add(name)

    now_t = time.time()
    fps = 1 / max(now_t - prev, 1e-6)
    prev = now_t
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    cv2.imshow("Attendance (Haar + LBPH)", frame)
    if cv2.waitKey(1) == 27:         # Esc to quit
        break

cap.release()
cv2.destroyAllWindows()