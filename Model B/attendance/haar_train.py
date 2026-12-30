# haar_train.py
import cv2, os, numpy as np, json

recognizer = cv2.face.LBPHFaceRecognizer_create()
faces, labels, label_map = [], [], {}

for idx, person in enumerate(sorted(os.listdir("dataset_faces"))):
    label_map[idx] = person
    for f in os.listdir(f"dataset_faces/{person}"):
        img = cv2.imread(f"dataset_faces/{person}/{f}", cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        faces.append(cv2.resize(img, (200, 200)))
        labels.append(idx)

recognizer.train(faces, np.array(labels))
recognizer.save("haar_lbph.yml")
json.dump(label_map, open("labels.json", "w"))
print("Trained on", len(faces), "images,", len(label_map), "people")