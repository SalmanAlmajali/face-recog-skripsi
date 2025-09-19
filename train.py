import cv2
import os
import numpy as np

# Path dataset
dataset_path = "dataset"
model_path = "face_model.xml"

# Inisialisasi recognizer LBPH
recognizer = cv2.face.LBPHFaceRecognizer_create()
detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def get_images_and_labels(path):
    face_samples = []
    ids = []
    label_map = {}  # mapping id -> nama
    current_id = 0

    for person_name in os.listdir(path):
        person_path = os.path.join(path, person_name)
        if not os.path.isdir(person_path):
            continue

        print(f"[INFO] Loading images for {person_name} ...")
        for image_name in os.listdir(person_path):
            image_path = os.path.join(person_path, image_name)
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            faces = detector.detectMultiScale(img)
            for (x, y, w, h) in faces:
                face_samples.append(img[y:y + h, x:x + w])
                ids.append(current_id)

        label_map[current_id] = person_name
        current_id += 1

    return face_samples, ids, label_map


print("[INFO] Training faces...")
faces, ids, label_map = get_images_and_labels(dataset_path)

recognizer.train(faces, np.array(ids))
recognizer.write(model_path)

# Simpan label map biar bisa dipakai saat recognition
import pickle

with open("labels.pkl", "wb") as f:
    pickle.dump(label_map, f)

print(f"[INFO] Training selesai. Model disimpan ke {model_path}")
