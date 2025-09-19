import cv2
import pickle

# Load model dan label
model_path = "face_model.xml"
labels_path = "labels.pkl"

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(model_path)

with open(labels_path, "rb") as f:
    label_map = pickle.load(f)

# Cascade untuk deteksi wajah
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Mulai kamera
cap = cv2.VideoCapture(0)

print("[INFO] Tekan 'q' untuk keluar...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5)

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        id_, confidence = recognizer.predict(roi_gray)

        if confidence < 80:  # Semakin kecil semakin bagus
            name = label_map.get(id_, "Fulan")
            text = f"{name} ({round(100 - confidence, 2)}%)"
        else:
            text = "Fulan"

        # Gambar kotak dan teks
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
