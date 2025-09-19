import cv2
import os

# nama orang yang mau disimpan
person_name = "Hilal"
data_path = "dataset"
person_path = os.path.join(data_path, person_name)

# bikin folder kalau belum ada
if not os.path.exists(person_path):
    os.makedirs(person_path)

# buka kamera
cap = cv2.VideoCapture(0)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        # crop wajah
        face = frame[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))
        file_name = f"{person_path}/{count}.jpg"
        cv2.imwrite(file_name, face)
        count += 1

        # gambar kotak di layar
        cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 2)

    cv2.imshow("Dataset Builder", frame)

    # stop kalau tekan ESC atau sudah ambil 100 gambar
    if cv2.waitKey(1) == 27 or count >= 100:
        break

cap.release()
cv2.destroyAllWindows()
