import face_recognition
import os
import pickle

DATASET_DIR    = "dataset"
ENCODINGS_FILE = "encodings.pkl"

known_encodings = []
known_names     = []

print("Encoding faces...")

for student_name in os.listdir(DATASET_DIR):
    student_folder = os.path.join(DATASET_DIR, student_name)
    if not os.path.isdir(student_folder):
        continue

    for img_file in os.listdir(student_folder):
        if not img_file.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        img_path = os.path.join(student_folder, img_file)
        image    = face_recognition.load_image_file(img_path)
        encodings = face_recognition.face_encodings(image)

        if encodings:
            known_encodings.append(encodings[0])
            known_names.append(student_name)
            print(f"  OK  {student_name} / {img_file}")
        else:
            print(f"  SKIP  No face in {img_path}")

with open(ENCODINGS_FILE, "wb") as f:
    pickle.dump({"encodings": known_encodings, "names": known_names}, f)

print(f"\nDone. {len(set(known_names))} students, {len(known_encodings)} total encodings saved.")