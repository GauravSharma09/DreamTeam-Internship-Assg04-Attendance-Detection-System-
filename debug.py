import face_recognition
import pickle
import os
import cv2

print("=" * 50)
print("CHECKING encodings.pkl")
print("=" * 50)

# Check if file exists
if not os.path.exists("encodings.pkl"):
    print("ERROR: encodings.pkl not found!")
    print("Run: python encode_faces.py")
else:
    with open("encodings.pkl", "rb") as f:
        data = pickle.load(f)

    encodings = data["encodings"]
    names     = data["names"]

    print(f"Total encodings: {len(encodings)}")
    print(f"Students found:  {set(names)}")
    print()

    if len(encodings) == 0:
        print("ERROR: encodings.pkl is EMPTY!")
        print("Photos might not have detectable faces.")

print()
print("=" * 50)
print("CHECKING dataset/ folder")
print("=" * 50)

if not os.path.exists("dataset"):
    print("ERROR: dataset/ folder not found!")
else:
    for student in os.listdir("dataset"):
        folder = os.path.join("dataset", student)
        if not os.path.isdir(folder):
            continue

        photos = [f for f in os.listdir(folder)
                  if f.lower().endswith((".jpg",".jpeg",".png"))]
        print(f"\nStudent: {student} — {len(photos)} photos")

        for photo in photos:
            path  = os.path.join(folder, photo)
            image = face_recognition.load_image_file(path)
            encs  = face_recognition.face_encodings(image)

            if encs:
                print(f"  OK    {photo}")
            else:
                print(f"  FAIL  {photo}  ← no face detected in this photo")

print()
print("=" * 50)
print("LIVE CAMERA TEST")
print("=" * 50)

if os.path.exists("encodings.pkl"):
    with open("encodings.pkl", "rb") as f:
        data = pickle.load(f)

    cap = cv2.VideoCapture(0)
    print("Camera opened. Press Q to quit.")
    print("Watch the terminal for match results...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb       = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        small_rgb = cv2.resize(rgb, (0, 0), fx=0.5, fy=0.5)

        locations = face_recognition.face_locations(small_rgb, model="hog")
        encodings = face_recognition.face_encodings(small_rgb, locations)

        for enc in encodings:
            distances = face_recognition.face_distance(data["encodings"], enc)
            if len(distances) > 0:
                best_idx  = distances.argmin()
                best_dist = distances[best_idx]
                best_name = data["names"][best_idx]
                print(f"  Best match: {best_name}  distance: {best_dist:.3f}  "
                      f"({'MATCH' if best_dist < 0.6 else 'NO MATCH — too far'})")

        cv2.imshow("Debug Camera — Press Q to quit", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()