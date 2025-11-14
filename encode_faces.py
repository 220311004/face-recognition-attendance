import os
import cv2
import face_recognition
import pickle

dataset_path = "dataset"
known_encodings = []
known_names = []

# Loop over each folder and image
for root, dirs, files in os.walk(dataset_path):
    for file in files:
        if file.endswith((".jpg", ".png", ".jpeg")):
            path = os.path.join(root, file)
            name = os.path.basename(root)  # ← uses folder name as student label

            # Load the image and encode the face
            image = cv2.imread(path)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            boxes = face_recognition.face_locations(rgb, model="hog")
            encodings = face_recognition.face_encodings(rgb, boxes)

            for encoding in encodings:
                known_encodings.append(encoding)
                known_names.append(name)

# Save the encodings to a pickle file
data = {"encodings": known_encodings, "names": known_names}
with open("encodings.pickle", "wb") as f:
    pickle.dump(data, f)

print(f"[INFO] Encoded {len(known_names)} face images.")

