import face_recognition
import cv2
import pickle
import csv
import os
from datetime import datetime

# ============================
# Load known face encodings
# ============================
with open("encodings.pickle", "rb") as f:
    data = pickle.load(f)

print("✅ All registered students:", set(data["names"]))

# ============================
# Initialize webcam
# ============================
print("[INFO] Starting attendance system... Press 'q' to quit.")
video_capture = cv2.VideoCapture(0)

# ============================
# Create daily attendance file
# ============================
today_date = datetime.now().strftime("%Y-%m-%d")
filename = f"attendance_{today_date}.csv"

if not os.path.isfile(filename):
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Student_ID", "Name", "Status", "Timestamp"])

# Keep track of students who have been marked present
seen_students = set()

# ============================
# Start recognition loop
# ============================
while True:
    ret, frame = video_capture.read()
    if not ret:
        print("[ERROR] Failed to grab frame.")
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    boxes = face_recognition.face_locations(rgb_frame)
    encodings = face_recognition.face_encodings(rgb_frame, boxes)

    for (box, encoding) in zip(boxes, encodings):
        matches = face_recognition.compare_faces(data["encodings"], encoding, tolerance=0.45)
        face_distances = face_recognition.face_distance(data["encodings"], encoding)
        best_match_index = face_distances.argmin()

        name_display = "Unknown"
        student_id = "N/A"

        if matches[best_match_index]:
            full_name = data["names"][best_match_index]
            # Folder name format is "ID_Name"
            if "_" in full_name:
                student_id, student_name = full_name.split("_", 1)
                name_display = f"{student_name.replace('_', ' ')} ({student_id})"
            else:
                student_name = full_name
                name_display = student_name

            # Mark attendance if not already marked
            if full_name not in seen_students:
                seen_students.add(full_name)
                print(f"{name_display}: P")

                with open(filename, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([student_id, student_name.replace('_', ' '), "P", datetime.now().strftime("%Y-%m-%d %H:%M:%S")])

        # Draw rectangle and name on frame
        top, right, bottom, left = box
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.rectangle(frame, (left, bottom - 25), (right, bottom), (0, 255, 0), cv2.FILLED)
        cv2.putText(frame, name_display, (left + 6, bottom - 6),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)

    cv2.imshow("Face Recognition Attendance", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ============================
# Mark absentees after session
# ============================
all_students = set(data["names"])
absent_students = all_students - seen_students

with open(filename, "a", newline="") as f:
    writer = csv.writer(f)
    for full_name in absent_students:
        if "_" in full_name:
            student_id, student_name = full_name.split("_", 1)
        else:
            student_id, student_name = "N/A", full_name
        print(f"{student_name.replace('_', ' ')} ({student_id}): A")
        writer.writerow([student_id, student_name.replace('_', ' '), "A", datetime.now().strftime("%Y-%m-%d %H:%M:%S")])

video_capture.release()
cv2.destroyAllWindows()
print("[INFO] Attendance marking complete.")
