import cv2
import os

def capture_images(student_id, student_name, num_images=10):
    # Create folder name with ID and name
    folder_name = f"{student_id}_{student_name.replace(' ', '_')}"
    save_path = os.path.join("dataset", folder_name)
    os.makedirs(save_path, exist_ok=True)

    cap = cv2.VideoCapture(0)
    count = 0

    print(f"[INFO] Starting image capture for {student_name} (ID: {student_id})")
    print("[INFO] Press 's' to save an image, or 'q' to quit early.")

    while count < num_images:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to capture frame.")
            break

        cv2.imshow("Capture - Press 's' to save", frame)
        key = cv2.waitKey(1)

        if key == ord('s'):
            img_path = os.path.join(save_path, f"{count+1}.jpg")
            cv2.imwrite(img_path, frame)
            print(f"✅ Saved: {img_path}")
            count += 1

        elif key == ord('q'):
            print("[INFO] Capture aborted by user.")
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"[INFO] Saved {count} images for {student_name} in {save_path}")

if __name__ == "__main__":
    student_id = input("Enter Student ID: ")
    student_name = input("Enter Student Name: ")
    capture_images(student_id, student_name)
