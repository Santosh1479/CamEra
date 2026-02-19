import os
import pickle
import cv2
import face_recognition
import time
from datetime import datetime

def load_model(class_name):
    # Adjusted path to point to the Data/models directory relative to this file
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, "Data", "models", f"{class_name}_model.pkl")
    if not os.path.exists(model_path):
        print(f"[ERROR] Model for class '{class_name}' not found at {model_path}.")
        return None
    with open(model_path, "rb") as f:
        return pickle.load(f)

def detect_people(frame, model):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    boxes = face_recognition.face_locations(rgb, model="hog")
    encodings = face_recognition.face_encodings(rgb, boxes)

    results = []
    for enc in encodings:
        try:
            name = model.predict([enc])[0]
            results.append(name)
        except Exception:
            results.append("Unknown")
    return boxes, results

def main():
    class_name = input("Enter the model name: ")
    model = load_model(class_name)
    if model is None:
        return

    # Prepare save directory
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    save_dir = os.path.join(base_dir, "images")
    os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(0)
    print("[INFO] Camera started. Press 'q' to quit.")

    last_capture = 0
    img_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to capture from camera.")
            break

        now = time.time()
        if now - last_capture >= 3:
            boxes, names = detect_people(frame, model)
            for (box, name) in zip(boxes, names):
                top, right, bottom, left = box
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            # Save the frame with rectangles and names
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            img_path = os.path.join(save_dir, f"capture_{timestamp}_{img_count}.jpg")
            cv2.imwrite(img_path, frame)
            print(f"[INFO] Saved {img_path}")
            img_count += 1
            last_capture = now

        cv2.imshow("Detected People", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()