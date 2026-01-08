import cv2
import face_recognition
from ultralytics import YOLO
import numpy as np
import os
from collections import defaultdict

# Load face dataset
face_encodings = []
face_names = []
dataset_path = 'dataset'
for filename in os.listdir(dataset_path):
    if filename.endswith('.jpg') or filename.endswith('.png'):
        image_path = os.path.join(dataset_path, filename)
        image = face_recognition.load_image_file(image_path)
        encodings = face_recognition.face_encodings(image)
        if len(encodings) > 0:
            face_encodings.append(encodings[0])
            face_names.append(os.path.splitext(filename)[0])

# Load YOLO pose model
model = YOLO('yolov8n-pose.pt')

# Initialize webcam
camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Tracking keypoints across frames
previous_positions = defaultdict(lambda: None)
movement_threshold = 20

while True:
    ret, frame = camera.read()
    if not ret:
        print("Failed to grab frame.")
        break

    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Face Recognition
    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings_in_frame = face_recognition.face_encodings(rgb_small_frame, face_locations)

    face_names_in_frame = []
    for face_encoding in face_encodings_in_frame:
        matches = face_recognition.compare_faces(face_encodings, face_encoding, tolerance=0.5)
        name = "Unknown"
        face_distances = face_recognition.face_distance(face_encodings, face_encoding)
        if len(face_distances) > 0:
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = face_names[best_match_index]
        face_names_in_frame.append(name)

    # Pose Detection
    results = model.predict(frame, save=False, verbose=False)
    boxes = results[0].boxes.xyxy.cpu().numpy() if results[0].boxes is not None else []
    keypoints = results[0].keypoints.xy.cpu().numpy() if results[0].keypoints is not None else []

    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = box.astype(int)
        label = "Unknown"

        # Try to match face to bounding box
        for (top, right, bottom, left), name in zip(face_locations, face_names_in_frame):
            top, right, bottom, left = top*4, right*4, bottom*4, left*4
            if x1 < left < x2 and y1 < top < y2:
                label = name
                break

        # Get keypoints for this person
        person_keypoints = keypoints[idx] if idx < len(keypoints) else None
        if person_keypoints is not None:
            center_y = np.mean(person_keypoints[:, 1])
            prev_center_y = previous_positions[label]

            activity = "Idle"

            # Movement detection (walking)
            if prev_center_y is not None and abs(center_y - prev_center_y) > movement_threshold:
                activity = "Walking"
            else:
                # Posture detection (sitting/standing)
                shoulder_y = np.mean(person_keypoints[[5, 6], 1])
                hip_y = np.mean(person_keypoints[[11, 12], 1])
                torso_length = abs(shoulder_y - hip_y)

                if torso_length < 50:
                    activity = "Sitting"

                # Sleeping detection (head tilt and low eye keypoints)
                head_y = person_keypoints[0, 1]
                eye_left_y = person_keypoints[1, 1]
                eye_right_y = person_keypoints[2, 1]

                if head_y > shoulder_y and abs(eye_left_y - eye_right_y) < 5:
                    activity = "Sleeping"

                # Smile detection (optional - would need mouth keypoints or facial emotion library)
                # Talking detection (optional - requires lip movement tracking)

            previous_positions[label] = center_y

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{label}: {activity}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow('Real-Time Multi-Person Behavior Analysis', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
