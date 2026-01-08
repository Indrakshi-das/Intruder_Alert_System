import cv2
import numpy as np
import mediapipe as mp
from ultralytics import YOLO

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Initialize YOLOv8 for person detection
model = YOLO('yolov8n.pt')  # Nano model for faster processing

# Initialize webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Get frame dimensions
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Function to classify action based on keypoint visibility and position
def classify_action(landmarks, bbox_height):
    if not landmarks:
        return "No person detected", 0.0

    # Get keypoint coordinates and visibility
    left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
    left_knee = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
    left_ankle = landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value]

    # Visibility scores
    shoulder_vis = left_shoulder.visibility
    hip_vis = left_hip.visibility
    knee_vis = left_knee.visibility
    ankle_vis = left_ankle.visibility

    # Average confidence for visible keypoints
    confidence = min(shoulder_vis, hip_vis, knee_vis, ankle_vis)

    # Adjust visibility threshold based on distance (smaller bbox = farther person)
    vis_threshold = 0.6 if bbox_height > 0.3 else 0.4

    # Logic for standing vs sitting
    # Standing: Lower body (knee, ankle) visible, hip in lower half of frame
    if (knee_vis > vis_threshold and ankle_vis > vis_threshold and 
        left_hip.y > 0.5 and confidence > 0.5):
        return "Standing", confidence
    # Sitting: Lower body less visible, hip in upper half or invisible
    elif (knee_vis < vis_threshold or ankle_vis < vis_threshold) and (
        left_hip.y < 0.4 or hip_vis < vis_threshold) and shoulder_vis > vis_threshold:
        return "Sitting", confidence
    else:
        return "Unknown", confidence

# Main loop for real-time webcam processing
print("Starting webcam... Press 'q' to quit.")
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture frame.")
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect people using YOLOv8
    results = model.track(frame_rgb, persist=True, classes=[0])  # Class 0 = person

    # Process each detected person
    for result in results:
        if result.boxes is None or len(result.boxes) == 0:
            continue

        for box in result.boxes:
            # Get bounding box coordinates and ID
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            person_id = int(box.id) if box.id is not None else 0

            # Calculate normalized bbox height for distance estimation
            bbox_height = (y2 - y1) / frame_height

            # Crop person region for pose detection
            person_crop = frame_rgb[y1:y2, x1:x2]
            if person_crop.size == 0:
                continue

            # Process cropped region with MediaPipe Pose
            pose_results = pose.process(person_crop)

            # Classify action
            action, confidence = "Unknown", 0.0
            if pose_results.pose_landmarks:
                # Adjust landmarks to original frame coordinates
                for landmark in pose_results.pose_landmarks.landmark:
                    landmark.x = (landmark.x * (x2 - x1) + x1) / frame_width
                    landmark.y = (landmark.y * (y2 - y1) + y1) / frame_height

                # Draw landmarks on original frame
                mp_drawing.draw_landmarks(frame, pose_results.pose_landmarks, 
                                        mp_pose.POSE_CONNECTIONS)

                # Classify action
                action, confidence = classify_action(pose_results.pose_landmarks.landmark, 
                                                    bbox_height)

                # Print debug info
                left_shoulder = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
                left_hip = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_HIP.value]
                left_knee = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_KNEE.value]
                left_ankle = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_ANKLE.value]
                print(f"Person {person_id}: Action: {action}, Confidence: {confidence:.2f}, "
                      f"Bbox Height: {bbox_height:.2f}")
                print(f"Keypoints - Shoulder: ({left_shoulder.x:.2f}, {left_shoulder.y:.2f}, vis: {left_shoulder.visibility:.2f}), "
                      f"Hip: ({left_hip.x:.2f}, {left_hip.y:.2f}, vis: {left_hip.visibility:.2f}), "
                      f"Knee: ({left_knee.x:.2f}, {left_knee.y:.2f}, vis: {left_knee.visibility:.2f}), "
                      f"Ankle: ({left_ankle.x:.2f}, {left_ankle.y:.2f}, vis: {left_ankle.visibility:.2f})")

            # Draw bounding box and action label
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"ID {person_id}: {action} ({confidence:.2f})", 
                       (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Display frame
    cv2.imshow('Pose Detection', frame)

    # Quit on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
pose.close()