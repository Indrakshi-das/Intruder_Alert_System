
import cv2
import face_recognition
import os
import numpy as np
import mediapipe as mp
import csv
from datetime import datetime
from collections import deque
import time
import threading
import queue
import os

# Suppress TensorFlow warnings by setting the environment variable
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Initialize MediaPipe Pose with reduced complexity
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.2, min_tracking_confidence=0.2, model_complexity=1)
mp_drawing = mp.solutions.drawing_utils

# Load known faces from dataset folder
dataset_path = 'dataset'
known_face_encodings = []
known_face_names = []

if not os.path.exists(dataset_path):
    print(f"Error: Dataset folder '{dataset_path}' does not exist. Please create it and add face images.")
    exit()

for filename in os.listdir(dataset_path):
    if filename.endswith('.jpg') or filename.endswith('.png'):
        image_path = os.path.join(dataset_path, filename)
        try:
            image = face_recognition.load_image_file(image_path)
            encodings = face_recognition.face_encodings(image)
            if len(encodings) > 0:
                known_face_encodings.append(encodings[0])
                name = os.path.splitext(filename)[0]
                known_face_names.append(name)
            else:
                print(f"No face found in {filename}")
        except Exception as e:
            print(f"Error loading {filename}: {e}")

if not known_face_encodings:
    print("Warning: No known faces loaded. Face recognition will not work. Please add valid face images to the 'dataset' folder.")
else:
    print(f"Loaded {len(known_face_encodings)} known faces.")

# Initialize webcam with error handling
camera = cv2.VideoCapture(0)
if not camera.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Set webcam frame rate to 10 FPS to reduce load
camera.set(cv2.CAP_PROP_FPS, 10)

# Check camera resolution
width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Camera resolution: {width}x{height}")
if width < 1280:
    print("Warning: Camera resolution is low. For better distant detection, use a 720p or 1080p camera.")

# Initialize CSV log files
log_file = 'office_log.csv'
debug_log_file = 'debug_pose_log.csv'
with open(log_file, 'a', newline='') as f:
    writer = csv.writer(f)
    if os.path.getsize(log_file) == 0:
        writer.writerow(['Timestamp', 'Name', 'Activity'])
with open(debug_log_file, 'a', newline='') as f:
    writer = csv.writer(f)
    if os.path.getsize(debug_log_file) == 0:
        writer.writerow(['Timestamp', 'Shoulder_Y', 'Hip_Y', 'Knee_Y', 'Face_Width', 'Movement', 'Activity', 'Note', 'Landmark_Visibility', 'Frame_Processing_Time_ms', 'Frame_Dropped'])

# Track positions over time for movement detection
hip_positions = deque(maxlen=10)
face_positions = deque(maxlen=10)
hand_positions = deque(maxlen=10)
last_position_time = datetime.now()

# Frame skipping for face detection
frame_count = 0
skip_frames = 15  # Increased to 15 to reduce load
last_face_locations = []
last_face_encodings = []

# Thread-safe queue for face detection results
face_detection_queue = queue.Queue()

def face_detection_thread(frame, model="hog"):
    """Run face detection in a separate thread."""
    try:
        face_locations = face_recognition.face_locations(frame, model=model)
        face_encodings = face_recognition.face_encodings(frame, face_locations)
        face_detection_queue.put((face_locations, face_encodings))
    except Exception as e:
        print(f"Face detection thread error: {e}")
        face_detection_queue.put(([], []))

def calculate_movement(positions):
    """Calculate the average movement between consecutive frames."""
    if len(positions) < 2:
        return 0.0
    total_movement = 0.0
    for i in range(len(positions) - 1):
        pos1, pos2 = positions[i], positions[i + 1]
        if pos1 is None or pos2 is None:
            continue
        dist = np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
        total_movement += dist
    return total_movement / max(1, len(positions) - 1)

def classify_activity(landmarks, frame_width, frame_height, face_location):
    """Classify activity based on pose landmarks, movement, and face size."""
    if not landmarks:
        return "HeadOnly", "No landmarks detected", "N/A"

    # Get key landmarks
    left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
    right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
    right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
    left_knee = landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value]
    right_knee = landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value]
    left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]
    right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value]
    left_elbow = landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value]
    right_elbow = landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value]

    # Calculate visibility
    visibility_avg = (left_shoulder.visibility + right_shoulder.visibility +
                     left_hip.visibility + right_hip.visibility +
                     left_knee.visibility + right_knee.visibility +
                     left_wrist.visibility + right_wrist.visibility +
                     left_elbow.visibility + right_elbow.visibility) / 10
    min_visibility = 0.2

    # Log visibility for debugging
    visibility_log = (f"Shoulder_L:{left_shoulder.visibility:.2f}, Shoulder_R:{right_shoulder.visibility:.2f}, "
                     f"Hip_L:{left_hip.visibility:.2f}, Hip_R:{right_hip.visibility:.2f}, "
                     f"Knee_L:{left_knee.visibility:.2f}, Knee_R:{right_knee.visibility:.2f}, "
                     f"Wrist_L:{left_wrist.visibility:.2f}, Wrist_R:{right_wrist.visibility:.2f}, "
                     f"Elbow_L:{left_elbow.visibility:.2f}, Elbow_R:{right_elbow.visibility:.2f}")

    # Calculate positions for movement tracking
    shoulder_y = (left_shoulder.y + right_shoulder.y) / 2 * frame_height if left_shoulder.visibility > min_visibility else -1
    hip_y = (left_hip.y + right_hip.y) / 2 * frame_height if left_hip.visibility > min_visibility else -1
    knee_y = (left_knee.y + right_knee.y) / 2 * frame_height if left_knee.visibility > min_visibility else -1
    hip_pos = [(left_hip.x + right_hip.x) / 2 * frame_width, hip_y] if hip_y != -1 else None
    wrist_pos = [(left_wrist.x + right_wrist.x) / 2 * frame_width, (left_wrist.y + right_wrist.y) / 2 * frame_height] if left_wrist.visibility > min_visibility else None
    elbow_pos = [(left_elbow.x + right_elbow.x) / 2 * frame_width, (left_elbow.y + right_elbow.y) / 2 * frame_height] if left_elbow.visibility > min_visibility else None

    # Face size (for Sitting detection)
    top, right, bottom, left = face_location
    face_width = (right - left)
    face_pos = [(left + right) / 2, (top + bottom) / 2]

    # Update position history
    hip_positions.append(hip_pos)
    face_positions.append(face_pos)
    hand_positions.append(wrist_pos if wrist_pos is not None else elbow_pos)

    # Calculate movement
    hip_movement = calculate_movement(hip_positions)
    face_movement = calculate_movement(face_positions)
    hand_movement = calculate_movement(hand_positions)

    # Debug info
    debug_info = [datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                  f"{shoulder_y:.2f}", f"{hip_y:.2f}", f"{knee_y:.2f}",
                  f"{face_width:.2f}", f"{hip_movement:.2f}"]

    # Rule 1: Sitting (zoomed in or hips significantly below shoulders)
    if face_width > frame_width * 0.25:
        debug_info.extend(["Sitting", "Face too large, likely zoomed in", visibility_log])
        return "Sitting", "Face too large, likely zoomed in", visibility_log, debug_info
    if hip_y > shoulder_y * 1.2 and hip_y != -1 and shoulder_y != -1:
        debug_info.extend(["Sitting", "Hips significantly below shoulders", visibility_log])
        return "Sitting", "Hips significantly below shoulders", visibility_log, debug_info

    # Check if body landmarks are visible
    if (left_shoulder.visibility < min_visibility or right_shoulder.visibility < min_visibility):
        debug_info.extend(["HeadOnly", "Shoulders not visible", visibility_log])
        return "HeadOnly", "Shoulders not visible", visibility_log, debug_info

    # Rule 2: Waving (hands or elbows above or near shoulders)
    shoulder_y_avg = (left_shoulder.y + right_shoulder.y) / 2
    wrist_above_shoulder = (left_wrist.visibility > min_visibility and left_wrist.y < shoulder_y_avg + 0.05) or \
                          (right_wrist.visibility > min_visibility and right_wrist.y < shoulder_y_avg + 0.05)
    elbow_above_shoulder = (left_elbow.visibility > min_visibility and left_elbow.y < shoulder_y_avg + 0.05) or \
                          (right_elbow.visibility > min_visibility and right_elbow.y < shoulder_y_avg + 0.05)
    if wrist_above_shoulder or elbow_above_shoulder:
        debug_info.extend(["Waving", "Hands or elbows near/above shoulders", visibility_log])
        return "Waving", "Hands or elbows near/above shoulders", visibility_log, debug_info

    # Rule 3: Pointing (one arm extended, wrist far from shoulder)
    left_arm_length = np.sqrt((left_wrist.x - left_shoulder.x)**2 + (left_wrist.y - left_shoulder.y)**2) if left_wrist.visibility > min_visibility and left_shoulder.visibility > min_visibility else 0
    right_arm_length = np.sqrt((right_wrist.x - right_shoulder.x)**2 + (right_wrist.y - right_shoulder.y)**2) if right_wrist.visibility > min_visibility and right_shoulder.visibility > min_visibility else 0
    shoulder_width = np.sqrt((left_shoulder.x - right_shoulder.x)**2 + (left_shoulder.y - right_shoulder.y)**2) if left_shoulder.visibility > min_visibility and right_shoulder.visibility > min_visibility else 1
    if (left_arm_length > shoulder_width * 1.5 or right_arm_length > shoulder_width * 1.5) and hand_movement > 5:
        debug_info.extend(["Pointing", "One arm extended with movement", visibility_log])
        return "Pointing", "One arm extended with movement", visibility_log, debug_info

    # Rule 4: Dancing (high movement in hips and hands, rhythmic pattern)
    if hip_movement > 20 and hand_movement > 20:
        debug_info.extend(["Dancing", "High movement in hips and hands", visibility_log])
        return "Dancing", "High movement in hips and hands", visibility_log, debug_info

    # Rule 5: Walking (body movement)
    if hip_movement > 15:
        debug_info.extend(["Walking", "Significant body movement", visibility_log])
        return "Walking", "Significant body movement", visibility_log, debug_info

    # Rule 6: Standing and Working (minimal hip movement, hands active, standing posture)
    if hip_movement < 5 and hand_movement > 10 and abs(hip_y - shoulder_y) < frame_height * 0.3 and hip_y != -1:
        debug_info.extend(["Standing and Working", "Minimal hip movement, active hands, standing posture", visibility_log])
        return "Standing and Working", "Minimal hip movement, active hands, standing posture", visibility_log, debug_info

    # Rule 7: Working (face static, hands moving)
    if face_movement < 7 and hand_movement > 7:
        debug_info.extend(["Working", "Face static, hands moving", visibility_log])
        return "Working", "Face static, hands moving", visibility_log, debug_info

    # Rule 8: Loitering (standing with minimal movement for extended time)
    global last_position_time
    if hip_movement < 5 and (datetime.now() - last_position_time).total_seconds() > 10 and hip_y != -1:
        debug_info.extend(["Loitering", "Minimal movement for extended time", visibility_log])
        return "Loitering", "Minimal movement for extended time", visibility_log, debug_info
    elif hip_movement < 5:
        last_position_time = datetime.now()

    # Rule 9: Standing (no movement for a shorter time)
    if hip_movement < 5 and (datetime.now() - last_position_time).total_seconds() > 5:
        debug_info.extend(["Standing", "No movement for a short time", visibility_log])
        return "Standing", "No movement for a short time", visibility_log, debug_info
    elif hip_movement < 5:
        last_position_time = datetime.now()

    # Fallback
    debug_info.extend(["Other", "No specific activity matched", visibility_log])
    return "Other", "No specific activity matched", visibility_log, debug_info

frame_drop = False  # Track if we need to drop the next frame

while True:
    # Start timing for this frame
    start_time = time.time()

    # Read frame with retry logic
    max_retries = 3
    for _ in range(max_retries):
        ret, frame = camera.read()
        if ret:
            break
        print("Warning: Failed to grab frame. Retrying...")
    if not ret:
        print("Error: Failed to grab frame after retries. Exiting.")
        break

    # Drop frame if previous frame took too long
    if frame_drop:
        print("Warning: Dropped frame due to slow processing.")
        frame_drop = False
        continue

    # Downsample frame for both face recognition and pose detection
    resize_factor = 0.5
    small_frame = cv2.resize(frame, (0, 0), fx=resize_factor, fy=resize_factor)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Face recognition with frame skipping and threading
    frame_count += 1
    if frame_count % skip_frames == 0:
        # Start face detection in a separate thread
        threading.Thread(target=face_detection_thread, args=(rgb_small_frame, "hog"), daemon=True).start()

    # Check if face detection results are available
    face_locations = last_face_locations
    face_encodings = last_face_encodings
    try:
        if not face_detection_queue.empty():
            face_locations, face_encodings = face_detection_queue.get_nowait()
            last_face_locations = face_locations
            last_face_encodings = face_encodings
            if not face_locations:
                print("Debug: No faces detected in this frame.")
    except queue.Empty:
        pass

    # Process pose detection on downsampled frame
    pose_results = pose.process(rgb_small_frame)

    # Initialize variables for logging
    current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    detected_names = []
    detected_activities = []

    # Draw pose landmarks on original frame
    if pose_results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            pose_results.pose_landmarks,  # Corrected from pose.pose_landmarks
            mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=2)
        )

        # Classify activity
        face_location = face_locations[0] if face_locations else (0, 0, 0, 0)
        scale = 1 / resize_factor
        face_location_scaled = [int(coord * scale) for coord in face_location]
        activity, note, visibility_log, debug_info = classify_activity(pose_results.pose_landmarks.landmark, frame.shape[1], frame.shape[0], face_location_scaled)
    else:
        activity, note, visibility_log = "HeadOnly", "No landmarks detected", "N/A"
        debug_info = [current_time, "-1", "-1", "-1", "0", "0", activity, note, visibility_log]

    # Process faces
    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.5)  # Reduced tolerance for HOG
        name = "Unknown"

        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        if len(face_distances) > 0:
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = known_face_names[best_match_index]
            else:
                print(f"Debug: Face detected but not recognized. Closest distance: {face_distances[best_match_index]}")
        else:
            print("Debug: No known faces to compare against.")

        # Scale back up face locations
        scale = 1 / resize_factor
        top = int(top * scale)
        right = int(right * scale)
        bottom = int(bottom * scale)
        left = int(left * scale)

        # Ensure coordinates are within frame bounds
        top = max(0, top)
        left = max(0, left)
        right = min(frame.shape[1], right)
        bottom = min(frame.shape[0], bottom)

        # Draw rectangle and name
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        text = f"{name} ({activity})"
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
        cv2.rectangle(frame, (left, top - text_size[1] - 10), (left + text_size[0], top), (0, 255, 0), -1)
        cv2.putText(frame, text, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

        # Log detection
        detected_names.append(name)
        detected_activities.append(activity)

    # Write to CSV log
    with open(log_file, 'a', newline='') as f:
        writer = csv.writer(f)
        for name, activity in zip(detected_names, detected_activities):
            writer.writerow([current_time, name, activity])

    # Log frame processing time
    frame_time_ms = (time.time() - start_time) * 1000
    frame_dropped = "Yes" if frame_drop else "No"
    debug_info.extend([f"{frame_time_ms:.2f}", frame_dropped])
    with open(debug_log_file, 'a', newline='') as f:
        csv.writer(f).writerow(debug_info)

    # If frame took too long, drop the next frame
    if frame_time_ms > 100:  # 100ms for 10 FPS
        frame_drop = True
    else:
        frame_drop = False

    cv2.imshow('Office Monitoring', frame)

    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

# Cleanup
camera.release()
pose.close()
cv2.destroyAllWindows()
