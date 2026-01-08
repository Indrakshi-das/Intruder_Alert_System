<<<<<<< HEAD
Multiple People Pose and Face Detection with Intruder Alert System

This project is a real-time detection system that uses a webcam to detect and track multiple people, classify their actions (standing or sitting), detect faces, and identify unauthorized individuals (intruders) in a restricted area. It leverages YOLOv8 for person detection and tracking, MediaPipe Pose for keypoint-based action classification, and MediaPipe Face Detection for face detection. The intruder alert system marks individuals as "Intruder" if their face is not detected and they enter a predefined restricted area. The system is designed to handle people at varying distances and is implemented in Python for local execution in VS Code. Additionally, dlib can be used for enhanced face detection or future face recognition capabilities.

Features:





1.Multiple People Detection:





Detects and tracks multiple people using YOLOv8 with unique tracking IDs.



2.Pose Detection:





Uses MediaPipe Pose to extract keypoints (e.g., shoulder, hip, knee, ankle) for each person.



3.Classifies actions:





Standing: When lower body (knees, ankles) is visible and hip is in the lower half of the frame (y > 0.5).



Sitting: When lower body is mostly invisible (e.g., hidden by a table) or hip is in the upper half (y < 0.4).



4.Face Detection:





Uses MediaPipe Face Detection to identify faces within each person's bounding box.



Displays face bounding boxes with confidence scores.



Optional: Use dlib for advanced face detection or face recognition (see dlib installation steps below).



5.Intruder Alert System:





Defines a restricted area (middle 50% of the frame) for monitoring.



Marks a person as "Intruder" if their face is not detected and they enter the restricted area.



Displays "Intruder" or "Authorized" labels on the video feed.



6.Distance Handling:





Adjusts visibility thresholds based on bounding box size to handle people farther away.



Real-Time Visualization:





Shows bounding boxes, pose landmarks, face boxes, action labels, and intruder status on the live webcam feed.



7.Debugging:





Prints detailed info (person ID, action, pose/face confidence, bounding box height, keypoint coordinates, and visibility) to the console.

8.Prerequisites





Hardware:





A webcam connected to your local machine.



Optional: NVIDIA GPU with CUDA and cuDNN for faster YOLOv8 processing.



9.Software:





Python 3.8 or higher.



VS Code or any Python-compatible IDE.



For dlib: CMake, Boost, and other dependencies (see dlib installation steps below).



10.Dependencies:





Install required Python packages:

pip install opencv-python mediapipe ultralytics numpy

Setup Instructions





11.Clone the Repository (if using Git):

git clone <repository-url>
cd <repository-folder>



12.Install Core Dependencies: Run the following command to install required packages:

pip install opencv-python mediapipe ultralytics numpy



Install dlib (Optional): dlib is recommended for advanced face detection or future face recognition. Follow these platform-specific steps:

dlib Installation Steps

Windows (if):





Install CMake:





Download and install CMake from cmake.org.



Add CMake to your system PATH (e.g., C:\Program Files\CMake\bin).



Install Visual Studio:





Install Visual Studio Community (2019 or later) with the "Desktop development with C++" workload.



Install Python Dependencies:

pip install numpy



Install dlib:





Run:

pip install dlib



If compilation fails, try installing a precompiled wheel:

pip install dlib --verbose



Alternatively, download a precompiled wheel from PyPI matching your Python version and architecture (e.g., dlib-19.24.2-cp39-cp39-win_amd64.whl):

pip install dlib-19.24.2-cp39-cp39-win_amd64.whl

macOS





Install Homebrew (if not installed):

/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"



Install Dependencies:

brew install cmake libpng



Install dlib:

pip install dlib

Linux (Ubuntu/Debian)





Install Dependencies:

sudo apt-get update
sudo apt-get install build-essential cmake libopenblas-dev liblapack-dev libx11-dev libgtk-3-dev



Install dlib:

pip install dlib

Troubleshooting dlib Installation





Errors during compilation: Ensure CMake and C++ compiler are installed.



Memory issues: Increase swap space or use a precompiled wheel.



Python version mismatch: Verify your Python version (python --version) matches the dlib wheel.



Test dlib installation:

python -c "import dlib; print(dlib.__version__)"



Verify Webcam: Ensure your webcam is working:

python -c "import cv2; cap = cv2.VideoCapture(0); print(cap.isOpened())"

Output should be True. If False, try cv2.VideoCapture(1) or check webcam connection.



Download YOLOv8 Model: The script automatically downloads the yolov8n.pt model when run for the first time. Ensure an active internet connection.

Usage





Open in VS Code:





Open the pose_face_intruder_detection.py file in VS Code.



Run the Script:





In the terminal, navigate to the project folder and run:

python pose_face_intruder_detection.py



The webcam feed will start, showing:





Bounding boxes around detected people (green for authorized, red for intruders).



Pose landmarks for each person.



Face bounding boxes (yellow) with confidence scores.



Action labels (e.g., "Standing", "Sitting").



Intruder status (e.g., "Intruder" or "Authorized").



A blue rectangle indicating the restricted area (middle 50% of the frame).



14.Testing:





Standing: Stand with legs visible to detect "Standing".



Sitting: Sit with lower body hidden (e.g., under a table) to detect "Sitting".



Face Detection: Ensure face is visible for "Authorized" status. Cover face or turn away in the restricted area to trigger "Intruder".



Multiple People: Multiple people can be detected and tracked simultaneously.



Restricted Area: Enter the blue rectangle to test intruder detection.



15.Debugging:





Check console output for each person's details:





Person ID, action, pose confidence, face detection status, face confidence, intruder status, and bounding box height.



Keypoint coordinates and visibility (shoulder, hip, knee, ankle).



Example output:

Person 1: Action: Standing, Pose Confidence: 0.80, Face Detected: True, Face Confidence: 0.85, Intruder Status: Authorized, Bbox Height: 0.60
Keypoints - Shoulder: (0.45, 0.20, vis: 0.95), Hip: (0.50, 0.55, vis: 0.90), Knee: (0.52, 0.75, vis: 0.85), Ankle: (0.53, 0.95, vis: 0.82)
Person 2: Action: Sitting, Pose Confidence: 0.75, Face Detected: False, Face Confidence: 0.00, Intruder Status: Intruder, Bbox Height: 0.30
Keypoints - Shoulder: (0.65, 0.15, vis: 0.90), Hip: (0.70, 0.35, vis: 0.40), Knee: (0.72, 0.50, vis: 0.20), Ankle: (0.73, 0.65, vis: 0.10)



Stop the Script:





Press q in the webcam window to exit.

Action and Intruder Classification Logic





Pose Classification:





Standing:





Lower body keypoints (knees, ankles) have visibility > 0.6 (or 0.4 for farther people).



Hip y-coordinate is in the lower half of the frame (y > 0.5).



Sitting:





Lower body keypoints have low visibility (< 0.6 or 0.4 for farther people).



Hip is in the upper half of the frame (y < 0.4) or invisible, with shoulder visible.



Intruder Detection:





A restricted area is defined as the middle 50% of the frame (adjustable in code).



A person is marked as "Intruder" if:





Their bounding box center is inside the restricted area.



Their face is not detected (simplified approach for unauthorized detection).



If face is detected, person is marked as "Authorized".



Distance Handling:





Smaller bounding boxes (indicating farther people) use a lower visibility threshold (0.4) for pose detection.

Troubleshooting





Webcam Not Opening:





Check webcam connection or try a different index (cv2.VideoCapture(1)).



Ensure no other application is using the webcam.



Incorrect Action Detection:





Review console output for keypoint visibility and coordinates.



Adjust visibility thresholds (e.g., vis_threshold = 0.6 to 0.7) or y-coordinate thresholds (e.g., left_hip.y > 0.5 to 0.6) in the classify_action function.



Incorrect Intruder Detection:





Check if bounding box center is correctly calculated (bbox_center).



Adjust restricted area coordinates in restricted_area dictionary if needed.



If face detection fails, ensure good lighting and face visibility.



dlib Installation Issues:





Ensure CMake and C++ compiler are installed.



Check Python version compatibility with dlib wheel.



Increase swap space for compilation on low-memory systems.



Use precompiled wheels for Windows to avoid compilation errors.



Slow Performance:





Use a lighter YOLO model (yolov8n.pt) or resize frames:

frame = cv2.resize(frame, (640, 480))



Enable GPU if available (install CUDA/cuDNN).



Poor Detection for Far People:





Use a higher-resolution webcam.



Lower the visibility threshold further (e.g., vis_threshold = 0.3).



Camera Angle:





Position webcam at chest or desk height with a wide-angle view.



Avoid top-down angles for better keypoint and face detection.



Lighting:





Ensure bright, even lighting to improve detection accuracy.

Future Improvements





IP Camera Support:





For 24/7 office monitoring, use an RTSP-enabled IP camera:

cap = cv2.VideoCapture("rtsp://[camera-ip]/stream")



Face Recognition with dlib:





Use dlib's face recognition model to compare detected faces against a pre-registered dataset:

pip install face_recognition



Example:

import face_recognition
known_face_encodings = [...]  # Load pre-registered face encodings



Custom Actions:





Add actions like typing or walking by collecting keypoint data and training a classifier:

from sklearn.ensemble import RandomForestClassifier



Save keypoints to CSV for training:

import pandas as pd
data = {'shoulder_y': left_shoulder.y, 'hip_y': left_hip.y, ...}
pd.DataFrame([data]).to_csv('keypoints.csv', mode='a')



Robust Tracking:





Integrate DeepSORT for improved tracking in crowded scenes.



Performance Optimization:





Use a more powerful machine or cloud server for faster processing.



Experiment with yolov8s.pt for better accuracy if yolov8n.pt is insufficient.



Advanced Intruder Alerts:





Add email or sound alerts for intruders:

import smtplib
# Code for email alerts



Store intruder events in a log file or database.

License
=======
# Intruder_Alert_System
The Intruder Alert System shows users as Allowed if authorized along with their names. New or unauthorized users are marked Intruder and trigger a warning, letting the admin quickly identify and block unauthorized access.
>>>>>>> c0489331f3de8e55fa420acfda7fa1e5a9d35d9e
