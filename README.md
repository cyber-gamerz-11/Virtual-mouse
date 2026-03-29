Virtual Mouse Using Hand Tracking
Overview

This project implements a vision-based virtual mouse that allows users to control the system cursor using hand gestures. It uses a webcam to detect hand landmarks in real time and maps finger movements to mouse actions.

The system supports cursor movement and click/drag operations through simple gestures.

Features
Cursor control using index finger position
Click and drag using thumb–index pinch gesture
Real-time hand landmark detection
Smooth cursor movement
Frame rate display for performance monitoring
Tech Stack
Python
OpenCV
MediaPipe (Hand Landmarker)
NumPy
PyAutoGUI
Project Structure
main.py                  # Main application logic
HandTrackingModule.py    # Hand detection and tracking
hand_landmarker.task     # MediaPipe model file (required)
Setup
Install dependencies
pip install opencv-python mediapipe numpy pyautogui
Download model file

Download the MediaPipe hand landmark model from:

https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

Place it in the root directory of the project.

Usage

Run the application:

python main.py
Controls
Index finger up → Move cursor
Thumb and index finger close → Press/hold left mouse button
Release pinch → Release mouse button
Implementation Notes
Hand landmarks are detected using MediaPipe’s Hand Landmarker API.
Cursor movement is mapped from camera coordinates to screen resolution using interpolation.
A smoothing factor is applied to reduce jitter in cursor motion.
Pinch distance between thumb and index finger is used to simulate mouse button events.
Limitations
Requires consistent lighting for reliable detection
Performance depends on camera quality and system capability
Currently supports only basic mouse interactions
Future Work
Right-click and scrolling gestures
Multi-hand support
Gesture customization
License

For educational and experimental use.