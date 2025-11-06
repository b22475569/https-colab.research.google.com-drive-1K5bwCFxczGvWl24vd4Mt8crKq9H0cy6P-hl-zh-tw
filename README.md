# https-colab.research.google.com-drive-1K5bwCFxczGvWl24vd4Mt8crKq9H0cy6P-hl-zh-tw
-October-Car-Topics-Pretestpy.ipynb
# Pedestrian Special Behavior Prediction System
# Detects tricky events: running, stepping back, sudden direction changes

import cv2
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import time
import warnings
warnings.filterwarnings('ignore')

# Install required packages for Colab
"""
!pip install opencv-python-headless
!pip install ultralytics
!pip install torch torchvision
"""
frame_height, frame_width = 480, 640
num_frames = 50

class PedestrianSpecialBehaviorPredictor:

    def __init__(self, history_length=10, speed_threshold=50, direction_threshold=45):
        predictor = PedestrianSpecialBehaviorPredictor()
        """
        Initialize the pedestrian special behavior predictor

        Args:
            history_length: Number of frames to keep in history
            speed_threshold: Speed threshold for detecting running (pixels/frame)
            direction_threshold: Angle threshold for detecting direction changes (degrees)
        """
        self.history_length = history_length
        self.speed_threshold = speed_threshold
        self.direction_threshold = direction_threshold

        # Initialize trackers
        self.pedestrian_tracks = {}
        self.next_id = 0

        # Initialize YOLO model for person detection
        try:
            from ultralytics import YOLO
            self.model = YOLO('yolov8n.pt')
            self.use_yolo = True
        except:
            print("YOLO not available, using OpenCV cascade classifier")
            self.use_yolo = False
            self.body_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_fullbody.xml')

        # Background subtractor for motion detection
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(detectShadows=True)

    def detect_pedestrians(self, frame):
        """Detect pedestrians in the frame"""
        detections = []

        if self.use_yolo:
            # Use YOLO for person detection
            results = self.model(frame, classes=[0], verbose=False)  # Class 0 is 'person'
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = box.conf[0].cpu().numpy()
                        if conf > 0.5:  # Confidence threshold
                            detections.append({
                                'bbox': [int(x1), int(y1), int(x2-x1), int(y2-y1)],
                                'center': [int((x1+x2)/2), int((y1+y2)/2)],
                                'confidence': conf
                            })
        else:
            # Fallback to OpenCV cascade classifier
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            bodies = self.body_cascade.detectMultiScale(gray, 1.1, 3)
            for (x, y, w, h) in bodies:
                detections.append({
                    'bbox': [x, y, w, h],
                    'center': [x + w//2, y + h//2],
                    'confidence': 0.8
                })

        return detections

    def update_tracks(self, detections):
        """Update pedestrian tracks with new detections"""
        # Simple tracking based on distance
        for detection in detections:
            center = detection['center']
            matched = False

            # Try to match with existing tracks
            for track_id, track in self.pedestrian_tracks.items():
                if len(track['positions']) > 0:
                    last_pos = track['positions'][-1]
                    distance = np.sqrt((center[0] - last_pos[0])**2 + (center[1] - last_pos[1])**2)

                    if distance < 100:  # Matching threshold
                        track['positions'].append(center)
                        track['timestamps'].append(time.time())
                        track['bbox'] = detection['bbox']

                        # Keep only recent history
                        if len(track['positions']) > self.history_length:
                            track['positions'].pop(0)
                            track['timestamps'].pop(0)

                        matched = True
                        break

            # Create new track if no match found
            if not matched:
                self.pedestrian_tracks[self.next_id] = {
                    'positions': [center],
                    'timestamps': [time.time()],
                    'bbox': detection['bbox'],
                    'behaviors': []
                }
                self.next_id += 1

    def calculate_speed(self, positions, timestamps):
        """Calculate speed from position history"""
        if len(positions) < 2:
            return 0

        # Calculate average speed over recent frames
        recent_positions = positions[-5:]  # Last 5 positions
        recent_timestamps = timestamps[-5:]

        if len(recent_positions) < 2:
            return 0

        total_distance = 0
        total_time = 0

        for i in range(1, len(recent_positions)):
            dx = recent_positions[i][0] - recent_positions[i-1][0]
            dy = recent_positions[i][1] - recent_positions[i-1][1]
            distance = np.sqrt(dx**2 + dy**2)
            time_diff = recent_timestamps[i] - recent_timestamps[i-1]

            if time_diff > 0:
                total_distance += distance
                total_time += time_diff

        if total_time > 0:
            return total_distance / total_time
        return 0

    def calculate_direction_change(self, positions):
        """Calculate direction change from position history"""
        if len(positions) < 3:
            return 0

        # Calculate vectors for last two movements
        p1, p2, p3 = positions[-3], positions[-2], positions[-1]

        # Vector from p1 to p2
        v1 = np.array([p2[0] - p1[0], p2[1] - p1[1]])
        # Vector from p2 to p3
        v2 = np.array([p3[0] - p2[0], p3[1] - p2[1]])

        # Calculate angle between vectors
        if np.linalg.norm(v1) > 0 and np.linalg.norm(v2) > 0:
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_angle = np.clip(cos_angle, -1, 1)
            angle = np.arccos(cos_angle) * 180 / np.pi
            return angle
        return 0

    def detect_stepping_back(self, positions):
        """Detect if pedestrian is stepping back"""
        if len(positions) < 4:
            return False

        # Check if recent movement is in opposite direction to previous movement
        recent_positions = positions[-4:]

        # Calculate overall direction
        overall_dx = recent_positions[-1][0] - recent_positions[0][0]
        overall_dy = recent_positions[-1][1] - recent_positions[0][1]

        # Calculate recent direction (last 2 points)
        recent_dx = recent_positions[-1][0] - recent_positions[-2][0]
        recent_dy = recent_positions[-1][1] - recent_positions[-2][1]

        # Check if recent movement is opposite to overall direction
        dot_product = overall_dx * recent_dx + overall_dy * recent_dy

        return dot_product < -20  # Threshold for stepping back

    def predict_behavior(self, track_id):
        """Predict pedestrian behavior based on track history"""
        if track_id not in self.pedestrian_tracks:
            return []

        track = self.pedestrian_tracks[track_id]
        positions = track['positions']
        timestamps = track['timestamps']

        behaviors = []

        # Calculate current speed
        speed = self.calculate_speed(positions, timestamps)

        # Detect running
        if speed > self.speed_threshold:
            behaviors.append(('RUNNING', speed))

        # Detect direction changes
        direction_change = self.calculate_direction_change(positions)
        if direction_change > self.direction_threshold:
            behaviors.append(('DIRECTION_CHANGE', direction_change))

        # Detect stepping back
        if self.detect_stepping_back(positions):
            behaviors.append(('STEPPING_BACK', 1.0))

        # Detect sudden stop
        if len(positions) > 3:
            recent_speeds = []
            for i in range(max(0, len(positions)-3), len(positions)):
                if i > 0:
                    dx = positions[i][0] - positions[i-1][0]
                    dy = positions[i][1] - positions[i-1][1]
                    dt = timestamps[i] - timestamps[i-1]
                    if dt > 0:
                        recent_speeds.append(np.sqrt(dx**2 + dy**2) / dt)

            if len(recent_speeds) > 1:
                speed_change = max(recent_speeds) - min(recent_speeds)
                if speed_change > 30:  # Sudden speed change
                    behaviors.append(('SUDDEN_STOP', speed_change))

        # Update track behaviors
        track['behaviors'] = behaviors

        return behaviors

    def process_frame(self, frame):
        """Process a single frame and return annotated frame with predictions"""
        # Detect pedestrians
        detections = self.detect_pedestrians(frame)

        # Update tracks
        self.update_tracks(detections)

        # Predict behaviors and annotate frame
        annotated_frame = frame.copy()

        for track_id, track in self.pedestrian_tracks.items():
            if len(track['positions']) > 0:
                # Predict behavior
                behaviors = self.predict_behavior(track_id)

                # Draw bounding box
                bbox = track['bbox']
                cv2.rectangle(annotated_frame, (bbox[0], bbox[1]),
                            (bbox[0] + bbox[2], bbox[1] + bbox[3]), (0, 255, 0), 2)

                # Draw track history
                positions = track['positions']
                for i in range(1, len(positions)):
                    cv2.line(annotated_frame, tuple(positions[i-1]),
                           tuple(positions[i]), (255, 0, 0), 2)

                # Draw current position
                current_pos = positions[-1]
                cv2.circle(annotated_frame, tuple(current_pos), 5, (0, 0, 255), -1)

                # Annotate behaviors
                y_offset = bbox[1] - 10
                for behavior, value in behaviors:
                    color = (0, 0, 255) if behavior in ['RUNNING', 'STEPPING_BACK'] else (0, 255, 255)
                    text = f"{behavior}: {value:.1f}"
                    cv2.putText(annotated_frame, text, (bbox[0], y_offset),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    y_offset -= 20

                # Add track ID
                cv2.putText(annotated_frame, f"ID: {track_id}",
                          (bbox[0], bbox[1] + bbox[3] + 20),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        return annotated_frame

    def process_video(self, video_path, output_path=None, display=True):
        """Process video file and detect pedestrian behaviors"""
        cap = cv2.VideoCapture(video_path)

        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            fps = int(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Process frame
            annotated_frame = self.process_frame(frame)

            # Display or save
            if display:
                plt.figure(figsize=(12, 8))
                plt.imshow(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))
                plt.title(f"Frame {frame_count} - Pedestrian Behavior Detection")
                plt.axis('off')
                plt.show()

            if output_path:
                out.write(annotated_frame)

            frame_count += 1

            # Process every 5th frame for speed (adjust as needed)
            if frame_count % 5 == 0:
                continue

        cap.release()
        if output_path:
            out.release()

        print(f"Processed {frame_count} frames")
        return self.pedestrian_tracks

# Example usage and testing
def test_with_webcam():
    """Test with webcam input"""
    predictor = PedestrianBehaviorPredictor()

    # For Colab, you might need to use uploaded video files instead
    cap = cv2.VideoCapture(0)  # Use webcam

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        annotated_frame = predictor.process_frame(frame)

        # Display frame
        cv2.imshow('Pedestrian Behavior Prediction', annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

def test_with_video_file(video_path):
    """Test with video file"""
    predictor = PedestrianBehaviorPredictor(
        history_length=15,
        speed_threshold=40,
        direction_threshold=30
    )

    tracks = predictor.process_video(video_path, display=True)

    # Print summary of detected behaviors
    print("\n=== BEHAVIOR SUMMARY ===")
    for track_id, track in tracks.items():
        print(f"\nTrack {track_id}:")
        if track['behaviors']:
            for behavior, value in track['behaviors']:
                print(f"  - {behavior}: {value:.2f}")
        else:
            print("  - No tricky behaviors detected")

# Example of how to use in Colab
"""
# Upload a video file to Colab
from google.colab import files
uploaded = files.upload()
video_path = list(uploaded.keys())[0]

# Initialize predictor
predictor = PedestrianBehaviorPredictor()

# Process video
tracks = predictor.process_video(video_path, display=True)

# Or test with sample video
# test_with_video_file('sample_pedestrian_video.mp4')
"""

print("Pedestrian Behavior Prediction System Ready!")
print("Key Features:")
print("- Detects running pedestrians")
print("- Identifies stepping back behavior")
print("- Tracks sudden direction changes")
print("- Monitors sudden stops")
print("- Real-time processing capability")
print("\nTo use: Create predictor instance and call process_video() or process_frame()")

import ipywidgets as widgets
from IPython.display import display, clear_output
import random

# Simulated pedestrian behavior tracker
simulated_tracks = {
    1: {'behaviors': [('RUNNING', 55.2)]},
    2: {'behaviors': [('STEPPING_BACK', 1.0), ('SUDDEN_STOP', 45.1)]},
    3: {'behaviors': []},
    4: {'behaviors': [('DIRECTION_CHANGE', 50.5)]},
    5: {'behaviors': [('RUNNING', 75.8), ('STEPPING_BACK', 1.0)]}
}

# Define the risk scoring function (simulated)
def review_pedestrian_risks(distance_cm):
    print(f"\n🚨 Reviewing risks at {distance_cm} cm...\n")
    for track_id, track in simulated_tracks.items():
        risky_behaviors = []
        for behavior, value in track.get('behaviors', []):
            if behavior in ['RUNNING', 'STEPPING_BACK', 'SUDDEN_STOP']:
                risky_behaviors.append(f"{behavior} ({value:.1f})")

        if risky_behaviors:
            print(f"⚠️  Track {track_id}: {', '.join(risky_behaviors)}")
        else:
            print(f"✔️  Track {track_id}: Safe behavior")

# Widget for distance selection
distance_selector = widgets.Dropdown(
    options=[100, 200, 1000],
    value=100,
    description='Select Distance (cm):',
    style={'description_width': 'initial'}
)

# Button to trigger the check
run_button = widgets.Button(description="Check Pedestrian Behavior")
output_area = widgets.Output()

def on_check_clicked(b):
    with output_area:
        clear_output()
        review_pedestrian_risks(distance_selector.value)

run_button.on_click(on_check_clicked)

# Display the widget UI
display(distance_selector, run_button, output_area)
