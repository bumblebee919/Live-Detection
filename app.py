import flask
from flask import Flask, render_template, request, jsonify, url_for, redirect, Response
from flask_socketio import SocketIO
import base64
import cv2
import numpy as np
import face_recognition
import db # Import your db.py
import io
import os
import sqlite3 # Import for handling BLOBs
import datetime # For attendance timeout
from threading import Lock, Thread
import requests # For downloading the model
from scipy.spatial import distance as dist # For Eye Aspect Ratio
import queue # Import the queue library
import csv # --- NEW: Added for CSV export

# --- CRITICAL FIX: Added the missing YOLO import ---
from ultralytics import YOLO

# --- NEW: Advanced Mediapipe Task Imports ---
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.framework.formats import landmark_pb2

# --- App Setup ---
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-very-secret-key'
# Make sure the instance folder exists for the SQLite DB
try:
    os.makedirs(app.instance_path)
except OSError:
    pass
socketio = SocketIO(app, max_http_buffer_size=10e6, async_mode='threading')

# Initialize the database
db.init_app(app)


# --- NEW: Function to download the AI model ---
def download_model(url, file_name):
    """Downloads a file from a URL if it doesn't exist."""
    if not os.path.exists(file_name):
        print(f"Downloading {file_name}... This may take a moment.")
        try:
            r = requests.get(url, allow_redirects=True)
            r.raise_for_status()
            with open(file_name, 'wb') as f:
                f.write(r.content)
            print("Download complete.")
        except Exception as e:
            print(f"FATAL: Could not download model {file_name}. Error: {e}")
            print(f"Please download it manually from {url} and place it in the same directory.")
            exit()
# --- End of new function ---


# --- Load Models (Global) ---
print("Loading AI models... This may take a moment.")

# ---
# --- MODIFIED: Reverted to standard .pt models (Removed TensorRT)
# ---
# 1. Load YOLOv9
try:
    yolo_model = YOLO('yolov9c.pt') # Use the newest "compact" model
except Exception as e:
    print(f"--- FAILED TO LOAD YOLO MODEL ---")
    print(f"Error: {e}")
    print("Switching back to yolov8m.pt. Please check your internet connection or 'ultralytics' library.")
    yolo_model = YOLO('yolov8m.pt')
# ---
# --- END OF YOLO LOADER
# ---


# 2. --- MODIFIED: Load BOTH Pose and Face models ---
POSE_MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task'
POSE_MODEL_PATH = 'pose_landmarker_lite.task'
download_model(POSE_MODEL_URL, POSE_MODEL_PATH) 

FACE_MODEL_URL = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task'
FACE_MODEL_PATH = 'face_landmarker.task'
download_model(FACE_MODEL_URL, FACE_MODEL_PATH)

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker 
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions 
VisionRunningMode = mp.tasks.vision.RunningMode

# --- MODIFIED: Create options for BOTH models ---
pose_options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=POSE_MODEL_PATH),
    running_mode=VisionRunningMode.IMAGE,
    num_poses=5, # <-- THIS IS THE "SETUP" FOR 5 PEOPLE
    min_pose_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
pose_landmarker = PoseLandmarker.create_from_options(pose_options)

face_options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=FACE_MODEL_PATH),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=5, # <-- THIS IS THE "SETUP" FOR 5 FACES
    output_face_blendshapes=False, 
    output_facial_transformation_matrixes=False,
)
face_landmarker = FaceLandmarker.create_from_options(face_options)
print("AI models loaded successfully.")
# --- End of new setup ---


# --- Global In-Memory Face Cache ---
known_face_encodings = []
known_face_names = []
known_face_ids = [] # <-- IMPORTANT: To link names to DB IDs
faces_loaded = False 

# --- Global Attendance Cache ---
last_attendance_time = {} # Dict to store {student_name: last_seen_time}
ATTENDANCE_TIMEOUT_SECONDS = 300 # 5 minutes

# ---
# --- FIX: Reverted to the original COOLDOWN system to fix one-time alerts ---
# ---
last_alert_time = {} # Dict to store {alert_type: last_alert_time}
ALERT_COOLDOWN_SECONDS = 10 # 10 seconds

# ---
# --- NEW: Professional "Confirmation Counting" System ---
# ---
global_person_states = {} # Stores counts: {'Faizan': {'id_count': 0, 'sleep_count': 0, 'phone_count': 0}}
person_states_lock = Lock()
CONFIRMATION_THRESHOLD = 5 # Needs 5 consecutive checks to confirm

# --- NEW: Global cache for the final per-person status ---
global_last_person_statuses = []
global_status_lock = Lock()

# ---
# --- NEW: Global variable to control monitoring mode ---
# ---
MONITORING_MODE_ENABLED = False
monitoring_lock = Lock()
# --- END NEW ---

# --- NEW: A queue to hold frames for the slow, heavy analysis thread ---
analysis_queue = queue.Queue(maxsize=1) 

# --- FIX: Threading Locks for Global Caches ---
face_cache_lock = Lock()
attendance_cache_lock = Lock()
alert_cache_lock = Lock() # --- MODIFIED: Renamed lock ---
yolo_lock = Lock()
# --- End of FIX ---

# ---
# --- NEW: WEBHOOK FUNCTION (for live data to Zapier/Uncanny/NotificationX)
# ---
def send_to_webhook(student_name, reg_no, timestamp_dt):
    """Sends attendance data to an external service like Zapier or WordPress."""
    
    # ---
    # --- !!! IMPORTANT !!! ---
    # --- Replace this with your own URL from Zapier or your WordPress plugin ---
    # ---
    WEBHOOK_URL = "https://hooks.zapier.com/hooks/catch/123456/abcdef/" 

    payload = {
        "student_name": student_name,
        "reg_no": reg_no,
        "timestamp": timestamp_dt.isoformat() # "2025-11-04T10:30:00"
    }

    try:
        # Send the data as JSON, with a 3-second timeout
        requests.post(WEBHOOK_URL, json=payload, timeout=3)
        print(f"✅ Successfully sent webhook for {student_name}")
    except Exception as e:
        print(f"⚠️ FAILED to send webhook for {student_name}: {e}")
# ---
# --- END OF WEBHOOK FUNCTION
# ---


def load_known_faces():
    """Load all student faces (ID, name, encoding) from the database into the global cache."""
    global known_face_encodings, known_face_names, known_face_ids, faces_loaded
    
    with face_cache_lock:
        print("Attempting to load known faces from database...")
        database = db.get_db()
        try:
            students = database.execute('SELECT id, name, face_encoding FROM student').fetchall()
            
            known_face_encodings = []
            known_face_names = []
            known_face_ids = []
            
            for student in students:
                known_face_ids.append(student['id'])
                known_face_names.append(student['name'])
                known_face_encodings.append(np.frombuffer(student['face_encoding'], dtype=np.float64))
            
            faces_loaded = True
            print(f"✅ Successfully loaded {len(known_face_names)} known faces.")
        
        except sqlite3.OperationalError as e:
            print(f"⚠️ Database not ready or no 'student' table found ({e}). Skipping face load.")
        except Exception as e:
            print(f"❌ An error occurred loading faces: {e}")

def mark_student_attendance(student_id, student_name):
    """Marks attendance in the DB, respecting the 5-minute timeout."""
    global last_attendance_time
    
    current_time = datetime.datetime.now()
    
    with attendance_cache_lock:
        if student_name in last_attendance_time:
            time_since_last_mark = (current_time - last_attendance_time[student_name]).total_seconds()
            if time_since_last_mark < ATTENDANCE_TIMEOUT_SECONDS:
                return False # Not marked, too recent

    try:
        # Use flask.g to get the database connection in a thread-safe way
        with app.app_context():
            database = db.get_db()
            database.execute(
                'INSERT INTO attendance_log (student_id, timestamp) VALUES (?, ?)',
                (student_id, current_time)
            )
            database.commit()
        
        with attendance_cache_lock:
            last_attendance_time[student_name] = current_time
            
        print(f"✅ Marked attendance for {student_name}")
        
        # ---
        # --- NEW: Send the webhook ---
        # ---
        try:
            # We need the reg_no to send it, so let's quickly fetch it
            with app.app_context():
                database = db.get_db()
                student_data = database.execute('SELECT reg_no FROM student WHERE id = ?', (student_id,)).fetchone()
            
            if student_data:
                # We start a new thread so it doesn't slow down the app
                Thread(target=send_to_webhook, args=(student_name, student_data['reg_no'], current_time), daemon=True).start()
        except Exception as e:
            print(f"Error starting webhook thread: {e}")
            
        return True # --- FIX: Return True on success ---
        
    except Exception as e:
        print(f"❌ Error marking attendance for {student_name}: {e}")
        return False

# ---
# --- FIX: Reverted to the original COOLDOWN function ---
# ---
def check_alert_cooldown(alert_type):
    """Checks if an alert type is on cooldown. Returns True if alert can be sent."""
    global last_alert_time
    current_time = datetime.datetime.now()
    
    with alert_cache_lock:
        if alert_type in last_alert_time:
            time_since_last_alert = (current_time - last_alert_time[alert_type]).total_seconds()
            if time_since_last_alert < ALERT_COOLDOWN_SECONDS:
                return False # On cooldown
        
        # Not on cooldown, or first time. Update time and allow alert.
        last_alert_time[alert_type] = current_time
        return True
# --- END of reverted function ---

# --- NEW: Eye Aspect Ratio (EAR) calculation ---
def calculate_ear(eye_landmarks):
    """
    Calculates the Eye Aspect Ratio (EAR) for a single eye.
    Takes a list of 6 (x, y) coordinates for the eye landmarks.
    """
    try:
        v1 = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
        v2 = dist.euclidean(eye_landmarks[2], eye_landmarks[4])
        h = dist.euclidean(eye_landmarks[0], eye_landmarks[3])
        if h == 0:
            return 0.3 # A default open-eye value
        ear = (v1 + v2) / (2.0 * h)
        return ear
    except:
        return 0.3 # Default open

# ---
# --- NEW: Simplified and More Accurate Eye-Only Check ---
# ---
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 380, 373]
# --- We increased the threshold slightly to make it more sensitive ---
EAR_THRESHOLD = 0.22 # Was 0.20

def are_eyes_closed(person_face_mesh):
    """
    Analyzes a *single person's* face mesh for closed eyes.
    Returns True if eyes are closed, False otherwise.
    """
    try:
        # 1. Check if eyes are closed
        left_eye_pts = [(person_face_mesh[i].x, person_face_mesh[i].y) for i in LEFT_EYE_INDICES]
        right_eye_pts = [(person_face_mesh[i].x, person_face_mesh[i].y) for i in RIGHT_EYE_INDICES]
        
        left_ear = calculate_ear(left_eye_pts)
        right_ear = calculate_ear(right_eye_pts)
        avg_ear = (left_ear + right_ear) / 2.0
        
        if avg_ear < EAR_THRESHOLD:
            return True # Eyes are closed

    except Exception as e:
        # This can fail if the face mesh is incomplete
        # print(f"Error in eye detection: {e}")
        pass
        
    return False # Eyes are open
# ---
# --- END OF NEW FUNCTION
# ---# --- NEW: Helper function to get chest Bounding Box from pose ---
def get_chest_roi(landmarks, frame_shape):
    """
    Gets a bounding box for the chest area from pose landmarks.
    Returns (x1, y1, x2, y2) in pixel coordinates.
    """
    h, w, _ = frame_shape
    
    # 11 = Left Shoulder, 12 = Right Shoulder
    left_shoulder = landmarks[11]
    right_shoulder = landmarks[12]
    
    # Convert normalized (0.0-1.0) coords to pixel (x,y) coords
    ls_xy = (int(left_shoulder.x * w), int(left_shoulder.y * h))
    rs_xy = (int(right_shoulder.x * w), int(right_shoulder.y * h))

    # Define the "chest" region of interest (ROI)
    # --- MODIFIED: Made the box taller to catch more of the lanyard
    roi_top = int((ls_xy[1] + rs_xy[1]) / 2) - int(h * 0.1) # Start 10% *above* shoulders
    roi_bottom = roi_top + int(h * 0.4) # 40% of frame height below shoulders
    roi_left = min(ls_xy[0], rs_xy[0]) - int(w * 0.05) # Add 5% padding
    roi_right = max(ls_xy[0], rs_xy[0]) + int(w * 0.05)
    
    # Clamp to frame boundaries
    roi_top = max(0, roi_top)
    roi_bottom = min(h - 1, roi_bottom)
    roi_left = max(0, roi_left)
    roi_right = min(w - 1, roi_right)
    
    return [roi_left, roi_top, roi_right, roi_bottom]

# --- NEW: Intersection over Union (IoU) calculation ---
def get_iou(boxA, boxB):
    """
    Calculates the Intersection over Union (IoU) of two bounding boxes.
    Boxes are [x1, y1, x2, y2]
    """
    # determine the (x, y)-coordinates of the intersection rectangle
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    # compute the area of intersection rectangle
    interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)

    # compute the area of both the prediction and ground-truth
    boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
    boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)
    
    # handle division by zero
    denom = float(boxAArea + boxBArea - interArea)
    if denom == 0:
        return 0.0
        
    iou = interArea / denom
    return iou

# --- NEW: Helper to get head box from pose ---
def get_head_box_from_pose(pose_landmarks, frame_shape):
    """Gets a rough bounding box for the head from pose landmarks."""
    h, w, _ = frame_shape
    # 0=nose, 7=left_ear, 8=right_ear
    nose = pose_landmarks[0]
    l_ear = pose_landmarks[7]
    r_ear = pose_landmarks[8]
    
    x_min = int(min(nose.x, l_ear.x, r_ear.x) * w) - 20
    x_max = int(max(nose.x, l_ear.x, r_ear.x) * w) + 20
    y_min = int(min(nose.y, l_ear.y, r_ear.y) * h) - 40
    y_max = int(max(nose.y, l_ear.y, r_ear.y) * h) + 20
    
    return [max(0, x_min), max(0, y_min), min(w-1, x_max), min(h-1, y_max)]


# ---
# --- NEW: LANYARD (COLOR) DETECTION FUNCTION ---
# ---
def check_lanyard_present(rgb_frame, chest_box):
    """Checks for a red lanyard in the chest ROI using color thresholding."""
    try:
        # 1. Convert RGB frame (from face_rec) back to BGR (for OpenCV)
        bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)

        # 2. Crop the image to *just* the chest box (for speed)
        h, w, _ = bgr_frame.shape
        x1 = max(0, chest_box[0])
        y1 = max(0, chest_box[1])
        x2 = min(w, chest_box[2])
        y2 = min(h, chest_box[3])
        
        if y1 >= y2 or x1 >= x2:
            return False # Invalid chest box
            
        chest_roi = bgr_frame[y1:y2, x1:x2]
        
        if chest_roi.size == 0:
            return False # Empty crop

        # 3. Convert to HSV
        hsv_roi = cv2.cvtColor(chest_roi, cv2.COLOR_BGR2HSV)

        # 4. Define red color ranges (using OpenCV's H range of 0-180)
        # These values are tuned for the "red" of a lanyard
        lower_red1 = np.array([0, 120, 70])
        upper_red1 = np.array([10, 255, 255])
        mask1 = cv2.inRange(hsv_roi, lower_red1, upper_red1)
        
        lower_red2 = np.array([170, 120, 70])
        upper_red2 = np.array([180, 255, 255])
        mask2 = cv2.inRange(hsv_roi, lower_red2, upper_red2)

        # 5. Combine masks
        red_mask = cv2.add(mask1, mask2)
        
        # 6. Clean up the mask (optional but good)
        # Erode/Dilate to remove small specks of red "noise"
        kernel = np.ones((3,3), np.uint8)
        red_mask = cv2.erode(red_mask, kernel, iterations=1)
        red_mask = cv2.dilate(red_mask, kernel, iterations=1)

        # 7. Check for red pixels
        red_pixel_count = cv2.countNonZero(red_mask)

        # 8. Set threshold
        # This value may need tuning. 100 pixels is a good start.
        LANYARD_PIXEL_THRESHOLD = 100 
        
        return red_pixel_count > LANYARD_PIXEL_THRESHOLD

    except Exception as e:
        # This can fail if the chest_box is out of bounds, etc.
        # print(f"Error in lanyard detection: {e}")
        return False
# ---
# --- END OF NEW LANYARD FUNCTION
# ---


# ---
# --- NEW: BACKGROUND "SLOW" THREAD FUNCTION ---
# ---
def run_analysis_thread():
    """
    This function runs in a separate background thread.
    It processes frames from the queue as fast as it can.
    """
    global global_last_person_statuses, global_person_states
    
    with app.app_context(): # Create a database context for this thread
        db.get_db() # Initialize DB for this thread
        
        while True:
            # 1. Get the latest frame from the "fast thread"
            try:
                # --- MODIFIED: Get 'is_monitoring' flag from queue ---
                (rgb_small_frame, mp_image, phone_boxes, pose_detection_result, 
                 face_mesh_detection_result, frame_shape, is_monitoring) = analysis_queue.get(timeout=1)
            except queue.Empty:
                continue # If queue is empty, just wait for new data

            # 2. Get local face cache
            with face_cache_lock:
                if not faces_loaded:
                    continue # Skip if faces aren't loaded yet
                local_known_encodings = list(known_face_encodings)
                local_known_names = list(known_face_names)
                local_known_ids = list(known_face_ids)

            # 3. --- RUN ALL THE SLOW "PER-PERSON" LOGIC ---
            
            people_in_frame = []
            
            # ---
            # --- LAG FIX: Switched from "cnn" to "hog" for speed ---
            # ---
            face_locations = face_recognition.face_locations(rgb_small_frame, model="hog") 
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
            
            # ---
            # --- MODIFIED: Removed id_card_face_boxes logic ---
            # ---
            real_face_data = []
            for i, face_loc in enumerate(face_locations):
                (top, right, bottom, left) = face_loc
                face_width = right - left
                box = [left, top, right, bottom]
                if face_width > 80: # Rule: > 80px wide is a "real person"
                    real_face_data.append( (face_encodings[i], face_loc, box) )
            # --- End of modification ---

            # --- E: Build the Person Objects (Priority 1: Attendance) ---
            # --- This section ALWAYS runs ---
            for (face_encoding, face_loc, face_box) in real_face_data:
                person = {'name': 'Unknown', 'face_box': face_box, 'pose': None, 'face_mesh': None}
                
                matches = face_recognition.compare_faces(local_known_encodings, face_encoding, tolerance=0.48)
                if True in matches:
                    face_distances = face_recognition.face_distance(local_known_encodings, face_encoding)
                    best_match_index = np.argmin(face_distances)
                    if matches[best_match_index] and face_distances[best_match_index] < 0.48:
                        person['name'] = local_known_names[best_match_index]
                        student_id = local_known_ids[best_match_index]
                        if mark_student_attendance(student_id, person['name']):
                            
                            if check_alert_cooldown(f"attended_{person['name']}"):
                                print(f"--- ALERT: ✅ Attendance: {person['name']} ---")
                                socketio.emit('show_alert', {'type': 'success', 'message': f"✅ Attendance: {person['name']}"})
                people_in_frame.append(person)

            # --- F: Associate secondary models (Pose, Eyes) to each Person ---
            # --- Pose association is ALWAYS needed to link face_box to pose ---
            if pose_detection_result.pose_landmarks:
                for pose_landmarks in pose_detection_result.pose_landmarks:
                    pose_head_box = get_head_box_from_pose(pose_landmarks, frame_shape) # <-- FIX: Use frame_shape
                    best_match_person = None
                    best_iou = 0.3
                    for person in people_in_frame:
                        if person['pose'] is not None: continue
                        iou = get_iou(person['face_box'], pose_head_box)
                        if iou > best_iou:
                            best_iou = iou
                            best_match_person = person
                    if best_match_person:
                        best_match_person['pose'] = pose_landmarks

            # --- Face Mesh association ONLY happens if monitoring is on ---
            if is_monitoring and face_mesh_detection_result and face_mesh_detection_result.face_landmarks:
                for face_mesh in face_mesh_detection_result.face_landmarks:
                    h, w, _ = frame_shape # <-- FIX: Get h, w from frame_shape
                    xs = [lm.x * w for lm in face_mesh]
                    ys = [lm.y * h for lm in face_mesh]
                    mesh_box = [min(xs), min(ys), max(xs), max(ys)]
                    best_match_person = None
                    best_iou = 0.5
                    for person in people_in_frame:
                        if person['face_mesh'] is not None: continue
                        iou = get_iou(person['face_box'], mesh_box)
                        if iou > best_iou:
                            best_iou = iou
                            best_match_person = person
                    if best_match_person:
                        best_match_person['face_mesh'] = face_mesh

            # ---
            # --- NEW: "4-Count Confirmation" Logic with Mode-Switch
            # ---
            final_statuses = []
            with person_states_lock:
                # --- NEW: Keep track of which students are *seen* in this frame ---
                seen_students = set()
                
                for person in people_in_frame:
                    name = person['name']
                    seen_students.add(name)
                    
                    # ---
                    # --- UPDATED: Add confirmation flags to new states
                    # ---
                    if name not in global_person_states:
                        global_person_states[name] = {
                            'id_count': 0, 'sleep_count': 0, 'phone_count': 0,
                            'id_confirmed_missing': False, # <-- NEW
                            'sleep_confirmed': False,      # <-- NEW
                            'phone_confirmed': False       # <-- NEW
                        }
                    state = global_person_states[name]

                    # ---
                    # --- NEW LOGIC SPLIT: Check if monitoring is on
                    # ---
                    if is_monitoring:
                        
                        # ---
                        # --- PRIORITY 1: Lanyard (Color) logic
                        # ---
                        id_status = 'Validating...'
                        chest_box = None # --- NEW: Define chest_box here for later use
                        
                        if person['pose']:
                            # Get the chest box from the pose
                            chest_box = get_chest_roi(person['pose'], frame_shape)
                            
                            # --- Call the color detection function ---
                            is_worn = check_lanyard_present(rgb_small_frame, chest_box)
                            
                            if is_worn:
                                state['id_count'] = min(state['id_count'] + 1, CONFIRMATION_THRESHOLD)
                                # --- If they were confirmed missing, reset the flag ---
                                if state['id_confirmed_missing']:
                                    print(f"--- ✅ INFO: {name} put their Lanyard back on. ---")
                                    state['id_confirmed_missing'] = False
                            
                            # --- Only count down if NOT confirmed ---
                            elif not state['id_confirmed_missing']: 
                                state['id_count'] = max(state['id_count'] - 1, -CONFIRMATION_THRESHOLD)
                        
                        # --- Handle the ID status and alerts ---
                        if state['id_count'] >= CONFIRMATION_THRESHOLD:
                            id_status = '✅ Worn'
                        
                        elif state['id_confirmed_missing']: # <-- Check if already confirmed
                            id_status = '❌ CONFIRMED Missing'

                        elif state['id_count'] <= -CONFIRMATION_THRESHOLD:
                            id_status = '❌ CONFIRMED Missing'
                            state['id_confirmed_missing'] = True # <-- Set the lock
                            
                            print(f"--- 🔴 FINAL ALERT: 💳 {name} is NOT wearing a Lanyard! (Confirmed) ---")
                            socketio.emit('show_alert', {'type': 'error', 'message': f"❌ {name}: Lanyard Missing (Confirmed)!"})
                        

                        # ---
                        # --- NEW PRIORITY LOGIC: Only check sleep/phone if ID is WORN
                        # ---
                        if state['id_count'] >= CONFIRMATION_THRESHOLD:

                            # --- Priority 3: Sleeping ---
                            sleep_status = 'Awake'
                            
                            if person['face_mesh']:
                                is_eyes_closed = are_eyes_closed(person['face_mesh'])
                                
                                if is_eyes_closed:
                                    if not state['sleep_confirmed']:
                                        state['sleep_count'] = min(state['sleep_count'] + 1, CONFIRMATION_THRESHOLD)
                                else:
                                    # --- STABLE COUNTER FIX ---
                                    state['sleep_count'] = max(state['sleep_count'] - 1, 0) 
                                    if state['sleep_confirmed']:
                                        print(f"--- ✅ INFO: {name} woke up. ---")
                                        state['sleep_confirmed'] = False
                            
                            # --- Handle sleep status and alerts ---
                            if state['sleep_confirmed']:
                                sleep_status = '😴 CONFIRMED Sleeping'
                            elif state['sleep_count'] >= CONFIRMATION_THRESHOLD:
                                sleep_status = '😴 CONFIRMED Sleeping'
                                state['sleep_confirmed'] = True # <-- Set the lock
                                print(f"--- 🔴 FINAL ALERT: 😴 {name} is sleeping! (Confirmed) ---")
                                socketio.emit('show_alert', {'type': 'error', 'message': f"😴 {name} is sleeping! (Confirmed)!"})


                            # --- Priority 4: Mobile Phone ---
                            phone_status = 'No Phone'
                            if person['pose']:
                                # --- Use chest_box from ID check ---
                                if chest_box is None:
                                    chest_box = get_chest_roi(person['pose'], frame_shape)
                                
                                has_phone = any(get_iou(chest_box, phone_box) > 0.1 for phone_box in phone_boxes)

                                if has_phone:
                                    if not state['phone_confirmed']:
                                        state['phone_count'] = min(state['phone_count'] + 1, CONFIRMATION_THRESHOLD)
                                else:
                                    # --- STABLE COUNTER FIX ---
                                    state['phone_count'] = max(state['phone_count'] - 1, 0)
                                    if state['phone_confirmed']:
                                        print(f"--- ✅ INFO: {name} put their phone away. ---")
                                        state['phone_confirmed'] = False
                            
                            # --- Handle phone status and alerts ---
                            if state['phone_confirmed']:
                                phone_status = '📱 CONFIRMED Phone'
                            elif state['phone_count'] >= CONFIRMATION_THRESHOLD:
                                phone_status = '📱 CONFIRMED Phone'
                                state['phone_confirmed'] = True # <-- Set the lock
                                print(f"--- 🔴 FINAL ALERT: 📱 {name} has a phone! (Confirmed) ---")
                                socketio.emit('show_alert', {'type': 'error', 'message': f"📱 {name} has a phone! (Confirmed)!"})
                        
                        else:
                            # --- NEW: ID is not confirmed, so we don't check for sleep/phone.
                            sleep_status = 'N/A (Checking ID)'
                            phone_status = 'N/A (Checking ID)'
                            
                            # Reset sleep/phone counters
                            state['sleep_count'] = 0
                            state['phone_count'] = 0
                            state['sleep_confirmed'] = False
                            state['phone_confirmed'] = False
                        # ---
                        # --- END OF NEW PRIORITY LOGIC
                        # ---


                        # --- I: Create final simplified status list ---
                        final_statuses.append({
                            "name": name,
                            "id_card": id_status,
                            "sleeping": sleep_status,
                            "phone": phone_status
                        })

                    else:
                        # --- Monitoring is OFF. Only send Attendance data ---
                        # Reset counts so they don't carry over
                        state['id_count'] = 0
                        state['sleep_count'] = 0
                        state['phone_count'] = 0
                        
                        # --- NEW: Also reset confirmation flags ---
                        state['id_confirmed_missing'] = False
                        state['sleep_confirmed'] = False
                        state['phone_confirmed'] = False

                        final_statuses.append({
                            "name": name,
                            "id_card": "Monitoring Off",
                            "sleeping": "Monitoring Off",
                            "phone": "Monitoring Off"
                        })
                
                # --- NEW: Clear state for people who have left the frame ---
                all_known_states = list(global_person_states.keys())
                for name in all_known_states:
                    if name not in seen_students:
                        del global_person_states[name]
            
            # 4. Update the global cache
            with global_status_lock:
                global_last_person_statuses = final_statuses

            # ---
            # --- FIX: Only the "Slow Thread" sends the response ---
            # ---
            socketio.emit('response', final_statuses)
# ---
# --- END OF BACKGROUND "SLOW" THREAD
# ---

# --- Main App Routes ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/mark_attendance')
def mark_attendance_page():
    return render_template('mark_attendance.html')

@app.route('/add_student')
def add_student_page():
    return render_template('add_student.html')

# ---
# --- NEW: UPDATED ATTENDANCE RECORD ROUTE (FOR DATE GROUPING)
# ---
@app.route('/attendance_record')
def attendance_record_page():
    database = db.get_db()
    
    # --- NEW SQL QUERY ---
    # This query groups by both the student and the date,
    # and selects the EARLIEST time they were seen on that day.
    query = """
    SELECT
        s.name, s.reg_no, s.class, s.section,
        MIN(l.timestamp) as first_seen,
        DATE(l.timestamp) as attendance_date
    FROM attendance_log l
    JOIN student s ON l.student_id = s.id
    GROUP BY
        s.id, attendance_date
    ORDER BY
        attendance_date DESC, first_seen ASC
    """
    raw_records = database.execute(query).fetchall()
    
    processed_records = []
    for record in raw_records:
        new_record = dict(record) 
        try:
            # Parse the full timestamp string
            dt_object = datetime.datetime.fromisoformat(new_record['first_seen'])
            new_record['first_seen_time'] = dt_object.strftime('%I:%M %p') # Format as 09:30 AM
        except Exception:
            new_record['first_seen_time'] = "N/A"
            
        try:
            # Parse the date string for display
            date_obj = datetime.date.fromisoformat(new_record['attendance_date'])
            new_record['attendance_date_formatted'] = date_obj.strftime('%A, %B %d, %Y') # Format as "Tuesday, November 04, 2025"
        except Exception:
             new_record['attendance_date_formatted'] = new_record['attendance_date']

        processed_records.append(new_record)
        
    return render_template('attendance_record.html', records=processed_records)
# ---
# --- END OF UPDATED ROUTE
# ---

@app.route('/manage_students')
def manage_students_page():
    database = db.get_db()
    students = database.execute(
        'SELECT id, name, reg_no FROM student ORDER BY name'
    ).fetchall()
    student_list = [dict(s) for s in students]
    return render_template('manage_students.html', students=student_list)


@app.route('/delete_student/<int:student_id>', methods=['POST'])
def delete_student(student_id):
    database = db.get_db()
    try:
        database.execute('DELETE FROM attendance_log WHERE student_id = ?', (student_id,))
        database.execute('DELETE FROM student WHERE id = ?', (student_id,))
        database.commit()
        print(f"Student {student_id} deleted. Reloading face cache...")
        load_known_faces()
        return jsonify({"status": "success", "message": "Student and all associated logs deleted."}), 200
    except Exception as e:
        print(f"❌ Error deleting student {student_id}: {e}")
        return jsonify({"status": "error", "message": "An internal server error occurred."}), 500

@app.route('/clear_attendance_logs', methods=['POST'])
def clear_attendance_logs():
    database = db.get_db()
    try:
        database.execute('DELETE FROM attendance_log')
        database.commit()
        global last_attendance_time
        with attendance_cache_lock:
            last_attendance_time = {}
        print("✅ All attendance logs cleared.")
        return jsonify({"status": "success", "message": "All attendance logs have been cleared."}), 200
    except Exception as e:
        print(f"❌ Error clearing logs: {e}")
        return jsonify({"status": "error", "message": "An internal server error occurred."}), 500

# --- API for Adding a Student ---
@app.route('/add_student_capture', methods=['POST'])
def add_student_capture():
    if not request.is_json:
        return jsonify({"status": "error", "message": "Invalid request: Must be JSON."}), 400
        
    data = request.json
    name = data.get('name')
    reg_no = data.get('reg_no')
    class_name = data.get('class')
    sec = data.get('sec')
    image_data_urls = data.get('images')

    if not all([name, reg_no, image_data_urls]):
        return jsonify({"status": "error", "message": "Missing name, registration number, or images."}), 400

    if not isinstance(image_data_urls, list) or len(image_data_urls) == 0:
        return jsonify({"status": "error", "message": "Image data must be a non-empty list."}), 400

    encodings_list = []
    print(f"Processing {len(image_data_urls)} images for new student {name}...")
    try:
        for image_data_url in image_data_urls:
            try:
                img_data = base64.b64decode(image_data_url.split(',')[1])
                frame = cv2.imdecode(np.frombuffer(img_data, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is None:
                    continue
            except Exception:
                continue

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_locations = face_recognition.face_locations(rgb_frame)
            
            if len(face_locations) == 1:
                top, right, bottom, left = face_locations[0]
                face_height = bottom - top
                if face_height < 100: # 100px minimum height
                    print(f"Skipping capture for {name}: Face too small ({face_height}px). Tell user to move closer.")
                    continue

                face_encoding = face_recognition.face_encodings(rgb_frame, face_locations)[0]
                encodings_list.append(face_encoding)

        if not encodings_list:
            return jsonify({"status": "error", "message": "No clear, single, or large-enough face detected in any captures. Please move closer to the camera and ensure good lighting."}), 400
        
        print(f"Found {len(encodings_list)} valid faces. Averaging encodings...")
        avg_encoding = np.mean(encodings_list, axis=0)
        encoding_blob = avg_encoding.tobytes()

        database = db.get_db()
        database.execute(
            'INSERT INTO student (name, reg_no, class, section, face_encoding) VALUES (?, ?, ?, ?, ?)',
            (name, reg_no, class_name, sec, encoding_blob)
        )
        database.commit()
        print("New student added. Reloading face cache...")
        load_known_faces()
        return jsonify({"status": "success", "message": f"Student {name} added with {len(encodings_list)} valid captures."}), 201

    except sqlite3.IntegrityError:
        return jsonify({"status": "error", "message": "A student with this name or registration number already exists."}), 400
    except Exception as e:
        print(f"❌ Error in /add_student_capture: {e}")
        return jsonify({"status": "error", "message": "An internal server error occurred."}), 500

# ---
# --- NEW: CSV EXPORT ROUTE
# ---
@app.route('/export_csv')
def export_csv():
    """Exports the attendance log to a CSV file."""
    database = db.get_db()
    
    # Use the same query from the attendance_record page
    query = """
    SELECT
        DATE(l.timestamp) as attendance_date,
        MIN(l.timestamp) as first_seen,
        s.name, s.reg_no, s.class, s.section
    FROM attendance_log l
    JOIN student s ON l.student_id = s.id
    GROUP BY
        s.id, attendance_date
    ORDER BY
        attendance_date DESC, first_seen ASC
    """
    records = database.execute(query).fetchall()

    def generate():
        # Use a string buffer to build the CSV in memory
        output = io.StringIO()
        writer = csv.writer(output)
        
        # Write the header row
        writer.writerow(['Date', 'First Seen Time', 'Name', 'Reg. No', 'Class', 'Section'])
        
        # Write the data rows
        for record in records:
            # Format the time
            try:
                dt_object = datetime.datetime.fromisoformat(record['first_seen'])
                first_seen_time = dt_object.strftime('%I:%M %p')
            except Exception:
                first_seen_time = "N/A"
                
            writer.writerow([
                record['attendance_date'],
                first_seen_time,
                record['name'],
                record['reg_no'],
                record['class'],
                record['section']
            ])
            yield output.getvalue()
            output.seek(0)
            output.truncate(0)

    # Return the CSV as a file download
    headers = {
        'Content-Disposition': 'attachment; filename=attendance_records.csv',
        'Content-Type': 'text/csv'
    }
    return Response(generate(), headers=headers)
# ---
# --- END OF CSV EXPORT ROUTE
# ---


# --- Socket.IO Real-time Events ---
@socketio.on('connect')
def handle_connect():
    global faces_loaded, global_last_person_statuses
    with face_cache_lock:
        is_loaded = faces_loaded
        
    if not is_loaded:
        with app.app_context(): 
            load_known_faces()
            
    # --- FIX: Reset global state on new connection ---
    with global_status_lock:
        global_last_person_statuses = []
    with person_states_lock:
        global_person_states.clear()
            
    with face_cache_lock:
        num_faces = len(known_face_names)
    print('Client connected successfully')
    socketio.emit('status', {'message': f'Connected. {num_faces} faces loaded.'})

@socketio.on('disconnect')
def handle_disconnect():
    # --- FIX: Reset global state on disconnect (when user stops stream) ---
    global global_last_person_statuses, MONITORING_MODE_ENABLED
    with global_status_lock:
        global_last_person_statuses = []
    with person_states_lock:
        global_person_states.clear()
    # --- NEW: Also disable monitoring mode ---
    with monitoring_lock:
        MONITORING_MODE_ENABLED = False
    print('Client disconnected, state and monitoring cleared.')

# ---
# --- NEW: Socket handlers to control monitoring mode ---
# ---
@socketio.on('enable_monitoring')
def enable_monitoring():
    global MONITORING_MODE_ENABLED
    with monitoring_lock:
        MONITORING_MODE_ENABLED = True
    print("--- 🚀 Live Monitoring Enabled by Client ---")
    socketio.emit('show_alert', {'type': 'success', 'message': '🚀 Live Monitoring Enabled!'})

@socketio.on('disable_monitoring')
def disable_monitoring():
    global MONITORING_MODE_ENABLED
    with monitoring_lock:
        MONITORING_MODE_ENABLED = False
    print("--- ⏹ Live Monitoring Disabled by Client ---")
# --- END NEW ---


# ---
# --- THIS IS THE NEW "FAST THREAD" ---
# ---
@socketio.on('image')
def handle_image(data_image):
    """
    This is the new "FAST THREAD".
    It only runs quick models and sends data to the slow thread.
    """
    global global_last_person_statuses
    
    # 1. Decode the image
    try:
        img_data = base64.b64decode(data_image.split(',')[1])
        frame = cv2.imdecode(np.frombuffer(img_data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return
    except Exception as e:
        # print(f"Error decoding image: {e}")
        return

    # 2. Resize frame and create MP Image
    h, w, _ = frame.shape
    new_w = 640
    ratio = new_w / w
    new_h = int(h * ratio)
    small_frame = cv2.resize(frame, (new_w, new_h))
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_small_frame) 
    frame_shape = small_frame.shape # --- NEW: Get the shape to pass to the slow thread ---

    # ---
    # --- NEW: Check monitoring state ---
    # ---
    with monitoring_lock:
        is_monitoring = MONITORING_MODE_ENABLED

    # 3. Run FAST models (YOLO, Pose, FaceMesh) EVERY frame
    phone_boxes = []
    face_mesh_detection_result = None # Default to None

    # --- Pose is ALWAYS needed to link faces to bodies ---
    pose_detection_result = pose_landmarker.detect(mp_image)
    
    # --- These models ONLY run if monitoring is on ---
    if is_monitoring:
        with yolo_lock:
            # --- Use .track() for box tracking ---
            yolo_results = yolo_model.track(small_frame, classes=[67], persist=True, verbose=False, conf=0.5)
            for box in yolo_results[0].boxes:
                if yolo_model.names[int(box.cls[0])] == 'cell phone':
                    phone_boxes.append(box.xyxy[0].cpu().numpy())
        
        face_mesh_detection_result = face_landmarker.detect(mp_image)
    
    # 4. Try to put data into the queue for the "slow thread"
    try:
        # 'block=False' means: if the queue is full, just skip this frame.
        # This prevents the fast thread from ever lagging.
        analysis_queue.put_nowait((
            rgb_small_frame, 
            mp_image, 
            phone_boxes, # Will be [] if not monitoring
            pose_detection_result, 
            face_mesh_detection_result, # Will be None if not monitoring
            frame_shape, # <-- NEW: Pass the shape
            is_monitoring # <-- NEW: Pass the state
        ))
    except queue.Full:
        pass # The slow thread is still busy, just skip this frame.

    # 5. Send the *last known good data* to the frontend
    # This makes the UI feel instant and smooth.
    with global_status_lock:
        with person_states_lock:
            # Get a set of all people the slow thread is *currently* tracking
            current_people = set(global_person_states.keys())
        
        # ---
        # --- THIS IS THE GHOST CHECKING FIX ---
        # ---
        # Filter the last known statuses to only include people who are still here
        active_statuses = [person for person in global_last_person_statuses if person['name'] in current_people]
        
        socketio.emit('response', active_statuses) # Sends clean, active data


# --- Run the App ---
if __name__ == '__main__':
    # --- NEW: Start the background analysis thread ---
    print("Starting background AI analysis thread...")
    analysis_thread = Thread(target=run_analysis_thread, daemon=True)
    analysis_thread.start()
    
    print("Starting Flask-SocketIO server...")
    # Use 'allow_unsafe_werkzeug=True' ONLY for debug mode.
    # For production, use a proper WSGI server like gunicorn or uWSGI.
    socketio.run(app, debug=True, host='0.0.0.0', port=5000, allow_unsafe_werkzeug=True)