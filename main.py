import cv2
import datetime
import os
import time
import threading
import math
import winsound
import numpy as np
from ultralytics import YOLO

# --- PHASE 9: THREADED CAMERA CLASS WITH RESOLUTION BOOSTER ---
class CameraStream:
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src)
        
        # BOOSTER: Request maximum capture resolution from hardware for tiny assets
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        
        (self.grabbed, self.frame) = self.stream.read()
        self.stopped = False

    def start(self):
        threading.Thread(target=self.update, args=(), daemon=True).start()
        return self

    def update(self):
        while True:
            if self.stopped: return
            (self.grabbed, self.frame) = self.stream.read()

    def read(self):
        return self.frame

    def stop(self):
        self.stopped = True
        self.stream.release()

# --- 1. INITIALIZATION ---
model = YOLO('yolov8s.pt') 
if not os.path.exists("evidence"):
    os.makedirs("evidence")

vs = CameraStream(src=0).start()
time.sleep(2.0) 

# --- 2. INTERACTIVE ZONE SELECTION (PHASE 8) ---
drawing = False 
ix, iy = -1, -1
door_coords = [0, 0, 0, 0] 

def draw_zone(event, x, y, flags, param):
    global ix, iy, drawing, door_coords
    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            img_copy = param.copy()
            cv2.rectangle(img_copy, (ix, iy), (x, y), (0, 255, 255), 2)
            cv2.imshow("SETUP: DRAW DOOR ZONE", img_copy)
    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        door_coords = [min(ix, x), min(iy, y), max(ix, x), max(iy, y)]
        cv2.rectangle(param, (ix, iy), (x, y), (0, 255, 255), 2)
        cv2.imshow("SETUP: DRAW DOOR ZONE", param)

setup_frame = vs.read()
cv2.namedWindow("SETUP: DRAW DOOR ZONE")
cv2.setMouseCallback("SETUP: DRAW DOOR ZONE", draw_zone, setup_frame)

print("\n[STEP 1] Draw Door Zone. [STEP 2] Press any key to start.")
while True:
    cv2.imshow("SETUP: DRAW DOOR ZONE", setup_frame)
    if cv2.waitKey(1) & 0xFF != 255: break
cv2.destroyWindow("SETUP: DRAW DOOR ZONE")

# --- 3. CONFIGURATION & LOGGING ---
LOG_FILE = "lab_event_log.csv"
COOLDOWN_SECONDS = 5  
alert_history = {} 
pos_history = {} 
VELOCITY_THRESHOLD = 12 

target_assets = [
    'laptop', 'cell phone', 'bottle', 'backpack', 'suitcase', 
    'cup', 'glass', 'wine glass', 'handbag', 'person', 'chair'
]
session_stats = {} 
start_time = datetime.datetime.now()

# For Motion Fallback
prev_door_gray = None

# --- FULL-SCREEN WINDOW SETUP ---
WINDOW_NAME = "AI Lab Security & Monitoring System"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL) 
cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

print("\nSystem running in full-screen mode with upper-left dashboard active...")

# --- 4. MAIN MONITORING LOOP ---
while True:
    frame = vs.read()
    if frame is None: continue

    # High sensitivity confidence floor to detect background chairs/people/phones
    results = model.track(frame, persist=True, conf=0.12, tracker="botsort.yaml", verbose=False)

    # Reset asset counters for the current frame loop
    current_person_count = 0
    current_chair_count = 0

    # Count objects across the ENTIRE frame before rendering text overlays
    for r in results:
        if r.boxes.cls is not None:
            classes = r.boxes.cls.int().cpu().tolist()
            for cls_idx in classes:
                label = model.names[cls_idx]
                if label == 'person':
                    current_person_count += 1
                elif label == 'chair':
                    current_chair_count += 1

    # UI Overlay Setup (Top Banner Height increased to accommodate stack layout safely)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], 85), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
    
    # Left Stack Dashboard Display
    cv2.putText(frame, "LAB STATUS: ACTIVE", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # UPDATED: Placed counts directly underneath status on the top-left corner
    counter_text = f"PEOPLE COUNTER: {current_person_count}  |  CHAIR COUNTER: {current_chair_count}"
    cv2.putText(frame, counter_text, (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    # Alerts remaining cleanly on the right sector
    cv2.putText(frame, f"ALERTS: {len(alert_history)}", (frame.shape[1]-200, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Draw Restricted Zone Base Outline (Yellow)
    cv2.rectangle(frame, (door_coords[0], door_coords[1]), (door_coords[2], door_coords[3]), (0, 255, 255), 2)
    cv2.putText(frame, "RESTRICTED DOOR", (door_coords[0], door_coords[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

    ai_triggered = False

    # --- 5. AI DETECTION & ANALYSIS ---
    for r in results:
        if r.boxes.id is not None:
            ids = r.boxes.id.int().cpu().tolist()
            for box, obj_id in zip(r.boxes, ids):
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                label = model.names[int(box.cls[0])]
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2 

                # Velocity Analysis
                velocity = 0
                if obj_id in pos_history:
                    last_cx, last_cy = pos_history[obj_id]
                    velocity = math.sqrt((cx - last_cx)**2 + (cy - last_cy)**2)
                pos_history[obj_id] = (cx, cy)

                is_in_door = (door_coords[0] < cx < door_coords[2] and door_coords[1] < cy < door_coords[3])

                if label in target_assets and is_in_door:
                    ai_triggered = True
                    if velocity > VELOCITY_THRESHOLD:
                        color = (0, 0, 255) # RED
                        status_text = f"CRITICAL: {label.upper()} EXITING!"
                        winsound.Beep(1000, 100) 
                        if int(time.time() * 2) % 2 == 0:
                            cv2.rectangle(frame, (0, 0), (frame.shape[1], 85), (0, 0, 255), -1)
                            cv2.putText(frame, "CRITICAL BREACH DETECTED", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)
                    else:
                        color = (0, 165, 255) # ORANGE
                        status_text = f"WARNING: {label} AT DOOR"
                    
                    # Logging
                    current_time = time.time()
                    if obj_id not in alert_history or (current_time - alert_history[obj_id]) > COOLDOWN_SECONDS:
                        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
                        with open(LOG_FILE, "a") as f:
                            f.write(f"{timestamp}, ID:{obj_id}, {label}, Velocity:{velocity:.1f}\n")
                        cv2.imwrite(f"evidence/ID_{obj_id}_{timestamp}.jpg", frame)
                        session_stats[label] = session_stats.get(label, 0) + 1
                        alert_history[obj_id] = current_time
                else:
                    color = (0, 255, 0) # GREEN
                    status_text = f"{label} #{obj_id}"

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, status_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    # --- 6. SHAPE AND CONTOUR DETECTION FALLBACK (IF AI MISSES OBJECTS) ---
    if door_coords[2] > door_coords[0] and door_coords[3] > door_coords[1]:
        door_roi = frame[door_coords[1]:door_coords[3], door_coords[0]:door_coords[2]]
        gray_door = cv2.cvtColor(door_roi, cv2.COLOR_BGR2GRAY)
        gray_door = cv2.GaussianBlur(gray_door, (21, 21), 0)

        if prev_door_gray is not None and not ai_triggered:
            frame_delta = cv2.absdiff(prev_door_gray, gray_door)
            thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
            contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                if cv2.contourArea(contour) < 150:
                    continue
                
                (cx_box, cy_box, w_box, h_box) = cv2.boundingRect(contour)
                aspect_ratio = float(w_box) / h_box
                is_phone_shape = (0.3 < aspect_ratio < 0.8) or (1.2 < aspect_ratio < 2.5)
                
                if is_phone_shape:
                    cv2.rectangle(frame, (door_coords[0], door_coords[1]), (door_coords[2], door_coords[3]), (0, 0, 255), 3)
                    winsound.Beep(1200, 150)
                    if int(time.time() * 2) % 2 == 0:
                        cv2.rectangle(frame, (0, 0), (frame.shape[1], 85), (0, 0, 255), -1)
                        cv2.putText(frame, "ASSET PATTERN MISMATCH AT EXIT", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3)

        prev_door_gray = gray_door

    # Display full-screen monitor window
    cv2.imshow(WINDOW_NAME, frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

# --- 7. FINAL CLEANUP ---
vs.stop()
cv2.destroyAllWindows()