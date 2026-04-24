from __future__ import annotations  
import cv2
import time
import threading
from fastapi import FastAPI, HTTPException

from typing import List, Optional
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.responses import HTMLResponse
from fastapi.responses import StreamingResponse

# --- YOUR MODULES ---
from vision import DroneVision
from serialcoms import SerialCom
from state_manager import MissionManager


# --- CONFIGURATION & STATES ---
STATE_NAMES = ["IDLE", "TAKEOFF", "HOVER", "NAVIGATE", "LAND", "DESCEND", "SEARCH"]
TIMEOUT_DURATION = 1.0 

app = FastAPI(title="UAV Ground Control Station")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins (files, localhosts, etc.)
    allow_credentials=True,
    allow_methods=["*"],  # Allows POST, GET, etc.
    allow_headers=["*"],  # Allows Content-Type, etc.
)


# --- INITIALIZE OBJECTS ---
ser = SerialCom()
mission = MissionManager()
vision = DroneVision()

# --- CREATE IMAGE FILE OF THE BOARD (CALIBRATION ONLY) ---
vision.save_board_image("my_drone_board.png")

# --- SHARED STATE FOR WEB UI ---
shared_telemetry = {
    "state_name": "IDLE",
    "z": 0.0,
    "current_target_id": 0,
    "is_completed": True
}
data_lock = threading.Lock()

# --- STREAMING VIDEO FEED SETUP ---
latest_frame = None
frame_lock = threading.Lock()

def generate_frames():
    global latest_frame
    while True:
        # We don't call cap.read() here!
        with frame_lock:
            if latest_frame is None:
                continue
            # We just take the frame the mission loop already grabbed
            ret, buffer = cv2.imencode('.jpg', latest_frame)
        
        if ret:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


# --- THE DRONE ENGINE ---
def drone_loop():
    global shared_telemetry
    global latest_frame
    cap = cv2.VideoCapture(0)
    last_seen_time = time.time()

    print("[SYSTEM] Drone Engine Active.")

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.1)
            continue

        # 1. READ SENSORS
        prox_z, _ = ser.receive_telemetry()
        print(f"Proximity Z: {prox_z}")
        target = mission.target_id
        
        # 2. VISION PROCESSING
        found, cam_x, cam_y, cam_z, rvec, tvec = vision.get_location(frame, target_id=target)
        print(f"Board Visible: {found}")
        # 2.5 UPDATE LATEST FRAME FOR STREAMING (optional)
        with frame_lock:
            latest_frame = frame.copy()

        # 3. MISSION LOGIC (THREAD-SAFE)
        with data_lock:
            # Update State Manager
            new_state, tx, ty, tz = mission.update(cam_x, cam_y, cam_z, prox_z, found)
            current_state = new_state

            # 4. UPDATE TELEMETRY FOR WEB UI
            shared_telemetry["state_name"] = STATE_NAMES[current_state] if current_state < len(STATE_NAMES) else "UNKNOWN"
            shared_telemetry["z"] = cam_z if found else prox_z
            shared_telemetry["current_target_id"] = target
            shared_telemetry["is_completed"] = mission.mission_finished
            shared_telemetry["current_cmd"] = mission.get_current_command_type()
        
        # 5. ACT: SEND TO ESP32
        ser.send_state(current_state, tx, ty, tz)

        # 6. LOCAL OpenCV FEED (only for debugging)
        cv2.putText(frame, f"STATE: {shared_telemetry['state_name']}", (10, 40), 1, 2, (0, 255, 0), 2)
        cv2.putText(frame, f"TARGET ID: {target}", (10, 70), 1, 1, (255, 255, 0), 1)
        cv2.imshow("PiCam Feed", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# Start the Engine Thread
threading.Thread(target=drone_loop, daemon=True).start()

# --- FASTAPI ENDPOINTS ---
class CommandItem(BaseModel):
    type: str
    id: Optional[int] = None 

@app.get("/")
async def serve_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        html_content = f.read()
    return HTMLResponse(content=html_content, status_code=200)


@app.get("/status")
async def get_status():
    with data_lock:
        return shared_telemetry



@app.post("/execute")
async def receive_mission(commands: List[CommandItem]):
    try:
        formatted = []
        for c in commands:
            cmd_dict = {"type": c.type}
            if c.id is not None:
                cmd_dict["id"] = c.id
            formatted.append(cmd_dict)
        
        with data_lock:
            mission.add_commands(formatted)
            print(f"[API] Mission Uploaded: {formatted}")
        
        return {"status": "success"}
    except Exception as e:
        print(f"CRASH ERROR: {e}") 
        return JSONResponse(status_code=500, content={"detail": str(e)})


@app.get('/video_feed')
def video_feed():
    return StreamingResponse(generate_frames(), media_type='multipart/x-mixed-replace; boundary=frame')



if __name__ == "__main__":
    import uvicorn
    # Accessible via http://[Pi-IP-Address]:8000
    uvicorn.run(app, host="0.0.0.0", port=8000)