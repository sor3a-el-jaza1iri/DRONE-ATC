import cv2
import time
from vision import DroneVision
from serialcom import SerialCom
from state_manager import MissionManager

# --- STATE DEFINITIONS ---
STATE_IDLE = 0
STATE_TAKEOFF = 1
STATE_HOVER = 2
STATE_NAVIGATE = 3
STATE_LAND = 4
STATE_DESCEND = 5
STATE_SEARCH = 6

# --- SETTINGS ---
CENTER_THRESHOLD = 0.04    # 4cm
LAND_ALT_THRESHOLD = 0.20  # 20cm
TIMEOUT_DURATION = 1.0     # Seconds

#--- Initialize Serial Communication ---
ser = SerialCom()

#--- Initialize command list ---
mission = MissionManager()


# Main Loop
def main():
    vision = DroneVision()
    cap = cv2.VideoCapture(0)

    current_state = STATE_IDLE
    last_seen_time = time.time()

    while True:
        ret, frame = cap.read()
        
        if not ret: break

        # 1. Get target id , camera and altitude 
        prox_z, _ = ser.receive_telemetry()
        target = mission.target_id
        found, cam_x, cam_y, cam_z, rvec, tvec = vision.get_location(frame, target_id=target)        
        
        # 2. Update State Manager
        new_state, tx, ty, tz  = mission.update(cam_x, cam_y, cam_z, prox_z, found)
        # Use the NEW state returned by the manager for serial and UI
        current_state = new_state

        # 3. Timeout Logic 
        if found:
            last_seen_time = time.time()  # Reset timeout timer
        else:
            time_since_last_seen = time.time() - last_seen_time
            if time_since_last_seen > TIMEOUT_DURATION:
                if current_state in [STATE_NAVIGATE, STATE_LAND]:
                    print(f"TIMEOUT: {time_since_last_seen:.1f}s. Switching to HOVER.")
                    current_state = STATE_LAND

        # 4. Send Commands to ESP32
        ser.send_state(current_state, tx, ty, tz)

        # 5. UI Feedback
        state_names = ["IDLE", "TAKEOFF", "HOVER", "NAVIGATE", "LAND"]
        cv2.putText(frame, f"STATE: {state_names[current_state]}", (10, 40), 1, 2, (0, 255, 0), 2)
        cv2.putText(frame, f"X: {tx:.2f} Y: {ty:.2f} Z: {tz:.2f}", (10, 80), 1, 1, (255, 255, 255), 1)
        
        cv2.imshow("UAV Flight Controller", frame)
        cv2.waitKey(1)
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()


































    """        # Keyboard Overrides
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'): break
        elif key == ord('t'): current_state = STATE_TAKEOFF
        elif key == ord('l'): current_state = STATE_LAND"""
