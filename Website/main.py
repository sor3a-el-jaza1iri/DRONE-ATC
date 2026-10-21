"""
main.py - UAV ground control station: FastAPI server + drone loop on the Pi.

camera -> DroneVision -> MissionManager -> RCMapper -> Failsafe -> MSPLink (UART) -> Betaflight
The same loop publishes telemetry (/status) and an MJPEG stream (/video_feed).

Failsafe layers:
  1. Failsafe (failsafe.py), evaluated every loop iteration:
       OK -> HOLD (level + hover throttle) -> LAND (blind descent) -> CUT (disarm, latched)
  2. watchdog thread: drives the same Failsafe if the drone loop itself hangs
  3. Betaflight's own failsafe (configure in the CLI) if this whole process dies
"""
from __future__ import annotations

import math
import os
import threading
import time
import traceback
from contextlib import asynccontextmanager
from typing import List, Optional

import cv2
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

# --- YOUR MODULES ---
from failsafe import Failsafe
from flight_link import MSPLink
from rc_mapper import RCMapper
from state_manager import MissionManager
from vision import DroneVision

# --- CONFIGURATION ---
STATE_NAMES = ["IDLE", "TAKEOFF", "HOVER", "NAVIGATE", "LAND", "DESCEND", "SEARCH"]
if "FC_PORT" not in os.environ:
    print("⚠️ --- WARNING: FC_PORT not set! Defaulting to COM5. ---")
FC_PORT = os.getenv("FC_PORT", "COM5")
FC_BAUD = int(os.getenv("FC_BAUD", "115200"))
CAM_INDEX = int(os.getenv("CAM_INDEX", "1"))
CAM_WIDTH = int(os.getenv("CAM_WIDTH", "640"))    # must match calibration.npz
CAM_HEIGHT = int(os.getenv("CAM_HEIGHT", "480"))
JPEG_QUALITY = 70
SHOW_WINDOW = os.getenv("SHOW_WINDOW") == "1"     # local debug window (needs a display)

# --- FAILSAFE THRESHOLDS ---
STALL_S = 0.25          # a loop iteration slower than this counts as a fault
CAM_FAULT_S = 0.3       # no good camera frame for this long = fault
VISION_FAULT_S = 0.5    # board not seen for this long (while flying) = fault


def read_prox():
    """Height in meters from your proximity sensor, or None if unavailable.
    MissionManager falls back to the camera Z when this returns None."""
    return None


# --- INITIALIZE OBJECTS ---
link = MSPLink(FC_PORT, FC_BAUD, rc_hz=50)
mission = MissionManager()
mapper = RCMapper()
vision = DroneVision()
fs = Failsafe(hover_throttle=mapper.hover_throttle,
              min_throttle=mapper.min_flight_throttle)

# --- BOARD IMAGE (CALIBRATION / PRINTING ONLY) ---
if not os.path.exists("my_drone_board.png"):
    vision.save_board_image("my_drone_board.png")

# --- SHARED STATE FOR WEB UI ---
shared_telemetry = {
    "state_name": "IDLE",
    "z": 0.0,
    "current_target_id": 0,
    "is_completed": True,
    "current_cmd": "NONE",
    "board_visible": False,
    "x_err": 0.0,
    "y_err": 0.0,
    "armed": False,
    "fc_link": False,
    "vbat": 0.0,
    "roll_deg": 0.0,
    "pitch_deg": 0.0
    ,
    "yaw_deg": None,   # None until MSPLink reports a heading
    "rc": {"roll": 1500, "pitch": 1500, "throttle": 1000},
    "failsafe": "OK",
    "fault_reasons": [],
}
data_lock = threading.Lock()
stop_event = threading.Event()

# --- STATE SHARED BETWEEN THE DRONE LOOP AND THE WATCHDOG ---
heartbeat = time.monotonic()   # refreshed every drone-loop iteration
last_arm = False               # was the last rc we sent armed? (= "flying")
last_z = 0.0                   # last altitude measured while the board was visible

# --- STREAMING VIDEO FEED ---
# The drone loop encodes each frame once; every viewer just receives the bytes.
latest_jpeg: Optional[bytes] = None
frame_id = 0
frame_cond = threading.Condition()


def generate_frames():
    last_id = -1
    while not stop_event.is_set():
        with frame_cond:
            frame_cond.wait_for(lambda: frame_id != last_id, timeout=1.0)
            if frame_id == last_id or latest_jpeg is None:
                continue
            data, last_id = latest_jpeg, frame_id
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n")


def open_cam():
    cap = cv2.VideoCapture(CAM_INDEX)
    cap = cv2.VideoCapture(1, cv2.CAP_MSMF) # Use cv2.CAP_V4L2 if on Linux/Raspberry Pi
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


# --- THE DRONE ENGINE ---
def drone_loop():
    global latest_jpeg, frame_id, heartbeat, last_arm, last_z
    S = MissionManager

    cap = open_cam()
    target = None    # corner ID of the latest goto; None = board center
    state = S.STATE_IDLE
    state_name = "IDLE"
    t_frame_ok = t_found = t_prev = t_reopen = time.monotonic()
    print("[SYSTEM] Drone Engine Active.")

    try:
        while not stop_event.is_set():
            now = time.monotonic()
            faults = set()
            if now - t_prev > STALL_S:
                faults.add("stall")
            t_prev = heartbeat = now

            rc, ret, found, frame = None, False, False, None

            # ---------- normal pipeline (any exception here becomes a fault) ----------
            try:
                # 1. VISION. A failed camera read counts as "board not visible" so the
                #    mission logic keeps running and the RC stream never goes stale.
                ret, frame = cap.read()
                if ret:
                    t_frame_ok = time.monotonic()
                    found, cam_x, cam_y, cam_z, _rvec, _tvec = vision.get_location(
                        frame, target_id=target
                    )
                    if found:
                        cam_x, cam_y, cam_z = float(cam_x), float(cam_y), float(cam_z)
                        if not (math.isfinite(cam_x) and math.isfinite(cam_y)
                                and math.isfinite(cam_z)):
                            # NaN/inf pose would poison the PIDs forever: treat as lost
                            found = False
                            cam_x = cam_y = cam_z = 0.0
                else:
                    cam_x = cam_y = cam_z = 0.0
                    time.sleep(0.01)
                if found:
                    t_found = time.monotonic()

                prox_z = read_prox()

                # 2. MISSION LOGIC + RC MAPPING (thread-safe with the API)
                with data_lock:
                    # get_location() returns z = 0.0 when the board is lost; feeding
                    # that on would look like touchdown. Hold the last valid altitude.
                    if found:
                        last_z = cam_z

                    state, tx, ty, tz = mission.update(cam_x, cam_y, last_z, prox_z, found)
                    cmd_type = mission.get_current_command_type()
                    cmd = mission.current_command
                    if cmd and "id" in cmd:
                        target = cmd["id"]

                    rc = mapper.compute(state, tx, ty, tz, cmd_type)

                    fc = link.get_telemetry()
                    state_name = STATE_NAMES[state] if state < len(STATE_NAMES) else "UNKNOWN"
                    shared_telemetry.update(
                        state_name=state_name,
                        z=cam_z if found else (prox_z if prox_z is not None else last_z),
                        current_target_id=mission.target_id,
                        is_completed=mission.mission_finished,
                        current_cmd=cmd_type,
                        board_visible=bool(found),
                        x_err=float(cam_x),
                        y_err=float(cam_y),
                        armed=fc["armed"],
                        fc_link=link.link_alive,
                        vbat=fc["vbat"],
                        roll_deg=fc["roll_deg"],
                        pitch_deg=fc["pitch_deg"],
                        yaw_deg=fc.get("yaw_deg"),
                    )
            except Exception:
                traceback.print_exc()
                faults.add("exception")
                time.sleep(0.02)   # don't spin and flood the console

            # ---------- supervision ----------
            now = time.monotonic()
            flying = last_arm

            if now - t_frame_ok > CAM_FAULT_S:
                faults.add("camera")
                # camera dead for a while: try to reopen it (rate limited)
                if now - t_frame_ok > 1.0 and now - t_reopen > 2.0:
                    t_reopen = now
                    print("[SYSTEM] Camera lost, trying to reopen...")
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = open_cam()

            if (flying
                    and state not in (S.STATE_IDLE, S.STATE_TAKEOFF)
                    and now - t_found > VISION_FAULT_S):
                faults.add("vision")

            if not link.link_alive:
                faults.add("fc_link")

            # learn the real hover throttle while hovering stably with the board in view
            if rc and flying and state == S.STATE_HOVER and found and not faults:
                fs.observe_hover(rc["throttle"])

            override = fs.update(faults, flying, last_z)
            if override is not None:
                rc = override
                with data_lock:
                    mapper._reset_controllers()      # no integrator wind-up while blind
                    if fs.stage == Failsafe.CUT:     # forget the mission after a cut
                        mission.commands.clear()
                        mission.current_command = None
                        mission.current_state = S.STATE_IDLE
                        mission.mission_finished = True
            elif rc is None:
                rc = Failsafe._cut()                 # exception before anything was computed

            last_arm = bool(rc["arm"])
            with data_lock:
                shared_telemetry["rc"] = {k: int(rc[k]) for k in ("roll", "pitch", "throttle")}
                shared_telemetry["failsafe"] = Failsafe.NAMES[fs.stage]
                shared_telemetry["fault_reasons"] = list(fs.reasons)

            # 3. ACT: send sticks to Betaflight over MSP
            link.set_rc(**rc)

            # 4. VIDEO: annotate, encode once, publish
            if ret and frame is not None:
                try:
                    cv2.putText(frame, f"STATE: {state_name}", (10, 40), 1, 2, (0, 255, 0), 2)
                    cv2.putText(frame, f"TARGET ID: {mission.target_id}", (10, 70), 1, 1,
                                (255, 255, 0), 1)
                    if fs.stage != Failsafe.OK:
                        cv2.putText(frame, f"FAILSAFE: {Failsafe.NAMES[fs.stage]}", (10, 100),
                                    1, 2, (0, 0, 255), 2)
                    ok, buf = cv2.imencode(".jpg", frame,
                                           [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                    if ok:
                        with frame_cond:
                            latest_jpeg = buf.tobytes()
                            frame_id += 1
                            frame_cond.notify_all()
                    if SHOW_WINDOW:
                        cv2.imshow("PiCam Feed", frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                except Exception:
                    traceback.print_exc()   # a video problem must never affect flight
    except Exception:
        # Should not happen anymore (the loop body is guarded), but keep it loud.
        print("[SYSTEM] DRONE LOOP CRASHED:")
        traceback.print_exc()
    finally:
        cap.release()
        if SHOW_WINDOW:
            cv2.destroyAllWindows()


def watchdog():
    """Covers a hung drone loop (e.g. cap.read() blocking on a dead USB camera).
    While the loop is alive this thread does nothing."""
    while not stop_event.is_set():
        time.sleep(0.05)
        if time.monotonic() - heartbeat > STALL_S:
            ov = fs.update({"loop_hung"}, last_arm, last_z)
            if ov is not None:
                link.set_rc(**ov)


# --- APP LIFECYCLE ---
@asynccontextmanager
async def lifespan(_app: FastAPI):
    link.start()
    engine = threading.Thread(target=drone_loop, name="drone-loop", daemon=True)
    guard = threading.Thread(target=watchdog, name="watchdog", daemon=True)
    engine.start()
    guard.start()
    yield
    stop_event.set()
    engine.join(timeout=2.0)
    guard.join(timeout=1.0)
    link.stop()   # disarm + minimum throttle


app = FastAPI(title="UAV Ground Control Station", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- FASTAPI ENDPOINTS ---
class CommandItem(BaseModel):
    type: str
    id: Optional[int] = None


@app.get("/")
async def serve_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read(), status_code=200)


def _json_safe(v):
    """Replace NaN/inf (not valid JSON) with None, recursively; numpy scalars -> float."""
    if isinstance(v, dict):
        return {k: _json_safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    if isinstance(v, float) or hasattr(v, "dtype"):
        try:
            f = float(v)
        except (TypeError, ValueError):
            return v
        return f if math.isfinite(f) else None
    return v


@app.get("/status")
async def get_status():
    with data_lock:
        return _json_safe(dict(shared_telemetry))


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


@app.post("/abort")
async def abort_mission():
    """Drop the queued mission and land from wherever the drone is."""
    with data_lock:
        mission.commands.clear()
        mission.current_command = {"type": "land"}
        mission.commands.append({"type": "completed"})
        mission.mission_finished = False
    print("[API] ABORT: landing")
    return {"status": "landing"}


@app.post("/failsafe/reset")
async def failsafe_reset():
    """Clear a latched CUT so the drone can be armed again."""
    fs.reset()
    print("[API] Failsafe reset")
    return {"status": "reset"}


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(generate_frames(),
                             media_type="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    import uvicorn
    # Accessible via http://[Pi-IP-Address]:8000
    uvicorn.run(app, host="0.0.0.0", port=8000)