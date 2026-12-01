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
from manual_control import ManualControlServer
from proximity import ProximitySensor

# --- LOGGING --- 
import csv
log_f = open("flight_log.csv", "w", newline="")
log_w = csv.writer(log_f)
log_w.writerow(["t", "state", "z", "alt_sp", "x", "y", "roll", "pitch", "throttle"])

# --- ALTITUDE SOURCE ---
# True  = Z comes ONLY from the ToF sensor; the camera Z is ignored (x/y still come from vision).
# False = Z comes from the camera when the board is visible, ToF as fallback.
USE_TOF_Z_ONLY = True

# --- CONFIGURATION ---
STATE_NAMES = ["IDLE", "TAKEOFF", "HOVER", "NAVIGATE", "LAND", "DESCEND", "SEARCH"]
if "FC_PORT" not in os.environ:
    print("⚠️ --- WARNING: FC_PORT not set! Defaulting to COM5. ---")
FC_PORT = os.getenv("FC_PORT", "/dev/ttyACM0")
FC_BAUD = int(os.getenv("FC_BAUD", "115200"))
CAM_INDEX = int(os.getenv("CAM_INDEX", "0"))
CAM_WIDTH = int(os.getenv("CAM_WIDTH", "640"))    # must match calibration.npz
CAM_HEIGHT = int(os.getenv("CAM_HEIGHT", "480"))
JPEG_QUALITY = 70
SHOW_WINDOW = os.getenv("SHOW_WINDOW") == "1"    # local debug window (needs a display)

# --- FAILSAFE THRESHOLDS ---
STALL_S = 0.25          # a loop iteration slower than this counts as a fault
CAM_FAULT_S = 0.3       # no good camera frame for this long = fault
VISION_FAULT_S = 0.5    # board not seen for this long (while flying) = fault


# --- INITIALIZE OBJECTS ---
link = MSPLink(FC_PORT, FC_BAUD, rc_hz=50)
mission = MissionManager()
mapper = RCMapper()
vision = DroneVision()
fs = Failsafe(hover_throttle=mapper.hover_throttle,
              min_throttle=mapper.min_flight_throttle)
proximity = ProximitySensor(max_distance=2.0, mount_offset=0.02)  # 👈 Added ToF sensor

def get_proximity_z() -> Optional[float]:
    """Reads distance from the VL53L0X Time-of-Flight sensor in meters."""
    try:
        return proximity.get()
    except Exception:
        return None



def manual_rc_sender(ch):
    """ch = [roll, pitch, throttle, yaw, aux1(arm), aux2(angle), aux3, aux4]  (1000..2000)"""
    arm = ch[4] > 1700
    thr = ch[2]
    # Same rule as the autopilot (rc_mapper): once the FC CONFIRMS it is armed, never
    # command less than min_flight_throttle, so no motor stops/desyncs at stick-down.
    # Before confirmation throttle stays at 1000, which Betaflight needs in order to arm.
    if arm and link.get_telemetry()["armed"]:
        thr = max(thr, mapper.min_flight_throttle)
    link.set_rc(roll=ch[0], pitch=ch[1], throttle=thr, yaw=ch[3],
                arm=arm, angle=ch[5] > 1700)


# CSV flight recordings (from pc_sender.py --record) that the Replay button can fly.
# Relative paths resolve from the folder you start the server in, like index.html.
TRACKS_DIR = os.getenv("TRACKS_DIR", "tracks")

def kill_all(reason: str = "operator"):
    """HARD KILL (UI button, Esc, or the pad's Back button). The link is cut FIRST and
    without taking any lock, so nothing the other threads are doing can delay it."""
    link.kill(reason)                          # latched disarm, pushed to the FC 3x right now
    try:
        manual.stop_replay(f"KILL ({reason})")  # a running CSV replay must not outlive the kill
    except Exception:
        traceback.print_exc()
    # Forget the mission so nothing arms by itself after the kill is reset. The drone loop
    # may hold data_lock, so wait at most 0.5 s: the link is already dead either way.
    got = data_lock.acquire(timeout=0.5)
    try:
        mission.commands.clear()
        mission.current_command = None
        mission.current_state = MissionManager.STATE_IDLE
        mission.mission_finished = True
        mapper._reset_controllers()
    finally:
        if got:
            data_lock.release()
    print(f"[API] *** KILL ({reason}) ***")


manual = ManualControlServer(rc_sender=manual_rc_sender,
                             port=int(os.getenv("MANUAL_WS_PORT", "8765")),
                             tracks_dir=TRACKS_DIR,
                             on_kill=kill_all)     # pad Back button -> same hard kill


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
    "pitch_deg": 0.0,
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
last_z = 0.0                   # last valid altitude (ToF only if USE_TOF_Z_ONLY, else camera/ToF)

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
    target = None   # corner ID of the latest goto; None = board center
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

                prox_z = get_proximity_z()

                # 2. MISSION LOGIC + RC MAPPING (thread-safe with the API)
                with data_lock:
                    # ALTITUDE SOURCE
                    #  - USE_TOF_Z_ONLY: only the ToF drives Z (camera Z ignored). If the
                    #    ToF returns None, last_z simply keeps its previous value.
                    #  - otherwise: camera Z when the board is visible, ToF as fallback.
                    # get_location() returns z = 0.0 when the board is lost; feeding that on
                    # would look like touchdown, so we always hold the last valid altitude.
                    if USE_TOF_Z_ONLY:
                        if prox_z is not None:
                            last_z = prox_z
                    elif found:
                        last_z = cam_z
                    elif prox_z is not None:
                        last_z = prox_z

                    state, tx, ty, tz = mission.update(cam_x, cam_y, last_z, prox_z, found)
                    cmd_type = mission.get_current_command_type()
                    cmd = mission.current_command
                    if cmd and "id" in cmd:
                        target = cmd["id"]

                    fc = link.get_telemetry()
                    rc = mapper.compute(state, tx, ty, tz, cmd_type, fc_armed=fc["armed"])
                    log_w.writerow([f"{now:.3f}", state_name, f"{tz:.3f}", f"{mapper.alt_sp:.3f}",
                                    f"{tx:.3f}", f"{ty:.3f}", int(rc["roll"]), int(rc["pitch"]), int(rc["throttle"])])
                    log_f.flush()
                    if mapper.arm_failed:   # arming never confirmed: drop the mission
                        mission.commands.clear()
                        mission.current_command = None
                        mission.current_state = S.STATE_IDLE
                        mission.mission_finished = True
                    
                    state_name = STATE_NAMES[state] if state < len(STATE_NAMES) else "UNKNOWN"
                    if USE_TOF_Z_ONLY:
                        z_display = last_z
                    else:
                        z_display = cam_z if found else (prox_z if prox_z is not None else last_z)
                    shared_telemetry.update(
                        state_name=state_name,
                        z=z_display,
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

            # 3. ACT: send sticks to Betaflight over MSP (not while the pad has control)
            if not manual.running:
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
            if ov is not None and not manual.running:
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
    manual.stop()               # sends a disarm frame, then closes the WS server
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


class ManualToggle(BaseModel):
    enabled: bool


class ReplayRequest(BaseModel):
    name: str


def _err(msg: str, code: int = 409):
    # {"ok": False, "error": ...} so the UI snippet shows it as-is
    return JSONResponse({"ok": False, "error": msg}, status_code=code)


def _manual_lock_reason() -> str:
    """Empty string = the switch may be flipped. Otherwise why it is locked."""
    S = MissionManager
    with data_lock:
        idle = (mission.current_state == S.STATE_IDLE
                and mission.current_command is None
                and not mission.commands)
    if not idle:
        return "Switch is locked: drone must be IDLE."
    if link.get_telemetry()["armed"]:
        return "Switch is locked: the flight controller is still armed (press B / disarm)."
    return ""


# plain `def` on purpose: start()/stop() block briefly -> FastAPI runs them in its threadpool
@app.post("/manual/toggle")
def manual_toggle(body: ManualToggle):
    why = _manual_lock_reason()
    if why:
        return _err(why)
    if body.enabled:
        if link.killed:
            return _err("Kill switch is active. Reset it first.")
        if not link.link_alive:
            return _err("Flight controller link is down.")
        if not manual.start():
            return _err("Could not start WebSocket server (see log).", 500)
    else:
        manual.stop()
    return {"ok": True, **manual.snapshot()}


@app.get("/manual/status")
def manual_status(since: int = 0):
    return manual.snapshot(since=since)


# --- REPLAY: fly a recorded CSV track stored on the Pi ---
@app.get("/manual/tracks")
def manual_tracks():
    """CSV files in TRACKS_DIR with their frame count / duration (or why they are unusable)."""
    return manual.list_tracks()


@app.post("/manual/replay")
def manual_replay(body: ReplayRequest):
    if link.killed:
        return _err("Kill switch is active. Reset it first.")
    if not link.link_alive:
        return _err("Flight controller link is down.")
    ok, msg = manual.start_replay(body.name)     # refuses if the server is off, a pad is
    if not ok:                                   # connected, or a replay is already running
        return _err(msg)
    print(f"[API] Replay started: {body.name}")
    return {"ok": True, "message": msg}


@app.post("/manual/replay/stop")
def manual_replay_stop():
    stopped = manual.stop_replay("stopped from the UI")
    print("[API] Replay stop requested" if stopped else "[API] Replay stop: nothing running")
    return {"ok": True, "stopped": stopped}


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
        snap = dict(shared_telemetry)
    snap["killed"] = link.killed       # read live from the link, not from the drone loop
    return _json_safe(snap)


@app.post("/execute")
async def receive_mission(commands: List[CommandItem]):
    if link.killed:
        return JSONResponse(status_code=409, content={"detail": "Kill switch is active. Reset it first."})
    if manual.running:
        return JSONResponse(status_code=409, content={"detail": "Manual control is ON."})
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
    if manual.running:
        return JSONResponse(status_code=409, content={"detail": "Manual control is ON."})
    with data_lock:
        mission.commands.clear()
        mission.current_command = {"type": "land"}
        mission.commands.append({"type": "completed"})
        mission.mission_finished = False
    print("[API] ABORT: landing")
    return {"status": "landing"}


@app.post("/kill")
def kill_route():
    """KILL button / Esc. Plain `def` so it runs in the threadpool and never waits on the
    event loop. Works in every mode: autopilot, manual pad, replay."""
    kill_all("UI")
    return {"status": "killed", "killed": link.killed}


@app.post("/failsafe/reset")
async def failsafe_reset():
    """Clear a latched CUT / KILL so the drone can be armed again."""
    fs.reset()
    link.reset_kill()
    print("[API] Failsafe + kill reset")
    return {"status": "reset", "killed": link.killed}

@app.post("/tune/{loop}")
async def tune(loop: str, kp: Optional[float] = None,
               ki: Optional[float] = None, kd: Optional[float] = None):
    pids = {"xy": [mapper.pid_x, mapper.pid_y], "z": [mapper.pid_z]}.get(loop)
    if pids is None:
        return JSONResponse(status_code=400, content={"detail": "loop must be xy or z"})
    with data_lock:
        for p in pids:
            if kp is not None: p.kp = kp
            if ki is not None: p.ki = ki
            if kd is not None: p.kd = kd
            p.reset()
    return {"loop": loop, "kp": pids[0].kp, "ki": pids[0].ki, "kd": pids[0].kd}

@app.get("/video_feed")
def video_feed():
    return StreamingResponse(generate_frames(),
                             media_type="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    import uvicorn
    # Accessible via http://[Pi-IP-Address]:8000
    uvicorn.run(app, host="0.0.0.0", port=8000)