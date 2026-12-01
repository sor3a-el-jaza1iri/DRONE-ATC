"""
calibrate_c270.py - camera calibration with an A1 ChArUco board (5x5 squares, 11.4 cm).

  python calibrate_c270.py                 # then open  http://<pi-ip>:8001  in your PC browser
  options: --cam 0  --width 640  --height 480  --port 8001

The Pi captures automatically and serves a live page (annotated video + counters). Move and tilt
the board slowly through the whole image: near, far, tilted, every corner. It stores a snapshot
whenever it sees >= 8 corners in a NEW pose, and calibrates by itself at 25 snapshots.
Ctrl+C early is fine too: it calibrates if it already has 15. Result -> calibration.npz.

Survives a flaky USB camera: bad / missing frames are skipped and the camera is re-opened.
Stop main.py first: only one program can use the camera.
"""
import argparse
import os
import sys
import threading
import time

import cv2
import cv2.aruco as aruco
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse

# --- 1. BOARD CONFIGURATION (measured on the printed A1 sheet) ---
CHARUCO_BOARD_W = 5          # squares across
CHARUCO_BOARD_H = 5          # squares down  (-> 4x4 = 16 interior corners, 12 markers)
SQUARE_LENGTH = 0.114        # 11.4 cm
MARKER_LENGTH = 0.083        # 8.3 cm
DICT_TO_USE = aruco.DICT_4X4_50   # must match the printed board and vision.py

MIN_CORNERS_TO_SAVE = 8      # of 16
MIN_SNAPSHOTS = 15
TARGET_SNAPSHOTS = 50
AUTO_MIN_MOVE_PX = 30        # a new snapshot must differ this much from the last one
AUTO_MIN_INTERVAL_S = 0.8
JPEG_QUALITY = 75

ap = argparse.ArgumentParser()
ap.add_argument("--cam", type=int, default=0)
ap.add_argument("--width", type=int, default=640)    # main.py runs at 640x480: calibrate at the same size
ap.add_argument("--height", type=int, default=480)
ap.add_argument("--port", type=int, default=8001)
ap.add_argument("--out", default="calibration.npz")
args = ap.parse_args()

BACKEND = cv2.CAP_V4L2 if sys.platform.startswith("linux") else cv2.CAP_MSMF
SNAP_DIR = "calib_snaps"
os.makedirs(SNAP_DIR, exist_ok=True)

dictionary = aruco.getPredefinedDictionary(DICT_TO_USE)
board = aruco.CharucoBoard((CHARUCO_BOARD_W, CHARUCO_BOARD_H), SQUARE_LENGTH, MARKER_LENGTH, dictionary)
detector = aruco.CharucoDetector(board)
MAX_CORNERS = (CHARUCO_BOARD_W - 1) * (CHARUCO_BOARD_H - 1)

# ---------------------------------------------------------------- shared state
lock = threading.Lock()
state = {"corners": 0, "saved": 0, "target": TARGET_SNAPSHOTS, "phase": "starting",
         "message": "opening camera...", "camera_ok": False, "result": None}
frame_cond = threading.Condition()
latest_jpeg = None
frame_id = 0
stop_event = threading.Event()
collecting = True
all_corners, all_ids = [], []
image_size = None
last_saved = None
last_save_t = 0.0


def set_state(**kw):
    with lock:
        state.update(kw)


def open_cam():
    c = cv2.VideoCapture(args.cam, BACKEND)
    c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
    c.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    c.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return c


def moved_enough(ids, corners):
    if last_saved is None:
        return True
    common = [(i, p) for i, p in zip(ids.flatten().tolist(), corners.reshape(-1, 2)) if i in last_saved]
    if len(common) < 3:
        return True
    d = np.mean([np.hypot(p[0] - last_saved[i][0], p[1] - last_saved[i][1]) for i, p in common])
    return d >= AUTO_MIN_MOVE_PX


def store(vis, corners, ids):
    global last_saved, last_save_t
    all_corners.append(corners)
    all_ids.append(ids)
    last_saved = {i: tuple(p) for i, p in zip(ids.flatten().tolist(), corners.reshape(-1, 2))}
    last_save_t = time.monotonic()
    n = len(all_corners)
    print(f"✅ Stored snapshot {n}  ({len(ids)} corners)")
    cv2.imwrite(os.path.join(SNAP_DIR, f"snap_{n:02d}.jpg"), vis)
    set_state(saved=n, message=f"stored snapshot {n} - now move the board to a different pose")


def calibrate():
    """Run the calibration on what was collected. Returns the result dict (or an error)."""
    if len(all_corners) < MIN_SNAPSHOTS:
        msg = f"only {len(all_corners)}/{MIN_SNAPSHOTS} snapshots - run again and capture more varied views"
        print(msg)
        return {"ok": False, "error": msg}
    print(f"\nProcessing calibration ({image_size[0]}x{image_size[1]}, {len(all_corners)} views)...")
    obj_all, img_all = [], []
    for corners, ids in zip(all_corners, all_ids):
        if ids is not None and len(ids) >= 4:
            o, p = board.matchImagePoints(corners, ids)
            if o is not None and p is not None and len(o) >= 4:
                obj_all.append(np.array(o, dtype=np.float32))
                img_all.append(np.array(p, dtype=np.float32))
    try:
        f = image_size[0]
        init = np.array([[f, 0, image_size[0] / 2], [0, f, image_size[1] / 2], [0, 0, 1]], dtype=np.float32)
        err, mtx, dist, _r, _t = cv2.calibrateCamera(
            objectPoints=obj_all, imagePoints=img_all, imageSize=image_size,
            cameraMatrix=init, distCoeffs=np.zeros((5, 1), dtype=np.float32),
            flags=cv2.CALIB_USE_INTRINSIC_GUESS)
        np.savez(args.out, mtx=mtx, dist=dist)
        res = {"ok": True, "error_px": round(float(err), 4), "fx": round(float(mtx[0, 0]), 1),
               "fy": round(float(mtx[1, 1]), 1), "cx": round(float(mtx[0, 2]), 1),
               "cy": round(float(mtx[1, 2]), 1), "file": args.out, "size": list(image_size)}
        print(f"\n✅ SUCCESS! Reprojection Error: {err:.4f}  (good: under ~0.5 px)")
        print(f"fx={mtx[0,0]:.1f}  fy={mtx[1,1]:.1f}  cx={mtx[0,2]:.1f}  cy={mtx[1,2]:.1f}  -> saved '{args.out}'")
        return res
    except cv2.error as e:
        print(f"\nCRITICAL MATH ERROR: {e}")
        return {"ok": False, "error": str(e)}


def capture_loop():
    global image_size, latest_jpeg, frame_id, collecting
    cap = open_cam()
    got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if got != (args.width, args.height):
        print(f"⚠️ Camera gave {got[0]}x{got[1]}, not {args.width}x{args.height}. "
              "Calibration must be at the same size main.py uses.")
    fails = reopen_tries = 0
    set_state(phase="collecting", message="move the board slowly: near, far, tilted, every corner")
    try:
        while not stop_event.is_set():
            ret, frame = cap.read()
            if not ret or frame is None:           # a dropped frame (flaky USB) must not end the session
                fails += 1
                time.sleep(0.02)
                if fails >= 15:
                    set_state(camera_ok=False, message="camera not delivering frames - re-opening...")
                    reopen_tries += 1
                    print(f"[camera] no frames, re-opening ({reopen_tries}/5)...")
                    cap.release()
                    time.sleep(1.0)
                    cap = open_cam()
                    fails = 0
                    if reopen_tries >= 5:
                        set_state(phase="error", message="camera gone: check USB (dmesg | tail -30), try a USB 2.0 port / powered hub")
                        print("[camera] gone for good. Check USB: `dmesg | tail -30`, try a USB 2.0 port / powered hub.")
                        return
                continue
            fails = 0
            set_state(camera_ok=True)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            image_size = gray.shape[::-1]
            cc, ci, mc, mi = detector.detectBoard(gray)
            n = 0 if ci is None else len(ci)
            safe = n >= MIN_CORNERS_TO_SAVE
            now = time.monotonic()

            vis = frame.copy()
            if mi is not None and len(mi) > 0:
                aruco.drawDetectedMarkers(vis, mc, mi)
            if n > 0:
                try:
                    aruco.drawDetectedCornersCharuco(vis, cc, ci)
                except cv2.error:
                    pass
            color = (0, 255, 0) if safe else (0, 0, 255)
            txt = "SAFE TO CAPTURE" if safe else f"NEED MORE CORNERS ({n}/{MIN_CORNERS_TO_SAVE})"
            cv2.rectangle(vis, (10, 10), (420, 80), (30, 30, 30), -1)
            cv2.rectangle(vis, (10, 10), (420, 80), color, 2)
            cv2.putText(vis, txt, (18, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
            cv2.putText(vis, f"Saved: {len(all_corners)} / {TARGET_SNAPSHOTS}   corners {n}/{MAX_CORNERS}",
                        (18, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            set_state(corners=n)

            if collecting and safe and now - last_save_t >= AUTO_MIN_INTERVAL_S and moved_enough(ci, cc):
                store(vis, cc, ci)
                if len(all_corners) >= TARGET_SNAPSHOTS:
                    collecting = False
                    set_state(phase="calibrating", message="calibrating...")
                    res = calibrate()
                    set_state(phase="done" if res["ok"] else "error", result=res,
                              message="calibration saved" if res["ok"] else res["error"])

            ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok:
                with frame_cond:
                    latest_jpeg = buf.tobytes()
                    frame_id += 1
                    frame_cond.notify_all()
    finally:
        cap.release()


# ---------------------------------------------------------------- web page
PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Camera calibration</title>
<style>
 body{margin:0;background:#111;color:#eee;font-family:system-ui,sans-serif;text-align:center}
 img{width:100%;max-width:960px;display:block;margin:0 auto;background:#000}
 #bar{height:10px;background:#333;max-width:960px;margin:8px auto}
 #fill{height:100%;width:0;background:#2ecc71;transition:width .3s}
 #msg{font-size:18px;margin:6px} #res{font-family:monospace;white-space:pre;margin:10px;color:#2ecc71}
 .err{color:#ff6b6b!important}
</style></head><body>
<img src="/video" alt="live camera">
<div id="bar"><div id="fill"></div></div>
<div id="msg">connecting...</div><div id="res"></div>
<script>
async function poll(){
  try{
    const s=await (await fetch('/status')).json();
    document.getElementById('fill').style.width=(100*s.saved/s.target)+'%';
    const m=document.getElementById('msg');
    m.className=(s.phase==='error'||!s.camera_ok)?'err':'';
    m.textContent='Snapshots '+s.saved+' / '+s.target+'   |   corners seen '+s.corners+'   |   '+s.message;
    const r=document.getElementById('res');
    if(s.result&&s.result.ok){r.className='';r.textContent='DONE  reprojection error '+s.result.error_px+' px\\nfx '+s.result.fx+'  fy '+s.result.fy+'  cx '+s.result.cx+'  cy '+s.result.cy+'\\nsaved '+s.result.file+' ('+s.result.size[0]+'x'+s.result.size[1]+')';}
    else if(s.result){r.className='err';r.textContent=s.result.error;}
  }catch(e){document.getElementById('msg').textContent='server not reachable';}
  setTimeout(poll,500);
}
poll();
</script></body></html>"""

app = FastAPI(title="Camera calibration")


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


@app.get("/status")
def status():
    with lock:
        return dict(state)


def frames():
    last = -1
    while not stop_event.is_set():
        with frame_cond:
            frame_cond.wait_for(lambda: frame_id != last, timeout=1.0)
            if frame_id == last or latest_jpeg is None:
                continue
            data, last = latest_jpeg, frame_id
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"


@app.get("/video")
def video():
    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    import uvicorn
    print("--- C270 CALIBRATION (A1 board, 5x5 squares, 11.4 cm) ---")
    print(f"Open  http://<pi-ip>:{args.port}  in your PC browser.  Ctrl+C to finish early.")
    th = threading.Thread(target=capture_loop, name="capture", daemon=True)
    th.start()
    try:
        uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")
    finally:
        stop_event.set()
        th.join(timeout=2.0)
        if state["phase"] not in ("done", "error"):       # Ctrl+C before the last snapshot
            calibrate()