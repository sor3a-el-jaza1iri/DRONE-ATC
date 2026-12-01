"""
manual_control.py  -  start/stop-able WebSocket controller server for the Drone ATC app.

Runs in its own thread (own asyncio loop), so it can live inside your web-app process.
It receives {"ch": [roll, pitch, throttle, yaw, aux1..aux4]} from pc_sender.py and
forwards it to the flight controller through `rc_sender(channels)`.

REPLAY: it can also fly a recorded track by itself. Record with
`pc_sender.py --record name.csv`, copy the CSV into `tracks_dir` on the Pi, and call
start_replay("name.csv") (the UI's Replay button does this). Every frame is sent at
its recorded timestamp, so the original timing and rate are reproduced. The replay
always ends with disarm frames, and stop_replay() aborts it at any time.

Everything it does is written to a log ring-buffer that the UI polls.
"""
import asyncio
import collections
import csv
import json
import math
import os
import struct
import threading
import time

import websockets

MSP_SET_RAW_RC = 200
SAFE = [1500, 1500, 1000, 1500, 1000, 1000, 1000, 1000]   # disarmed, throttle low
ARM_THRESHOLD = 1700                                        # AUX1 above this = armed

# Column order of the CSV written by pc_sender.py --record
CH_COLS = ["roll", "pitch", "throttle", "yaw", "aux1", "aux2", "aux3", "aux4"]
MAX_TRACK_BYTES = 5 * 1024 * 1024


# ---------------------------------------------------------------- MSP helpers
def msp_v1_frame(cmd: int, payload: bytes = b"") -> bytes:
    size = len(payload)
    checksum = size ^ cmd
    for b in payload:
        checksum ^= b
    return b"$M<" + bytes([size, cmd]) + payload + bytes([checksum])


def rc_frame(channels) -> bytes:
    return msp_v1_frame(MSP_SET_RAW_RC, struct.pack(f"<{len(channels)}H", *channels))


class MspSerialSender:
    """Default rc_sender: writes MSP_SET_RAW_RC to the FC's USB serial port.

    A serial port can only be opened once. If your autopilot already owns the FC
    serial connection, do NOT use this class - pass a small lambda that calls your
    existing MSP object instead (see flask_routes_snippet.py).
    """

    def __init__(self, port="/dev/ttyACM0", baud=115200):
        import serial
        self.ser = serial.Serial(port, baud, timeout=0, write_timeout=0.1)
        self._lock = threading.Lock()

    def __call__(self, channels):
        with self._lock:
            self.ser.write(rc_frame(channels))
            if self.ser.in_waiting:          # drain FC replies
                self.ser.read(self.ser.in_waiting)


# ---------------------------------------------------------------- tracks
def load_track(path):
    """Read a recorded flight CSV (written by pc_sender.py --record).

    Returns (rows, duration): rows = [(t_seconds, [8 channel values]), ...] with the
    first frame moved to t = 0; duration = time of the last frame.
    Raises ValueError with a readable message when the file is not a usable track.
    """
    if os.path.getsize(path) > MAX_TRACK_BYTES:
        raise ValueError("file too large")
    rows = []
    last_t = None
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            missing = [c for c in ["t"] + CH_COLS if c not in (reader.fieldnames or [])]
            if missing:
                raise ValueError("missing column(s): " + ", ".join(missing))
            for n, row in enumerate(reader, start=2):
                try:
                    t = float(row["t"])
                    ch = [ManualControlServer._clamp(float(row[c])) for c in CH_COLS]
                except (TypeError, ValueError, OverflowError):
                    raise ValueError(f"bad value on line {n}")
                if not math.isfinite(t):
                    raise ValueError(f"bad time on line {n}")
                if last_t is not None and t < last_t:
                    raise ValueError(f"time goes backwards on line {n}")
                last_t = t
                rows.append((t, ch))
    except csv.Error as e:
        raise ValueError(f"not a valid CSV ({e})")
    if len(rows) < 2:
        raise ValueError("needs at least 2 frames")
    t0 = rows[0][0]
    rows = [(t - t0, ch) for t, ch in rows]
    return rows, rows[-1][0]


# ---------------------------------------------------------------- server
class ManualControlServer:
    def __init__(self, rc_sender, host="0.0.0.0", port=8765,
                 send_hz=50, stale_timeout=0.5, log_size=300, safe_on_loss=True,
                 on_kill=None, tracks_dir=None, replay_countdown_s=3.0):
        self.rc_sender = rc_sender
        # True: when the controller link drops, push one SAFE frame (disarm, min throttle)
        # right away. With MSPLink this just makes the drop immediate (it would fall back to
        # its own SAFE_RC after rc_timeout anyway). False: simply stop sending.
        self.safe_on_loss = safe_on_loss
        self.on_kill = on_kill     # callable(reason) fired when the pad sends {"kill": true}
        self.host, self.port = host, port
        self.send_hz = send_hz
        self.stale_timeout = stale_timeout

        # Replay: CSV tracks live in this folder on the Pi (created if missing).
        self.tracks_dir = os.path.abspath(
            tracks_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "tracks"))
        self.replay_countdown_s = replay_countdown_s   # disarmed pre-roll before a replay starts

        self.running = False
        self.channels = list(SAFE)
        self.last_rx = float("-inf")
        self._client = None
        self._armed_prev = False

        self._replay_active = False     # True from start_replay() until the replay has fully ended
        self._replay_name = None
        self._replay_phase = None       # "countdown" | "playing"
        self._replay_t = 0.0            # position in the track (s)
        self._replay_duration = 0.0
        self._replay_abort = False      # set by stop_replay(), polled by the replay task
        self._replay_reason = ""
        self._replay_fail = 0           # consecutive rc_sender failures during a replay
        self._replay_warned = False     # "live frames ignored" logged once per replay
        self._quiet_loss = False        # replay end: don't log a misleading "link lost"

        self._logs = collections.deque(maxlen=log_size)
        self._log_id = 0
        self._log_lock = threading.Lock()

        self._lock = threading.Lock()
        self._thread = None
        self._loop = None
        self._stop_evt = None
        self._started = threading.Event()

    # ------------------------------------------------------------ logging
    def _log(self, msg):
        with self._log_lock:
            self._log_id += 1
            self._logs.append({"id": self._log_id, "t": time.strftime("%H:%M:%S"), "msg": msg})
        print(f"[manual] {msg}")

    # ------------------------------------------------------------ state
    @property
    def link_active(self):
        # A replay is its own source of control: it stays "active" even across a gap in
        # the recorded frames, so the stream loop never injects a disarm mid-flight.
        return self._replay_active or (time.monotonic() - self.last_rx) < self.stale_timeout

    @property
    def armed(self):
        return self.link_active and self.channels[4] > ARM_THRESHOLD

    def can_stop(self):
        if self._replay_active:
            return False, "A replay is running. Stop it first."
        if self.armed:
            return False, "Drone is armed via the controller. Press B to disarm first."
        return True, ""

    def snapshot(self, since=0):
        with self._log_lock:
            logs = [l for l in self._logs if l["id"] > since]
            last_id = self._log_id
        replaying = self._replay_active
        return {
            "running": self.running,
            "port": self.port,
            "client": (f"replay: {self._replay_name}" if replaying
                       else str(self._client) if self._client else None),
            "link": self.link_active,
            "armed": self.armed,
            "rc": list(self.channels),
            "replay": {
                "active": replaying,
                "name": self._replay_name if replaying else None,
                "phase": self._replay_phase if replaying else None,
                "t": round(self._replay_t, 2),
                "duration": round(self._replay_duration, 2),
            },
            "logs": logs,
            "last_id": last_id,
        }

    # ------------------------------------------------------------ start / stop
    def start(self):
        with self._lock:
            if self.running:
                return True
            self._started.clear()
            self._thread = threading.Thread(target=self._run, daemon=True, name="manual-ws")
            self._thread.start()
            self._started.wait(5)
            return self.running

    def stop(self):
        with self._lock:
            if not self.running or not self._loop:
                return
            self._loop.call_soon_threadsafe(self._stop_evt.set)
            self._thread.join(5)

    def _run(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._main())
        except Exception as e:
            self._log(f"server error: {e}")
        finally:
            self.running = False
            self._started.set()
            self._loop.close()

    async def _main(self):
        self._stop_evt = asyncio.Event()
        try:
            server = await websockets.serve(self._handler, self.host, self.port)
        except OSError as e:
            self._log(f"cannot bind port {self.port}: {e}")
            return
        self.running = True
        self.channels = list(SAFE)
        self.last_rx = float("-inf")
        self._log(f"WebSocket server listening on ws://{self.host}:{self.port}")
        self._started.set()
        sender = asyncio.create_task(self._rc_loop())
        await self._stop_evt.wait()
        if self._replay_active:                      # let a running replay end (disarmed) first
            self.stop_replay("server stopping")
            for _ in range(100):
                if not self._replay_active:
                    break
                await asyncio.sleep(0.02)
        sender.cancel()
        server.close()
        await server.wait_closed()
        try:
            self.rc_sender(list(SAFE))       # leave the FC with a disarmed frame
        except Exception:
            pass
        self.running = False
        self._client = None
        self._log("WebSocket server stopped")

    # ------------------------------------------------------------ websocket
    @staticmethod
    def _clamp(v):
        return max(1000, min(2000, int(v)))

    def _parse(self, raw):
        ch = json.loads(raw)["ch"]
        if not isinstance(ch, list) or not (4 <= len(ch) <= 16):
            raise ValueError("bad channel list")
        ch = [self._clamp(v) for v in ch]
        while len(ch) < 8:
            ch.append(SAFE[len(ch)])
        return ch

    def _note_armed(self, ch):
        armed = ch[4] > ARM_THRESHOLD
        if armed != self._armed_prev:
            self._armed_prev = armed
            self._log("ARMED" if armed else "DISARMED")

    async def _handler(self, ws):
        peer = ws.remote_address
        if self._client is not None:          # one controller at a time
            self._log(f"rejected {peer}: another controller is already connected")
            await ws.close(1008, "controller already connected")
            return
        self._client = peer
        self._log(f"controller connected: {peer}")
        try:
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                    if isinstance(msg, dict) and msg.get("kill"):
                        self._log("KILL received from controller")
                        self.stop_replay("kill from controller")
                        self.channels = list(SAFE)
                        self.last_rx = time.monotonic()
                        if self.on_kill:
                            self.on_kill("controller")
                        continue
                    if self._replay_active:
                        # A replay owns the stick values. A connected pad can only kill.
                        if not self._replay_warned:
                            self._replay_warned = True
                            self._log("replay running: live controller frames are ignored "
                                      "(kill still works)")
                        continue
                    self.channels = self._parse(raw)
                    self.last_rx = time.monotonic()
                except (ValueError, KeyError, json.JSONDecodeError) as e:
                    self._log(f"bad message ignored: {e}")
                    continue
                self._note_armed(self.channels)
        except websockets.ConnectionClosed:
            pass
        finally:
            self._client = None
            if not self._replay_active:
                self.last_rx = float("-inf")
                self._armed_prev = False
            self._log(f"controller disconnected: {peer}")

    # ------------------------------------------------------------ MSP stream
    async def _rc_loop(self):
        period = 1.0 / self.send_hz
        was_active = False
        last_err = 0.0
        next_t = time.monotonic()
        while True:
            active = self.link_active
            # During a replay the replay task sends every frame itself, at the recorded times.
            if active and not self._replay_active:
                try:
                    self.rc_sender(list(self.channels))
                except Exception as e:
                    if time.monotonic() - last_err > 2:
                        self._log(f"MSP write error: {e}")
                        last_err = time.monotonic()
            if active != was_active:
                if active:
                    self._log("streaming RC to flight controller")
                elif self._quiet_loss:
                    self._quiet_loss = False          # replay ended: it already sent disarm frames
                elif self.safe_on_loss:
                    self._log("link lost - sending DISARM / min throttle")
                    try:
                        self.rc_sender(list(SAFE))
                    except Exception as e:
                        self._log(f"MSP write error: {e}")
                else:
                    self._log("link lost - RC stream stopped (FC failsafe will engage)")
                was_active = active
            next_t += period
            await asyncio.sleep(max(0, next_t - time.monotonic()))

    # ------------------------------------------------------------ replay: tracks
    def list_tracks(self):
        """CSV files in tracks_dir with their frame count / duration (or why they are unusable)."""
        try:
            os.makedirs(self.tracks_dir, exist_ok=True)
            names = sorted(n for n in os.listdir(self.tracks_dir)
                           if n.lower().endswith(".csv") and not n.startswith(".")
                           and os.path.isfile(os.path.join(self.tracks_dir, n)))
        except OSError as e:
            return {"dir": self.tracks_dir, "tracks": [], "error": str(e)}
        tracks = []
        for n in names:
            item = {"name": n}
            try:
                rows, dur = load_track(os.path.join(self.tracks_dir, n))
                item.update(valid=True, frames=len(rows), duration=round(dur, 2))
            except (OSError, ValueError) as e:
                item.update(valid=False, error=str(e))
            tracks.append(item)
        return {"dir": self.tracks_dir, "tracks": tracks}

    def _track_path(self, name):
        # A bare file name only: no folders, no "..", and it must exist inside tracks_dir.
        if (not isinstance(name, str) or not name or name != os.path.basename(name)
                or name.startswith(".") or not name.lower().endswith(".csv")):
            raise ValueError("invalid track name")
        path = os.path.join(self.tracks_dir, name)
        if not os.path.isfile(path):
            raise ValueError("track not found")
        return path

    # ------------------------------------------------------------ replay: control
    def start_replay(self, name):
        """Start replaying tracks_dir/<name>. Returns (ok, message)."""
        with self._lock:
            if not self.running or not self._loop:
                return False, "Controller server is off. Turn it on first."
            if self._replay_active:
                return False, "A replay is already running."
            if self._client is not None:
                return False, "A controller is connected. Close pc_sender.py first."
            try:
                rows, duration = load_track(self._track_path(name))
            except (OSError, ValueError) as e:
                return False, f"Cannot load {name}: {e}"
            self.channels = list(SAFE)
            self._armed_prev = False
            self._quiet_loss = False
            self._replay_name = name
            self._replay_phase = "countdown"
            self._replay_t = 0.0
            self._replay_duration = duration
            self._replay_abort = False
            self._replay_reason = ""
            self._replay_fail = 0
            self._replay_warned = False
            self._replay_active = True
            try:
                asyncio.run_coroutine_threadsafe(self._replay_run(name, rows, duration), self._loop)
            except RuntimeError as e:
                self._replay_active = False
                return False, f"Cannot start replay: {e}"
        return True, f"Replay of {name} starting ({len(rows)} frames, {duration:.1f} s)"

    def stop_replay(self, reason="stopped"):
        """Abort a running replay (thread-safe). The replay then sends disarm frames and ends."""
        if not self._replay_active:
            return False
        self._replay_reason = reason
        self._replay_abort = True
        return True

    # ------------------------------------------------------------ replay: task
    def _replay_send(self, ch):
        self.channels = list(ch)
        self.last_rx = time.monotonic()
        self._note_armed(ch)
        try:
            self.rc_sender(list(ch))
            self._replay_fail = 0
        except Exception as e:
            self._replay_fail += 1
            if self._replay_fail in (1, 10):
                self._log(f"MSP write error during replay: {e}")
            if self._replay_fail >= 25:            # ~0.3 s of lost frames: do not fly blind
                self.stop_replay("flight controller link failing")

    async def _wait_until(self, target, held):
        """Sleep until monotonic time `target`. On a long gap between recorded frames the
        held frame is re-sent every 1/send_hz so the FC link never goes stale.
        Returns False if the replay was aborted."""
        keepalive = 1.0 / self.send_hz
        while True:
            if self._replay_abort:
                return False
            delay = target - time.monotonic()
            if delay <= 0:
                return True
            if delay > keepalive:
                await asyncio.sleep(keepalive)
                self._replay_send(held)
            else:
                await asyncio.sleep(delay)

    async def _replay_play(self, name, rows, duration):
        self._log(f"replay '{name}': {len(rows)} frames, {duration:.1f} s. "
                  f"Starting in {self.replay_countdown_s:.0f} s (disarmed)")
        self._replay_phase = "countdown"
        self._replay_send(SAFE)
        if not await self._wait_until(time.monotonic() + self.replay_countdown_s, SAFE):
            return False
        self._log(f"replay '{name}' running")
        self._replay_phase = "playing"
        t0 = time.monotonic()
        held = SAFE
        for t, ch in rows:
            # Absolute schedule from t0: no drift. If a frame is late it is sent immediately.
            if not await self._wait_until(t0 + t, held):
                return False
            self._replay_t = t
            self._replay_send(ch)
            held = ch
        return True

    async def _replay_run(self, name, rows, duration):
        reason = "finished"
        try:
            completed = await self._replay_play(name, rows, duration)
            if not completed:
                reason = f"aborted ({self._replay_reason or 'stopped'})"
            for _ in range(8):                      # always end disarmed
                self._replay_send(SAFE)
                await asyncio.sleep(1.0 / self.send_hz)
        except asyncio.CancelledError:
            reason = "cancelled"
            raise
        except Exception as e:
            reason = f"error: {e}"
        finally:
            try:
                self.rc_sender(list(SAFE))
            except Exception:
                pass
            self.channels = list(SAFE)
            self.last_rx = float("-inf")
            self._armed_prev = False
            self._quiet_loss = True
            self._replay_phase = None
            self._replay_active = False
            self._log(f"replay '{name}' {reason}")
