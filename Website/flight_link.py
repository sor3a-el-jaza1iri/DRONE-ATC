"""
flight_link.py - MSP (MultiWii Serial Protocol v1) link between a Raspberry Pi
and a Betaflight 4.3.x flight controller over UART.

The Pi acts as the "receiver": it streams MSP_SET_RAW_RC at a fixed rate and
polls a little telemetry (status, attitude, battery). A background thread owns
the serial port so your vision/state loop never blocks on I/O.

KILL SWITCH: kill() latches a hard disarm at this level. Once killed, set_rc()
is ignored (autopilot AND manual control) and SAFE_RC (ARM switch LOW, throttle
1000) is streamed until reset_kill() is called by an operator.
"""
import struct
import threading
import time
import serial

# --- MSP command IDs ---
MSP_STATUS = 101
MSP_ATTITUDE = 108
MSP_ANALOG = 110
MSP_SET_RAW_RC = 200

# --- RC channel layout (Betaflight default map = AETR + aux) ---
CH_ROLL, CH_PITCH, CH_THROTTLE, CH_YAW, CH_ARM, CH_ANGLE = 0, 1, 2, 3, 4, 5
NUM_CH = 8

RC_MIN, RC_MID, RC_MAX = 1000, 1500, 2000
SWITCH_LOW, SWITCH_HIGH = 1000, 2000

# What we send if the Pi's control loop stops calling set_rc() (stale command),
# and what is streamed permanently while the kill switch is latched.
SAFE_RC = [RC_MID, RC_MID, RC_MIN, RC_MID, SWITCH_LOW, SWITCH_HIGH, SWITCH_LOW, SWITCH_LOW]


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


class MSPLink:
    def __init__(self, port="COM5", baud=115200, rc_hz=50, rc_timeout=0.4):
        self.port = port
        self.baud = baud
        self.rc_hz = rc_hz
        self.rc_timeout = rc_timeout  # seconds without set_rc() -> fall back to SAFE_RC

        self._ser = None
        self._thread = None
        self._run = False
        self._lock = threading.Lock()
        self._tx_lock = threading.Lock()  # serial writes come from 2 threads (loop + kill)
        self._killed = False              # latched kill switch
        self._buf = bytearray()

        self._rc = list(SAFE_RC)
        self._rc_stamp = 0.0

        self._telemetry = {
            "armed": False,
            "flags": 0,
            "cycle_time_us": 0,
            "i2c_errors": 0,
            "sensors": 0,
            "profile": 0,
            "roll_deg": 0.0,
            "pitch_deg": 0.0,
            "yaw_deg": 0,
            "vbat": 0.0,
            "mah": 0,
            "amps": 0.0,
        }
        self._last_rx = 0.0

    # ------------------------------------------------------------------ framing
    @staticmethod
    def build_frame(cmd, payload=b""):
        body = bytes([len(payload), cmd]) + payload
        chk = 0
        for b in body:
            chk ^= b
        return b"$M<" + body + bytes([chk])

    def _feed(self, data):
        """Consume raw bytes, return list of (cmd, payload) for valid responses."""
        self._buf.extend(data)
        frames = []
        while True:
            i = self._buf.find(b"$M")
            if i < 0:
                del self._buf[:-1]  # keep a trailing '$' in case 'M' arrives next
                break
            if i > 0:
                del self._buf[:i]
            if len(self._buf) < 5:
                break
            size = self._buf[3]
            total = 6 + size  # $ M dir size cmd payload chk
            if len(self._buf) < total:
                break
            frame = bytes(self._buf[:total])
            del self._buf[:total]
            chk = 0
            for b in frame[3:-1]:  # size, cmd, payload
                chk ^= b
            if chk != frame[-1]:
                continue
            if frame[2] == ord(">"):
                frames.append((frame[4], frame[5:-1]))
            # '!' = FC reports error for that command; ignored
        return frames

    # --------------------------------------------------------------- lifecycle
    def start(self):
        self._ser = serial.Serial(self.port, self.baud, timeout=0, write_timeout=0.1)
        time.sleep(1.0)  # let the port settle
        self._run = True
        self._thread = threading.Thread(target=self._loop, name="msp-link", daemon=True)
        self._thread.start()

    def stop(self):
        """Send a few disarm frames, then close the port."""
        self.set_rc(RC_MID, RC_MID, RC_MIN, RC_MID, arm=False)
        time.sleep(0.2)
        self._run = False
        if self._thread:
            self._thread.join(timeout=1.0)
        if self._ser:
            self._ser.close()

    # --------------------------------------------------------------- public API
    def set_rc(self, roll, pitch, throttle, yaw=RC_MID, arm=False, angle=True):
        """Values are PWM microseconds (1000-2000). Call this at >= 10 Hz.
        Ignored while the kill switch is latched."""
        rc = list(SAFE_RC)
        rc[CH_ROLL] = int(_clamp(roll, RC_MIN, RC_MAX))
        rc[CH_PITCH] = int(_clamp(pitch, RC_MIN, RC_MAX))
        rc[CH_THROTTLE] = int(_clamp(throttle, RC_MIN, RC_MAX))
        rc[CH_YAW] = int(_clamp(yaw, RC_MIN, RC_MAX))
        rc[CH_ARM] = SWITCH_HIGH if arm else SWITCH_LOW
        rc[CH_ANGLE] = SWITCH_HIGH if angle else SWITCH_LOW
        with self._lock:
            if self._killed:
                return  # latched kill: nobody can re-arm through set_rc()
            self._rc = rc
            self._rc_stamp = time.monotonic()

    def kill(self, reason="operator"):
        """HARD KILL: disarm now and stay disarmed until reset_kill()."""
        with self._lock:
            first = not self._killed
            self._killed = True
            self._rc = list(SAFE_RC)  # arm LOW, throttle 1000
            self._rc_stamp = time.monotonic()
        if first:
            print(f"[MSP] *** KILL ({reason}) - disarm latched ***")
        # don't wait for the next loop tick: push the disarm frame right now, 3x
        if self._ser:
            frame = struct.pack("<%dH" % NUM_CH, *SAFE_RC)
            for _ in range(3):
                self._send(MSP_SET_RAW_RC, frame)

    def reset_kill(self):
        """Operator action: allow commands again (stays disarmed until commanded)."""
        with self._lock:
            self._killed = False
            self._rc = list(SAFE_RC)
            self._rc_stamp = time.monotonic()
        print("[MSP] kill reset")

    @property
    def killed(self):
        return self._killed

    def get_telemetry(self):
        with self._lock:
            return dict(self._telemetry)

    @property
    def link_alive(self):
        """True if a valid MSP reply arrived in the last second."""
        return (time.monotonic() - self._last_rx) < 1.0

    # ------------------------------------------------------------- worker thread
    def _send(self, cmd, payload=b""):
        try:
            with self._tx_lock:
                self._ser.write(self.build_frame(cmd, payload))
        except serial.SerialException:
            pass  # link_alive will go False; the loop keeps trying

    def _loop(self):
        period = 1.0 / self.rc_hz
        next_t = time.monotonic()
        n = 0
        while self._run:
            with self._lock:
                rc = list(self._rc)
                age = time.monotonic() - self._rc_stamp
                killed = self._killed
            if killed or age > self.rc_timeout:
                rc = list(SAFE_RC)

            self._send(MSP_SET_RAW_RC, struct.pack("<%dH" % NUM_CH, *rc))

            # telemetry polling at lower rates
            if n % 10 == 0:
                self._send(MSP_STATUS)
            elif n % 10 == 5:
                self._send(MSP_ATTITUDE)
            elif n % 50 == 25:
                self._send(MSP_ANALOG)
            n += 1

            try:
                data = self._ser.read(self._ser.in_waiting or 0)
            except serial.SerialException:
                data = b""
            if data:
                for cmd, payload in self._feed(data):
                    self._handle(cmd, payload)

            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()

    def _handle(self, cmd, p):
        self._last_rx = time.monotonic()
        with self._lock:
            t = self._telemetry
            if cmd == MSP_STATUS and len(p) >= 11:
                cycle, i2c, sensors, flags, profile = struct.unpack_from("<HHHIB", p)
                t.update(cycle_time_us=cycle, i2c_errors=i2c, sensors=sensors,
                         flags=flags, profile=profile,
                         armed=bool(flags & 1))  # box 0 = ARM in default box order
            elif cmd == MSP_ATTITUDE and len(p) >= 6:
                r, pt, y = struct.unpack_from("<hhh", p)
                t.update(roll_deg=r / 10.0, pitch_deg=pt / 10.0, yaw_deg=y)
            elif cmd == MSP_ANALOG and len(p) >= 7:
                vb, mah, _rssi, amps = struct.unpack_from("<BHHh", p)
                t.update(vbat=vb / 10.0, mah=mah, amps=amps / 100.0)
