#!/usr/bin/env python3
"""bb_capture.py - capture Betaflight serial blackbox into one .bbl file per arm."""


# python3 bb_capture.py --port /dev/serial0 --baud 921600
import argparse, json, os, time
import serial

MARKER = b"H Product:Blackbox"   # every log starts with this header line


class Capture:
    def __init__(self, out, gap):
        self.out, self.gap = out, gap
        self.f = None
        self.path = None
        self.pending = b""
        self.size = 0
        self.count = 0
        self.last_rx = 0.0
        self.last_sync = 0.0

    def _open(self):
        self.close()
        self.count += 1
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(self.out, f"flight_{stamp}_{self.count:02d}.bbl")
        self.f = open(self.path, "wb")
        self.size = 0
        with open(self.path + ".json", "w") as m:
            json.dump({"wall_start": time.time(),
                       "wall_start_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, m)
        print(f"\n[+] new log: {self.path}")

    def close(self):
        if self.f:
            self.f.flush(); os.fsync(self.f.fileno()); self.f.close()
            print(f"\n[-] closed: {self.path} ({self.size / 1024:.0f} kB)")
            self.f = None

    def _write(self, b):
        if self.f and b:
            self.f.write(b)
            self.size += len(b)

    def feed(self, data):
        self.last_rx = time.time()
        self.pending += data
        # a new header means a new arm: finish the old file, start a new one
        while True:
            i = self.pending.find(MARKER)
            if i < 0:
                break
            self._write(self.pending[:i])
            self._open()
            self._write(MARKER)
            self.pending = self.pending[i + len(MARKER):]
        # hold back a few bytes in case the marker is split across reads
        keep = len(MARKER) - 1
        if len(self.pending) > keep:
            self._write(self.pending[:-keep])
            self.pending = self.pending[-keep:]

    def tick(self):
        now = time.time()
        if self.f and now - self.last_rx > self.gap:      # silence = disarmed
            self._write(self.pending)
            self.pending = b""
            self.close()
        elif self.f and now - self.last_sync > 1.0:       # limit loss on power cut
            self.f.flush(); os.fsync(self.f.fileno())
            self.last_sync = now


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyAMA0")
    ap.add_argument("--baud", type=int, default=1500000)
    ap.add_argument("--out", default="/home/ziad/zp/DRONE-ATC/Website/black_box/")
    ap.add_argument("--gap", type=float, default=3.0, help="seconds of silence that end a log")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cap = Capture(a.out, a.gap)
    print(f"Waiting for blackbox data on {a.port} @ {a.baud} (arm the quad to start a log). Ctrl+C to quit.")
    try:
        while True:
            try:
                with serial.Serial(a.port, a.baud, timeout=0.1) as ser:
                    win_bytes, win_t = 0, time.time()
                    while True:
                        data = ser.read(max(1, ser.in_waiting))
                        if data:
                            cap.feed(data)
                            win_bytes += len(data)
                        cap.tick()
                        now = time.time()
                        if now - win_t >= 1.0:
                            if cap.f:
                                print(f"\r  recording  {cap.size / 1024:8.0f} kB total   {win_bytes / 1024:6.1f} kB/s ",
                                      end="", flush=True)
                            win_bytes, win_t = 0, now
            except serial.SerialException as e:
                cap.close()
                print(f"\n[!] serial error: {e}; retrying in 1 s")
                time.sleep(1)
    except KeyboardInterrupt:
        cap.close()
        print("\nstopped")


if __name__ == "__main__":
    main()