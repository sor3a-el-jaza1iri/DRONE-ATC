# proximity.py
import threading
import time

import VL53L1X


class ProximitySensor:
    def __init__(self, max_distance=4.0, mount_offset=0.0, range_mode=3,
                 i2c_bus=1, i2c_address=0x29, timing_budget_us=33000,
                 max_age_s=0.2):
        """
        VL53L1X (TOF400C) read in a background thread so get() never blocks.
        :param max_distance: Maximum valid distance in meters
        :param mount_offset: Sensor height above ground when landed (meters)
        :param range_mode: 1 = short (~1.3m), 2 = medium (~3m), 3 = long (~4m)
        :param timing_budget_us: Measurement time; lower = faster but noisier
        :param max_age_s: A cached reading older than this is treated as invalid
        """
        self.max_distance = max_distance
        self.mount_offset = mount_offset
        self.max_age_s = max_age_s

        self.sensor = VL53L1X.VL53L1X(i2c_bus=i2c_bus, i2c_address=i2c_address)
        self.sensor.open()
        self.sensor.start_ranging(range_mode)
        try:
            # faster measurements (budget in us, inter-measurement period in ms)
            self.sensor.set_timing(timing_budget_us, timing_budget_us // 1000 + 2)
        except Exception as e:
            print(f"[ToF] set_timing failed, using defaults: {e}")

        self._lock = threading.Lock()
        self._mm = None
        self._t = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._reader, name="tof-reader",
                                        daemon=True)
        self._thread.start()

    def _reader(self):
        while not self._stop.is_set():
            try:
                mm = self.sensor.get_distance()   # blocks here, not in the drone loop
                with self._lock:
                    self._mm = mm if (mm is not None and mm > 0) else None
                    self._t = time.monotonic()
            except Exception:
                with self._lock:
                    self._mm = None
                time.sleep(0.02)

    def get(self):
        """Non-blocking: latest altitude in meters, or None if invalid/stale."""
        with self._lock:
            mm, t = self._mm, self._t
        if mm is None or time.monotonic() - t > self.max_age_s:
            return None
        d = mm / 1000.0
        if d > self.max_distance:
            return None
        return max(d - self.mount_offset, 0.0)

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        try:
            self.sensor.stop_ranging()
            self.sensor.close()
        except Exception:
            pass