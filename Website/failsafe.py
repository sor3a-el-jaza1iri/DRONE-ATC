"""failsafe.py - staged failsafe: OK -> HOLD -> LAND -> CUT (CUT is latched).

In the air:    fault -> HOLD (level + hover throttle) -> LAND (blind descent) -> CUT
On the ground: fault while armed (arming, spool-up, first centimeters of takeoff,
               last centimeters of landing) -> CUT immediately. Holding a "hover"
               throttle on the ground would launch the drone blindly.
Kill switch:   force_cut() latches CUT from outside (see main.py do_kill()).
"""
import threading
import time

RC_MID, RC_MIN = 1500, 1000


class Failsafe:
    OK, HOLD, LAND, CUT = 0, 1, 2, 3
    NAMES = ("OK", "HOLD", "LAND", "CUT")

    def __init__(self, hover_throttle=1400, min_throttle=1175,
                 hold_s=10.0,            # time in HOLD before blind landing
                 recover_s=0.8,         # faults must stay clear this long to resume
                 drop_us_per_s=10.0,    # blind descent: throttle ramp below hover_est
                 drop_max_us=30.0,      # TUNE tethered: this sets the sink rate
                 land_rate=0.10,        # m/s assumed, used only to size the time budget
                 land_margin_s=3.0):
        self.hover_est = float(hover_throttle)
        self.min_throttle = min_throttle
        self.hold_s, self.recover_s = hold_s, recover_s
        self.drop_us_per_s, self.drop_max_us = drop_us_per_s, drop_max_us
        self.land_rate, self.land_margin_s = land_rate, land_margin_s
        self.reasons = []
        self._lock = threading.Lock()
        self._clear()

    def _clear(self):
        self.stage = self.OK
        self.fault_since = self.clear_since = self.land_t0 = None
        self.land_budget = 0.0

    @staticmethod
    def _cut():
        return dict(roll=RC_MID, pitch=RC_MID, throttle=RC_MIN, yaw=RC_MID, arm=False)

    def reset(self):
        """Operator re-arm after a CUT (call from an API endpoint)."""
        with self._lock:
            self._clear()
            self.reasons = []

    def force_cut(self, reason="KILL"):
        """Latch CUT from outside (kill switch). drone_loop then clears the mission."""
        with self._lock:
            self.stage = self.CUT
            self.reasons = [reason]

    def observe_hover(self, thr):
        """Feed the mapper throttle while hovering stably with the board visible."""
        with self._lock:
            if self.stage == self.OK:
                self.hover_est += 0.02 * (thr - self.hover_est)

    def update(self, faults, flying, last_z, armed_on_ground=False):
        """Returns an rc dict to override the normal output, or None."""
        now = time.monotonic()
        with self._lock:
            if self.stage == self.CUT:
                return self._cut()          # latched; keep the reason set at cut time
            self.reasons = sorted(faults)
            if not flying:
                if faults and armed_on_ground:
                    print("[FAILSAFE] fault while armed on the ground -> CUT", self.reasons)
                    self.stage = self.CUT
                    return self._cut()
                self._clear()
                return None

            if faults:
                self.clear_since = None
                if self.fault_since is None:
                    self.fault_since = now
                    if self.stage == self.OK:
                        self.stage = self.HOLD
                if self.stage == self.HOLD and now - self.fault_since > self.hold_s:
                    self.stage = self.LAND
                    self.land_t0 = now
                    # time to descend from last known height, plus margin
                    self.land_budget = last_z / self.land_rate + self.land_margin_s
                    print("[FAILSAFE] HOLD timed out -> blind LAND", self.reasons)
            elif self.stage == self.HOLD:
                if self.clear_since is None:
                    self.clear_since = now
                if now - self.clear_since > self.recover_s:
                    print("[FAILSAFE] recovered")
                    self._clear()
                    return None
            # LAND is latched: once committed, finish the landing.

            if self.stage == self.OK:
                return None
            if self.stage == self.HOLD:
                return dict(roll=RC_MID, pitch=RC_MID, throttle=self.hover_est,
                            yaw=RC_MID, arm=True)

            t = now - self.land_t0
            if t > self.land_budget:
                print("[FAILSAFE] landing budget spent -> CUT (disarm)")
                self.stage = self.CUT
                return self._cut()
            thr = self.hover_est - min(t * self.drop_us_per_s, self.drop_max_us)
            return dict(roll=RC_MID, pitch=RC_MID, yaw=RC_MID, arm=True,
                        throttle=max(thr, self.min_throttle))
