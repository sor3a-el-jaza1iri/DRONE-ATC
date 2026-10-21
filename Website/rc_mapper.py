"""
rc_mapper.py - turns MissionManager output (state, x, y, z) into RC stick values.

MissionManager.update() returns (state, x, y, z). This class runs the XY and
altitude controllers for that state and produces roll/pitch/throttle/arm for
MSPLink.set_rc(). The drone flies in ANGLE mode, so roll/pitch sticks are tilt
commands and throttle is a thrust command.

ARMING (TAKEOFF state), so Betaflight accepts it and every motor is turning
before the drone is asked to climb:
    1. arm switch HIGH with throttle at 1000 (Betaflight refuses to arm with
       throttle above min_check, default 1050)
    2. wait until the FC reports "armed" (timeout -> arm_failed, mission aborted)
    3. spool at min_flight_throttle (1175) so all motors are spinning
    4. ramp the altitude controller in
Once armed, throttle is never commanded below min_flight_throttle.

ALL GAINS BELOW ARE STARTING POINTS - tune with props OFF first, then tethered.
"""
import math
import time

from state_manager import MissionManager as M

RC_MID = 1500
RC_MIN = 1000


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


class PID:
    def __init__(self, kp, ki, kd, limit, i_limit):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.limit, self.i_limit = limit, i_limit
        self.reset()

    def reset(self):
        self.i = 0.0
        self.prev = None

    def step(self, err, dt):
        self.i = _clamp(self.i + self.ki * err * dt, -self.i_limit, self.i_limit)
        d = 0.0 if self.prev is None else (err - self.prev) / dt
        self.prev = err
        return _clamp(self.kp * err + self.i + self.kd * d, -self.limit, self.limit)


class RCMapper:
    def __init__(self):
        # --- XY (vision error -> stick offset in microseconds around 1500) ---
        # x = lateral error, y = forward error from the vision class.
        # Flip a sign if the drone moves away from the target instead of toward it.
        self.sign_roll = +1.0
        self.sign_pitch = -1.0
        self.pid_x = PID(kp=400.0, ki=40.0, kd=60.0, limit=120, i_limit=40)
        self.pid_y = PID(kp=400.0, ki=40.0, kd=60.0, limit=120, i_limit=40)

        # --- Altitude (meters -> throttle microseconds) ---
        self.hover_throttle = 1400      # TUNE: throttle at which the drone just hovers
        self.min_flight_throttle = 1175 # bench-tested: all motors spin reliably from here up
        self.max_flight_throttle = 1700
        self.pid_z = PID(kp=250.0, ki=60.0, kd=120.0, limit=200, i_limit=80)

        self.takeoff_alt = 1.2          # m, a bit above Z_TAKEOFF_THRESHOLD (1.0)
        self.takeoff_ramp_s = 1.5       # throttle ramps up from min over this time
        self.land_rate = 0.30           # m/s setpoint descent while LAND/DESCEND
        self.descend_rate = 0.15        # m/s once committed (below Z_COMMIT)

        # --- Arming sequence (see module docstring) ---
        self.use_fc_armed = True        # confirm with the FC's armed flag; set False to
                                        # use a fixed arm_hold_s instead (see notes)
        self.arm_min_s = 0.3            # arm switch must be HIGH at least this long
        self.arm_hold_s = 1.0           # used only when the FC state is not used/available
        self.arm_timeout_s = 3.0        # FC never reported armed -> give up
        self.spool_s = 0.7              # time at min_flight_throttle before climbing
        self.arm_failed = False         # main.py reads this and aborts the mission
        self._armed_at = None

        self.alt_sp = 0.0
        self._was_landing = False
        self._prev_state = M.STATE_IDLE
        self._state_t0 = time.monotonic()
        self._t_last = time.monotonic()
        self._z_last = 0.0

    def _reset_controllers(self):
        self.pid_x.reset()
        self.pid_y.reset()
        self.pid_z.reset()

    @staticmethod
    def _disarmed():
        return dict(roll=RC_MID, pitch=RC_MID, throttle=RC_MIN, yaw=RC_MID, arm=False)

    def compute(self, state, x, y, z, cmd_type="NONE", fc_armed=None):
        """
        cmd_type: pass mission.get_current_command_type(). It lets us keep
        descending while landing even if the manager reports STATE_SEARCH
        (no board visible).
        fc_armed: the flight controller's armed flag (link.get_telemetry()["armed"]).
        Returns dict for MSPLink.set_rc(**rc).
        """
        now = time.monotonic()
        dt = _clamp(now - self._t_last, 1e-3, 0.2)
        self._t_last = now

        # A NaN/inf reaching a PID would poison its integrator permanently.
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
            self._z_last = z
        else:
            x = y = 0.0
            z = self._z_last

        if state != self._prev_state:
            self._state_t0 = now
            if state == M.STATE_TAKEOFF:
                self._reset_controllers()
                self.alt_sp = self.takeoff_alt
                self._armed_at = None
                self.arm_failed = False
            elif state in (M.STATE_HOVER, M.STATE_NAVIGATE) and self._prev_state == M.STATE_TAKEOFF:
                self.pid_z.reset()
            self._prev_state = state

        landing = cmd_type == "LAND" or state in (M.STATE_LAND, M.STATE_DESCEND)
        if landing and not self._was_landing:
            # start the descent ramp from where we actually are, not from the
            # old takeoff setpoint (otherwise the drone climbs first)
            self.alt_sp = z
            self.pid_z.reset()
        self._was_landing = landing

        # ---------------- IDLE: motors off ----------------
        if state == M.STATE_IDLE and not landing:
            self._reset_controllers()
            return self._disarmed()

        # ---------------- TAKEOFF: arming sequence ----------------
        spool_end = now
        if state == M.STATE_TAKEOFF:
            t = now - self._state_t0
            if self._armed_at is None:
                if self.use_fc_armed and fc_armed is not None:
                    confirmed = bool(fc_armed)
                else:
                    confirmed = t >= self.arm_hold_s
                if confirmed and t >= self.arm_min_s:
                    self._armed_at = now
                elif t > self.arm_timeout_s:
                    print("[MAPPER] ARMING FAILED: FC never reported armed. "
                          "Check the arming-disable flags (CLI: status).")
                    self.arm_failed = True
                    return self._disarmed()
                else:
                    # switch HIGH, throttle LOW: the only combination Betaflight accepts
                    return dict(roll=RC_MID, pitch=RC_MID, throttle=RC_MIN, yaw=RC_MID, arm=True)

            if self.use_fc_armed and fc_armed is False and now - self._armed_at > 1.0:
                print("[MAPPER] FC disarmed itself during takeoff - aborting.")
                self.arm_failed = True
                return self._disarmed()

            spool_end = self._armed_at + self.spool_s
            if now < spool_end:
                # motors idle -> all spinning at the bench-tested minimum, no climb yet
                return dict(roll=RC_MID, pitch=RC_MID, throttle=self.min_flight_throttle,
                            yaw=RC_MID, arm=True)

        # ---------------- horizontal ----------------
        roll_off = pitch_off = 0.0
        xy_active = state in (M.STATE_NAVIGATE, M.STATE_HOVER, M.STATE_LAND)
        if xy_active:
            roll_off = self.sign_roll * self.pid_x.step(x, dt)
            pitch_off = self.sign_pitch * self.pid_y.step(y, dt)
        else:
            # TAKEOFF / DESCEND / SEARCH: level, no sideways commands
            self.pid_x.reset()
            self.pid_y.reset()

        # ---------------- vertical ----------------
        if landing:
            rate = self.descend_rate if state == M.STATE_DESCEND else self.land_rate
            self.alt_sp = max(self.alt_sp - rate * dt, -0.10)
        # else: HOVER / NAVIGATE / SEARCH hold the current alt_sp

        thr = self.hover_throttle + self.pid_z.step(self.alt_sp - z, dt)
        thr = _clamp(thr, self.min_flight_throttle, self.max_flight_throttle)

        if state == M.STATE_TAKEOFF:
            ramp = _clamp((now - spool_end) / self.takeoff_ramp_s, 0.0, 1.0)
            thr = self.min_flight_throttle + (thr - self.min_flight_throttle) * ramp

        return dict(
            roll=RC_MID + roll_off,
            pitch=RC_MID + pitch_off,
            throttle=thr,
            yaw=RC_MID,
            arm=True,
        )