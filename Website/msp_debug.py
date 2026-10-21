"""
motor_test.py - spin each motor for 1 second, one at a time, via MSP_SET_MOTOR.

    python3 motor_test.py /dev/ttyACM0            # motors 1-4, low power
    python3 motor_test.py /dev/ttyACM0 --motor 2  # just motor 2
    python3 motor_test.py /dev/ttyACM0 --power 1150

*** PROPELLERS MUST BE REMOVED. *** The FC stays DISARMED the whole time (the ARM
switch is never raised); this is the same command as the Configurator Motors tab.
Close Betaflight Configurator first. Ctrl+C stops all motors immediately.

Betaflight numbers motors M1..M4 as in the Configurator Motors-tab diagram
(default quad-X: M1 rear-right, M2 front-right, M3 rear-left, M4 front-left).
"""
import struct
import sys
import time

import serial

from flight_link import MSPLink, SAFE_RC

MSP_SET_RAW_RC, MSP_SET_MOTOR = 200, 214
STOP = 1000
NUM_MOTORS = 4

port = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else None
if not port:
    sys.exit(__doc__)


def arg(name, default):
    return int(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


power = arg("--power", 1100)          # 1000 = stopped, ~1100 is a gentle spin
only = arg("--motor", 0)              # 0 = all
if not 1050 <= power <= 1300:
    sys.exit("--power must be between 1050 and 1300 for this test")

print("!! Remove ALL propellers before continuing. !!")
if input("Type  PROPS OFF  to confirm: ").strip() != "PROPS OFF":
    sys.exit("Aborted.")

ser = serial.Serial(port, 115200, timeout=0)


def tick(motors):
    """One 20 ms cycle: keep the RC stream alive (disarmed) and set motor values."""
    ser.write(MSPLink.build_frame(MSP_SET_RAW_RC, struct.pack("<8H", *SAFE_RC)))
    vals = list(motors) + [STOP] * (8 - len(motors))
    ser.write(MSPLink.build_frame(MSP_SET_MOTOR, struct.pack("<8H", *vals)))
    ser.read(512)                      # drain replies
    time.sleep(0.02)


def run(motors, seconds):
    end = time.time() + seconds
    while time.time() < end:
        tick(motors)


try:
    run([STOP] * NUM_MOTORS, 1.0)      # settle with everything stopped
    for m in range(1, NUM_MOTORS + 1):
        if only and m != only:
            continue
        print("Motor %d at %d for 1 s ..." % (m, power))
        vals = [STOP] * NUM_MOTORS
        vals[m - 1] = power
        run(vals, 1.0)
        run([STOP] * NUM_MOTORS, 1.0)  # 1 s pause between motors
    print("Done.")
finally:
    for _ in range(25):                # always end with every motor stopped
        tick([STOP] * NUM_MOTORS)
    ser.close()