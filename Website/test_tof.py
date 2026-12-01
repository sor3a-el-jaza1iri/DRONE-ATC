#!/usr/bin/env python3
"""TOF400C (VL53L1X) test script for Raspberry Pi 5.

Install:  pip install vl53l1x smbus2
Check:    i2cdetect -y 1   (should show 29)
Run:      python3 tof400c_test.py
"""
import time
import VL53L1X

I2C_BUS = 1
I2C_ADDR = 0x29
# 1 = short (~1.3 m, best in light), 2 = medium (~3 m), 3 = long (~4 m, best in dark)
RANGE_MODE = 3

tof = VL53L1X.VL53L1X(i2c_bus=I2C_BUS, i2c_address=I2C_ADDR)
tof.open()
tof.start_ranging(RANGE_MODE)

print("Reading distance... Ctrl+C to stop")
try:
    while True:
        mm = tof.get_distance()
        if mm > 0:
            print(f"Distance: {mm:5d} mm  ({mm / 10:.1f} cm)")
        else:
            print("No valid reading (out of range or no target)")
        time.sleep(0.1)
except KeyboardInterrupt:
    pass
finally:
    tof.stop_ranging()
    tof.close()
    print("Stopped.")