# test_prox.py
import time
from proximity import ProximitySensor

prox = ProximitySensor(mount_offset=0.0)
try:
    while True:
        print(prox.get())
        time.sleep(0.2)
except KeyboardInterrupt:
    prox.close()