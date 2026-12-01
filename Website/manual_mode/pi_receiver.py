#!/usr/bin/env python3
"""
Raspberry Pi 5 side: WebSocket server -> MSP_SET_RAW_RC -> Betaflight FC over USB-C.

Install:
    pip install websockets pyserial
Run:
    python3 pi_receiver.py
(the user must be in the 'dialout' group:  sudo usermod -aG dialout $USER  then re-login)

Betaflight Configurator requirements:
    - Ports tab: nothing special (USB VCP already speaks MSP)
    - Configuration tab -> Receiver: set to "MSP" (Receiver Mode = RX_MSP)
    - Default channel map is AETR (1=Roll 2=Pitch 3=Throttle 4=Yaw 5=AUX1 ...)
    - Modes tab: set ARM to AUX1 range 1700-2100
"""
import asyncio
import json
import struct
import time

import serial
import websockets

# ---------------- config ----------------
SERIAL_PORT = "/dev/ttyACM0"   # check with: ls /dev/ttyACM*
BAUD = 115200                  # ignored by USB CDC, but required by pyserial
WS_HOST = "10.116.132.24"
WS_PORT = 8765
SEND_HZ = 50                   # MSP RC update rate
STALE_TIMEOUT = 0.5            # seconds without WS data -> stop sending (FC failsafe kicks in)
NUM_CHANNELS = 8

MSP_SET_RAW_RC = 200

# default / safe values: sticks centred, throttle low, everything disarmed
SAFE = [1500, 1500, 1000, 1500, 1000, 1000, 1000, 1000]

# ---------------- MSP v1 ----------------
def msp_v1_frame(cmd: int, payload: bytes = b"") -> bytes:
    size = len(payload)
    checksum = size ^ cmd
    for b in payload:
        checksum ^= b
    return b"$M<" + bytes([size, cmd]) + payload + bytes([checksum])


def rc_frame(channels):
    return msp_v1_frame(MSP_SET_RAW_RC, struct.pack(f"<{len(channels)}H", *channels))


# ---------------- shared state ----------------
state = {
    "channels": list(SAFE),
    "last_rx": 0.0,
}


def clamp(v):
    return max(1000, min(2000, int(v)))


def parse_message(raw):
    """Expect JSON: {"ch": [roll, pitch, throttle, yaw, aux1, aux2, aux3, aux4]}"""
    data = json.loads(raw)
    ch = data["ch"]
    if not isinstance(ch, list) or not (4 <= len(ch) <= 16):
        raise ValueError("bad channel list")
    ch = [clamp(v) for v in ch]
    # pad up to NUM_CHANNELS with safe values
    while len(ch) < NUM_CHANNELS:
        ch.append(SAFE[len(ch)] if len(ch) < len(SAFE) else 1000)
    return ch


# ---------------- websocket handler ----------------
async def ws_handler(ws):
    peer = ws.remote_address
    print(f"[ws] client connected: {peer}")
    try:
        async for raw in ws:
            try:
                state["channels"] = parse_message(raw)
                state["last_rx"] = time.monotonic()
            except (ValueError, KeyError, json.JSONDecodeError) as e:
                print(f"[ws] bad message ignored: {e}")
    except websockets.ConnectionClosed:
        pass
    finally:
        print(f"[ws] client disconnected: {peer}")
        # make sure we don't keep replaying the last values
        state["last_rx"] = 0.0


# ---------------- MSP sender loop ----------------
async def msp_loop(ser: serial.Serial):
    period = 1.0 / SEND_HZ
    was_active = False
    next_t = time.monotonic()
    while True:
        now = time.monotonic()
        active = (now - state["last_rx"]) < STALE_TIMEOUT
        if active:
            try:
                ser.write(rc_frame(state["channels"]))
                # drain FC replies so the buffer never fills
                if ser.in_waiting:
                    ser.read(ser.in_waiting)
            except serial.SerialException as e:
                print(f"[msp] serial error: {e}")
                await asyncio.sleep(1)
        if active != was_active:
            print("[msp] streaming RC" if active else
                  "[msp] link lost -> RC stream stopped (FC failsafe will engage)")
            was_active = active
        next_t += period
        await asyncio.sleep(max(0, next_t - time.monotonic()))


async def main():
    ser = serial.Serial(SERIAL_PORT, BAUD, timeout=0, write_timeout=0.1)
    print(f"[msp] opened {SERIAL_PORT}")
    async with websockets.serve(ws_handler, WS_HOST, WS_PORT):
        print(f"[ws] listening on ws://{WS_HOST}:{WS_PORT}")
        await msp_loop(ser)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nbye")
