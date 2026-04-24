import serial
import struct
import time

# --- CONFIGURATION ---
PORT = 'COM4'
BAUD = 115200

try:
    ser = serial.Serial(PORT, BAUD, timeout=0.05)
    # 1. CRITICAL: Clear the buffer of any old "garbage" from previous runs
    ser.reset_input_buffer()
    time.sleep(2) 
    print(f"--- Connected to {PORT} | Streaming Telemetry ---")
except Exception as e:
    print(f"Connection Error: {e}")
    exit()

while True:
    try:
        # 2. We only proceed if there is enough data for at least one packet
        if ser.in_waiting >= 7:
            # Look for the Start Byte 0x02
            raw_byte = ser.read(1)
            
            if raw_byte == b'\x02':
                # Read the next 6 bytes (4 for float, 1 for flag, 1 for end)
                payload = ser.read(6)
                
                if len(payload) == 6:
                    # Unpack the binary data
                    # <f = float (4 bytes), B = unsigned char (1 byte), B = end byte (1 byte)
                    z_prox, landed_flag, end_check = struct.unpack('<fBB', payload)

                    # 3. Verify the end byte to ensure data wasn't shifted
                    if end_check == 0x03:
                        print(f"Z: {z_prox:>6.2f} cm | Landed: {str(bool(landed_flag)):<5}")
                    else:
                        # If we get a mismatch, the "stream" is misaligned. 
                        # We skip this cycle to let the next 0x02 align us.
                        pass
        
        # Small sleep to prevent CPU 100% usage, but fast enough for "real-time"
        time.sleep(0.01)

    except Exception as e:
        print(f"\nStream Interrupted: {e}")
        break

ser.close()