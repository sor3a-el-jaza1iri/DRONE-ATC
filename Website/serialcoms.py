import serial
import struct
import time

class SerialCom:

    def __init__(self):
        try:
            # Set to COM4 with a short timeout for responsive reading
            self.ser = serial.Serial('COM4', 115200, timeout=0.05)
            # Clear any garbage in the buffer from previous sessions
            self.ser.reset_input_buffer()
            time.sleep(2) 
            print("Connected to COM4")
        except Exception as e:
            self.ser = None
            print(f"Error: {e}")
            exit()

    def send_state(self, state, x, y, z):
        """Sends control state and coordinates to the ESP32/Arduino."""
        if self.ser is not None:
            try:
                # [Start(0x02), State(B), X(f), Y(f), Z(f), End(0x03)]
                packet = struct.pack('<BBfffB', 0x02, state, x, y, z, 0x03)
                self.ser.write(packet)
                print(f"Sent state: {state}, x: {x:.2f}, y: {y:.2f}, z: {z:.2f}")
            except Exception as e:
                print(f"Serial Write Error: {e}")

    def receive_telemetry(self):
        """
        Reads telemetry from ESP32. 
        Expected Packet: [0x02, float(4 bytes), flag(1 byte), 0x03]
        Total packet size: 7 bytes.
        """
        if self.ser is None:
            return None, None

        try:
            # Check if at least one full packet is waiting
            while self.ser.in_waiting >= 7:
                # 1. Scan for the Start Byte (0x02)
                if self.ser.read(1) == b'\x02':
                    # 2. Read the remaining 6 bytes of the packet
                    data = self.ser.read(6)
                    
                    if len(data) < 6:
                        continue 

                    # 3. Unpack: float (4), flag (1), end_byte (1)
                    z_prox, landed_flag, end_byte = struct.unpack('<fBB', data)

                    # 4. Verify integrity with the End Byte
                    if end_byte == 0x03:
                        #convert z_prox from cm to m and return with landed status
                        return round(z_prox/100, 2), bool(landed_flag)
                    else:
                        # Out of sync: Reset buffer to clear shifted data
                        self.ser.reset_input_buffer()
                        print("Malformed packet: End byte mismatch. Resyncing...")
                
        except Exception as e:
            print(f"Serial Read Error: {e}")
        
        return None, None

    def close(self):
        """Safely close the serial port."""
        if self.ser:
            self.ser.close()
            print("Serial connection closed.")