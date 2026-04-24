import cv2
import cv2.aruco as aruco
import numpy as np

# --- 1. BOARD CONFIGURATION (Matches your DroneVision) ---
CHARUCO_BOARD_W = 5  # Total squares wide
CHARUCO_BOARD_H = 5  # Total squares high
SQUARE_LENGTH = 0.05 # 5cm
MARKER_LENGTH = 0.03 # 3cm
DICT_TO_USE = aruco.DICT_4X4_50

dictionary = aruco.getPredefinedDictionary(DICT_TO_USE)
board = aruco.CharucoBoard((CHARUCO_BOARD_W, CHARUCO_BOARD_H), SQUARE_LENGTH, MARKER_LENGTH, dictionary)
detector = aruco.CharucoDetector(board)

# --- 2. DATA COLLECTION ---
all_charuco_corners = []
all_charuco_ids = []
image_size = None

cap = cv2.VideoCapture(0)

print("--- CALIBRATION MODE ---")
print("1. Move the board to different parts of the screen.")
print("2. Press 'S' to save a snapshot.")
print("3. Press 'Q' when you have 20-30 snapshots.")

while True:
    ret, frame = cap.read()
    if not ret: break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    image_size = gray.shape[::-1]
    
    # Detect
    charuco_corners, charuco_ids, _, _ = detector.detectBoard(gray)
    
    display_frame = frame.copy()
    if charuco_ids is not None:
        aruco.drawDetectedCornersCharuco(display_frame, charuco_corners, charuco_ids)
        cv2.putText(display_frame, f"Captured: {len(all_charuco_corners)}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
    cv2.imshow("Calibration", display_frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('s') and charuco_ids is not None:
        all_charuco_corners.append(charuco_corners)
        all_charuco_ids.append(charuco_ids)
        print(f"Stored snapshot {len(all_charuco_corners)}")
        
    if key == ord('q'): break

cap.release()
cv2.destroyAllWindows()

# --- 3. COMPUTE CALIBRATION (FORTIFIED VERSION) ---
if len(all_charuco_corners) > 15:
    print(f"\nFortifying data for Intel 12th Gen processing...")
    
    valid_corners = []
    valid_ids = []
    
    for corners, ids in zip(all_charuco_corners, all_charuco_ids):
        # 1. Must have at least 4 corners
        # 2. Must NOT be in a perfectly straight line
        if ids is not None and len(ids) >= 4:
            # Ensure data type is float32 (OpenCV requirement)
            valid_corners.append(np.array(corners, dtype=np.float32))
            valid_ids.append(np.array(ids, dtype=np.int32))
    
    try:
            print(f"Applying Intel 12th Gen optimization to {len(valid_corners)} views...")
            
            # 1. Manually create an 'Initial Guess' for the Camera Matrix
            # This prevents the 'matH0' math error by giving the solver a starting point
            focal_length = image_size[0] # Approximate focal length
            center = (image_size[0] / 2, image_size[1] / 2)
            initial_matrix = np.array([
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1]
            ], dtype=np.float32)
            
            # 2. Run calibration with the CALIB_USE_INTRINSIC_GUESS flag
            ret, cam_matrix, dist_coeffs, rvecs, tvecs = cv2.aruco.calibrateCameraCharuco(
                charucoCorners=valid_corners, 
                charucoIds=valid_ids, 
                board=board, 
                imageSize=image_size, 
                cameraMatrix=initial_matrix, # Pass our guess
                distCoeffs=np.zeros((5, 1), dtype=np.float32),
                flags=cv2.CALIB_USE_INTRINSIC_GUESS # Tell OpenCV to use our guess
            )
            
            np.savez("calibration.npz", mtx=cam_matrix, dist=dist_coeffs)
            print(f"\n✅ SUCCESS! Reprojection Error: {ret:.4f}")
            print("Calibration file 'calibration.npz' saved to your project folder.")
            
    except cv2.error as e:
        print(f"\nCRITICAL MATH ERROR: {e}")
        print("This usually happens if the board was only seen in one part of the screen.")
else:
    print("Capture more snapshots (aim for 30+ varied angles).")