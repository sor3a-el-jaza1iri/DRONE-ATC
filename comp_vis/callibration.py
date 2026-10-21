import cv2
import cv2.aruco as aruco
import numpy as np

# --- 1. BOARD CONFIGURATION (Upgraded to 4x4 for A4: 9 interior corners) ---
CHARUCO_BOARD_W = 2 
CHARUCO_BOARD_H = 2 
SQUARE_LENGTH = 0.08 # 40mm squares
MARKER_LENGTH = 0.06 # 30mm markers
DICT_TO_USE = aruco.DICT_6X6_250

dictionary = aruco.getPredefinedDictionary(DICT_TO_USE)
board = aruco.CharucoBoard((CHARUCO_BOARD_W, CHARUCO_BOARD_H), SQUARE_LENGTH, MARKER_LENGTH, dictionary)
detector = aruco.CharucoDetector(board)

# --- 2. DATA COLLECTION ---
all_charuco_corners = []
all_charuco_ids = []
image_size = None

# Open camera with explicit backend and force fast MJPG formatting
cap = cv2.VideoCapture(1, cv2.CAP_MSMF) # Use cv2.CAP_V4L2 if on Linux/Raspberry Pi
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("--- C270 CALIBRATION MODE ---")
print("1. Move the 4x4 board across the screen.")
print("2. Wait for the top-left indicator to show 'SAFE TO CAPTURE' (Green).")
print("3. Press 'S' to save snapshots (aim for 25-30). Press 'Q' when done.")

while True:
    ret, frame = cap.read()
    if not ret: break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    image_size = gray.shape[::-1]
    
    charuco_corners, charuco_ids, marker_corners, marker_ids = detector.detectBoard(gray)
    
    display_frame = frame.copy()
    
    # Draw detected ArUco markers and ChArUco corners
    if marker_ids is not None and len(marker_ids) > 0:
        aruco.drawDetectedMarkers(display_frame, marker_corners, marker_ids)
    
    n_corners = 0 if charuco_ids is None else len(charuco_ids)
    if n_corners > 0:
        try:
            aruco.drawDetectedCornersCharuco(display_frame, charuco_corners, charuco_ids)
        except cv2.error:
            pass

    # --- SAFETY INDICATOR (Top-Left) ---
    # OpenCV requires at least 4 points per view to calibrate successfully
    is_safe = n_corners >= 4
    status_text = "SAFE TO CAPTURE (Press 'S')" if is_safe else f"NEED MORE CORNERS ({n_corners}/4)"
    status_color = (0, 255, 0) if is_safe else (0, 0, 255) # Green if safe, Red if not
    
    # Draw indicator background box & text
    cv2.rectangle(display_frame, (10, 10), (520, 95), (30, 30, 30), -1)
    cv2.rectangle(display_frame, (10, 10), (520, 95), status_color, 2)
    cv2.putText(display_frame, status_text, (20, 45), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2, cv2.LINE_AA)
    cv2.putText(display_frame, f"Saved Snapshots: {len(all_charuco_corners)} / 25", (20, 78), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        
    cv2.imshow("C270 Calibration", display_frame)
    
    key = cv2.waitKey(1) & 0xFF
    # Only allow saving if it's safe (>= 4 corners)
    if key == ord('s'):
        if is_safe:
            all_charuco_corners.append(charuco_corners)
            all_charuco_ids.append(charuco_ids)
            print(f"✅ Stored snapshot {len(all_charuco_corners)}")
        else:
            print(f"⚠️ Cannot save! Frame only has {n_corners} corners (minimum 4 required).")
        
    if key == ord('q'): break

cap.release()
cv2.destroyAllWindows()

# --- 3. COMPUTE CALIBRATION ---
if len(all_charuco_corners) >= 15:
    print(f"\nProcessing calibration for Logitech C270 ({image_size[0]}x{image_size[1]})...")
    
    all_obj_points = []
    all_img_points = []
    
    for corners, ids in zip(all_charuco_corners, all_charuco_ids):
        if ids is not None and len(ids) >= 4:
            obj_pts, img_pts = board.matchImagePoints(corners, ids)
            if obj_pts is not None and img_pts is not None and len(obj_pts) >= 4:
                all_obj_points.append(np.array(obj_pts, dtype=np.float32))
                all_img_points.append(np.array(img_pts, dtype=np.float32))
    
    try:
        focal_length = image_size[0] 
        center = (image_size[0] / 2, image_size[1] / 2)
        initial_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float32)
        
        ret, cam_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            objectPoints=all_obj_points,
            imagePoints=all_img_points,
            imageSize=image_size,
            cameraMatrix=initial_matrix,
            distCoeffs=np.zeros((5, 1), dtype=np.float32),
            flags=cv2.CALIB_USE_INTRINSIC_GUESS
        )
        
        np.savez("calibration.npz", mtx=cam_matrix, dist=dist_coeffs)
        print(f"\n✅ SUCCESS! Reprojection Error: {ret:.4f}")
        print("Calibration file 'calibration.npz' saved successfully.")
            
    except cv2.error as e:
        print(f"\nCRITICAL MATH ERROR: {e}")
else:
    print("Capture more snapshots (aim for 20-30 varied angles where indicator is green).")