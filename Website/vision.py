import cv2
import cv2.aruco as aruco
import numpy as np
import os

class DroneVision:
    def __init__(self, calib_file="calibration.npz"):
        # 1. Board Configuration
        self.squares_x, self.squares_y = 5, 5
        self.square_length = 0.05   # 5cm
        self.marker_length = 0.03   # 3cm
        self.dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
        
        # 2. Initialize Board and Detector
        self.board = aruco.CharucoBoard(
            (self.squares_x, self.squares_y), 
            self.square_length, 
            self.marker_length, 
            self.dictionary
        )
        self.detector = aruco.CharucoDetector(self.board)
        
        # 3. Pre-calculate the 3D positions of all corners
        self.all_corners_3d = self.board.getChessboardCorners()

        # 4. Calibration Loading
        # Default placeholders (Standard 640x480 center)
        self.camera_matrix = np.array([[800, 0, 320], [0, 800, 240], [0, 0, 1]], dtype=np.float32)
        self.dist_coeffs = np.zeros((5, 1), dtype=np.float32)

        if os.path.exists(calib_file):
            try:
                with np.load(calib_file) as data:
                    # Ensure they are float32 for OpenCV compatibility
                    self.camera_matrix = data['mtx'].astype(np.float32)
                    self.dist_coeffs = data['dist'].astype(np.float32)
                print(f"✅ --- Successfully integrated calibration from {calib_file} ---")
            except Exception as e:
                print(f"❌ --- Error loading calibration: {e} ---")
        else:
            print("⚠️ --- WARNING: calibration.npz not found! Using generic defaults. ---")

    def get_location(self, frame, target_id=None, draw_axes=True):
        """
        Calculates pose relative to the board using your calibrated parameters.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        charuco_corners, charuco_ids, _, _ = self.detector.detectBoard(gray)
        
        if charuco_ids is not None and len(charuco_ids) >= 4:
            # Draw detected corners for feedback
            aruco.drawDetectedCornersCharuco(frame, charuco_corners, charuco_ids, (255, 0, 0))

            # Match points
            obj_pts, img_pts = self.board.matchImagePoints(charuco_corners, charuco_ids)
            
            # solvePnP uses your calibrated matrix to find the board's pose
            success, rvec, tvec = cv2.solvePnP(
                obj_pts, img_pts, 
                self.camera_matrix, 
                self.dist_coeffs, 
                flags=cv2.SOLVEPNP_IPPE
            )
            
            if success:
                # --- NEW: VISUAL VALIDATION ---
                # This draws a 3D axis (10cm long) at the board's origin
                if draw_axes:
                    cv2.drawFrameAxes(frame, self.camera_matrix, self.dist_coeffs, rvec, tvec, 0.1)

                # Error calculation logic
                if target_id is not None and 0 <= target_id < len(self.all_corners_3d):
                    target_local_xyz = self.all_corners_3d[target_id]
                    x_err = tvec[0][0] - target_local_xyz[0]
                    y_err = tvec[1][0] - target_local_xyz[1]
                else:
                    # Default: Center of the 5x5 board
                    center_x = ((self.squares_x - 1) * self.square_length) / 2
                    center_y = ((self.squares_y - 1) * self.square_length) / 2
                    x_err = tvec[0][0] - center_x
                    y_err = tvec[1][0] - center_y
                
                z_alt = tvec[2][0] 
                return True, x_err, y_err, z_alt, rvec, tvec
        
        return False, 0.0, 0.0, 0.0, None, None


    def save_board_image(self, filename="charuco_board.png", width=2000, height=2000):
        """
        Generates a high-resolution PNG of the ChArUco board for printing.
        """
        board_img = self.board.generateImage((width, height), marginSize=50, borderBits=1)
        cv2.imwrite(filename, board_img)
        print(f"Board image saved as {filename}. Print this at 100% scale (no 'fit to page').")

