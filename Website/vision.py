"""
vision.py - ChArUco board detection and pose for the drone.

get_location() keeps the same return signature as before:
    found, x_err, y_err, z, rvec, tvec

x_err / y_err are the position of the TARGET point (a ChArUco corner ID, or the
board center when target_id is None) expressed in the CAMERA frame, in meters:
    x_err > 0  -> target is to the right of the optical axis
    y_err > 0  -> target is toward the bottom of the image
That is the frame the stick commands live in, so it stays correct when the drone
yaws relative to the board. Set legacy_error=True for the old formula.

Overlay drawn on the frame passed in (the same frame the MJPEG stream encodes):
    - every detected ChArUco corner with its ID
    - detected ArUco markers
    - the target corner highlighted (or projected from the pose if it is not
      currently detected), plus a line from the optical axis to it
    - detected corner count and reprojection error
"""
import os

import cv2
import cv2.aruco as aruco
import numpy as np

# BGR colors
C_CORNER = (255, 150, 0)    # detected corner
C_TARGET = (0, 0, 255)      # target corner, detected
C_PRED = (0, 255, 255)      # target corner, projected from pose
C_AXIS = (0, 255, 0)        # optical axis / principal point


def _put(frame, text, org, color, scale=0.45, thick=1):
    """Text with a dark outline so it stays readable on any background."""
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2,
                cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


class DroneVision:

    def __init__(self, calib_file="calibration.npz", legacy_error=False,
                 min_corners=6, max_reproj_px=3.0):
        # 1. Board Configuration - the printed A3 board, sizes MEASURED with a ruler.
        # Must be identical to calibrate_c270.py. A 5x5-square board has (5-1)*(5-1) = 16
        # interior corners (IDs 0..15). A 6x6-square board would have 25 (IDs 0..24).
        self.squares_x, self.squares_y = 5, 5
        self.square_length = 0.114  # 5.2 cm
        self.marker_length = 0.083  # 3.8 cm
        self.dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)

        self.legacy_error = legacy_error
        self.min_corners = min_corners        # fewer corners than this = no pose
        self.max_reproj_px = max_reproj_px    # worse reprojection RMS = reject the pose

        # 2. Initialize Board and Detector
        self.board = aruco.CharucoBoard(
            (self.squares_x, self.squares_y),
            self.square_length,
            self.marker_length,
            self.dictionary,
        )
        det_params = aruco.DetectorParameters()
        det_params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        charuco_params = aruco.CharucoParameters()
        charuco_params.tryRefineMarkers = True   # recover markers missed to blur/glare
        self.detector = aruco.CharucoDetector(self.board, charuco_params, det_params)

        # 3. Pre-calculate the 3D positions of all corners
        self.all_corners_3d = np.asarray(
            self.board.getChessboardCorners(), dtype=np.float32
        ).reshape(-1, 3)
        self.n_corners = len(self.all_corners_3d)
        self.board_center = self.all_corners_3d.mean(axis=0)

        # 4. Calibration Loading
        # Default placeholders (Standard 640x480 center)
        self.camera_matrix = np.array(
            [[800, 0, 320], [0, 800, 240], [0, 0, 1]], dtype=np.float32
        )
        self.dist_coeffs = np.zeros((5, 1), dtype=np.float32)

        if os.path.exists(calib_file):
            try:
                with np.load(calib_file) as data:
                    # Ensure float32 format for OpenCV C++ compatibility
                    self.camera_matrix = data["mtx"].astype(np.float32)
                    self.dist_coeffs = data["dist"].astype(np.float32)
                print(
                    f"✅ --- Successfully integrated calibration from {calib_file} ---"
                )
            except Exception as e:
                print(f"❌ --- Error loading calibration: {e} ---")
        else:
            print(
                "⚠️ --- WARNING: calibration.npz not found! Using generic defaults. ---"
            )

        # 5. Last-frame info (read by other modules / the UI if wanted)
        self.last_ids = []            # corner IDs detected in the last frame
        self.target_visible = False   # is the target corner itself detected right now?
        self.last_reproj = None       # reprojection RMS (px) of the last accepted pose
        self._warned_target = None

    # ------------------------------------------------------------------ pose
    def _estimate_pose(self, corners, ids):
        """Validated planar pose. Returns (rvec, tvec, rms_px) or None."""
        try:
            obj_pts, img_pts = self.board.matchImagePoints(corners, ids)
        except cv2.error:
            return None
        if obj_pts is None or img_pts is None:
            return None
        obj = np.asarray(obj_pts, dtype=np.float32).reshape(-1, 3)
        img = np.asarray(img_pts, dtype=np.float32).reshape(-1, 2)
        if len(obj) < self.min_corners:
            return None

        # Collinear corners (e.g. a single visible row) make the planar solver
        # return garbage / NaN. Require the points to spread in two directions.
        xy = obj[:, :2] - obj[:, :2].mean(axis=0)
        s = np.linalg.svd(xy, compute_uv=False)
        if s[0] < 1e-6 or s[1] / s[0] < 0.1:
            return None

        try:
            _n, rvecs, tvecs, _err = cv2.solvePnPGeneric(
                obj, img, self.camera_matrix, self.dist_coeffs,
                flags=cv2.SOLVEPNP_IPPE,
            )
        except cv2.error:
            return None

        # IPPE returns two candidate poses (planar ambiguity): keep the one that
        # reprojects best and sits in front of the camera.
        best = None
        for rv, tv in zip(rvecs, tvecs):
            if not (np.isfinite(rv).all() and np.isfinite(tv).all()):
                continue
            if tv[2][0] <= 0.05:
                continue
            proj, _ = cv2.projectPoints(obj, rv, tv, self.camera_matrix, self.dist_coeffs)
            rms = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
            if best is None or rms < best[2]:
                best = (rv, tv, rms)
        if best is None or best[2] > self.max_reproj_px:
            return None

        rv, tv, rms = best
        try:
            rv, tv = cv2.solvePnPRefineLM(
                obj, img, self.camera_matrix, self.dist_coeffs, rv.copy(), tv.copy()
            )
        except cv2.error:
            pass
        if not (np.isfinite(rv).all() and np.isfinite(tv).all()):
            return None
        return rv, tv, rms

    # --------------------------------------------------------------- drawing
    def _draw_corner_ids(self, frame, corners, ids, target_id):
        pts = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
        for (px, py), cid in zip(pts, ids):
            p = (int(round(px)), int(round(py)))
            if cid == target_id:
                cv2.circle(frame, p, 10, C_TARGET, 2, cv2.LINE_AA)
                cv2.circle(frame, p, 2, C_TARGET, -1, cv2.LINE_AA)
                _put(frame, f"{cid} TARGET", (p[0] + 8, p[1] - 8), C_TARGET, 0.5, 2)
            else:
                cv2.circle(frame, p, 4, C_CORNER, 1, cv2.LINE_AA)
                _put(frame, str(cid), (p[0] + 5, p[1] - 5), C_CORNER)

    def _draw_target_projection(self, frame, point3d, rvec, tvec, target_id, detected):
        """Project the target point into the image and draw a line from the optical axis."""
        try:
            img_pt, _ = cv2.projectPoints(
                point3d.reshape(1, 3), rvec, tvec, self.camera_matrix, self.dist_coeffs
            )
        except cv2.error:
            return
        tx, ty = (float(v) for v in img_pt.reshape(2))
        if not (np.isfinite(tx) and np.isfinite(ty)) or abs(tx) > 1e5 or abs(ty) > 1e5:
            return
        t = (int(round(tx)), int(round(ty)))
        c = (int(round(float(self.camera_matrix[0, 2]))),
             int(round(float(self.camera_matrix[1, 2]))))

        cv2.drawMarker(frame, c, C_AXIS, cv2.MARKER_CROSS, 16, 1, cv2.LINE_AA)
        cv2.line(frame, c, t, C_PRED, 1, cv2.LINE_AA)
        if not detected:   # detected corners already got their ring in _draw_corner_ids
            cv2.drawMarker(frame, t, C_PRED, cv2.MARKER_TILTED_CROSS, 18, 2, cv2.LINE_AA)
            label = "CENTER" if target_id is None else f"{target_id} (proj)"
            _put(frame, label, (t[0] + 10, t[1] - 10), C_PRED, 0.5, 2)

    def _draw_hud(self, frame, n, rms):
        h = frame.shape[0]
        txt = f"corners {n}/{self.n_corners}"
        if rms is not None:
            txt += f"  reproj {rms:.2f}px"
        _put(frame, txt, (10, h - 12), (255, 255, 255), 0.5, 1)

    # ------------------------------------------------------------------ main
    def get_location(self, frame, target_id=None, draw_axes=True, draw_ids=True):
        """Pose relative to the board. Returns (found, x_err, y_err, z, rvec, tvec)."""
        fail = (False, 0.0, 0.0, 0.0, None, None)
        self.last_ids = []
        self.target_visible = False
        self.last_reproj = None

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, marker_corners, marker_ids = self.detector.detectBoard(gray)

        if draw_ids and marker_ids is not None and len(marker_ids) > 0:
            try:
                aruco.drawDetectedMarkers(frame, marker_corners, None, (0, 200, 0))  # outlines only: IDs would clash with corner IDs
            except cv2.error:
                pass

        n = 0 if ids is None else len(ids)
        if n == 0:
            if draw_ids:
                self._draw_hud(frame, 0, None)
            return fail

        ids_flat = np.asarray(ids).reshape(-1).astype(int)
        self.last_ids = ids_flat.tolist()

        # resolve the target: a valid corner ID, otherwise the board center
        valid_target = target_id is not None and 0 <= target_id < self.n_corners
        if target_id is not None and not valid_target and self._warned_target != target_id:
            print(f"⚠️ --- Target ID {target_id} is not a corner of this board "
                  f"(valid: 0..{self.n_corners - 1}). Using board center. ---")
            self._warned_target = target_id
        self.target_visible = bool(valid_target and target_id in self.last_ids)

        if draw_ids:
            self._draw_corner_ids(frame, corners, ids_flat, target_id if valid_target else None)

        pose = self._estimate_pose(corners, ids) if n >= self.min_corners else None
        if pose is None:
            if draw_ids:
                self._draw_hud(frame, n, None)
            return fail

        rvec, tvec, rms = pose
        self.last_reproj = rms

        point = self.all_corners_3d[target_id] if valid_target else self.board_center

        if self.legacy_error:
            if valid_target:
                cx, cy = float(point[0]), float(point[1])
            else:
                cx = ((self.squares_x - 1) * self.square_length) / 2
                cy = ((self.squares_y - 1) * self.square_length) / 2
            x_err = float(tvec[0][0]) - cx
            y_err = float(tvec[1][0]) - cy
        else:
            R, _ = cv2.Rodrigues(rvec)
            target_cam = R @ point.astype(np.float64) + tvec.reshape(3).astype(np.float64)
            x_err, y_err = float(target_cam[0]), float(target_cam[1])

        z_alt = float(tvec[2][0])
        if not (np.isfinite(x_err) and np.isfinite(y_err) and np.isfinite(z_alt)):
            return fail

        if draw_ids:
            if draw_axes:
                try:
                    cv2.drawFrameAxes(frame, self.camera_matrix, self.dist_coeffs,
                                      rvec, tvec, 0.1)
                except cv2.error:
                    pass
            self._draw_target_projection(frame, point, rvec, tvec,
                                         target_id if valid_target else None,
                                         self.target_visible)
            self._draw_hud(frame, n, rms)

        return True, x_err, y_err, z_alt, rvec, tvec

    def save_board_image(
        self, filename="charuco_board.png", width=2000, height=2000
    ):
        """Generates a high-resolution PNG of the ChArUco board for printing."""
        board_img = self.board.generateImage(
            (width, height), marginSize=50, borderBits=1
        )
        cv2.imwrite(filename, board_img)
        print(
            f"Board image saved as {filename}. Print this at 100% scale (no 'fit to page')."
        )