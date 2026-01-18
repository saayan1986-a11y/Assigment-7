
import cv2 as cv
import numpy as np

IMAGE_PATH = "singlemarkersoriginal.jpg"  # change this

aruco = cv.aruco

marker_dict = aruco.getPredefinedDictionary(aruco.DICT_6X6_1000)

img = cv.imread(IMAGE_PATH)
if img is None:
    raise FileNotFoundError(f"Cannot read image: {IMAGE_PATH}")

gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

# --- Detect (new API if available, otherwise old API) ---
if hasattr(aruco, "ArucoDetector"):
    params = aruco.DetectorParameters()
    detector = aruco.ArucoDetector(marker_dict, params)
    marker_corners, marker_IDs, rejected = detector.detectMarkers(gray)
else:
    params = aruco.DetectorParameters_create()
    marker_corners, marker_IDs, rejected = aruco.detectMarkers(
        gray, marker_dict, parameters=params
    )
# --- Draw results ---
if marker_IDs is not None and len(marker_IDs) > 0:
    aruco.drawDetectedMarkers(img, marker_corners, marker_IDs)

    for ids, corners in zip(marker_IDs, marker_corners):
        corners = corners.reshape(4, 2).astype(int)
        top_left = corners[0]  # usual order: TL, TR, BR, BL

        cv.putText(
            img,
            f"id: {int(ids[0])}",
            (top_left[0], top_left[1] - 10),
            cv.FONT_HERSHEY_PLAIN,
            1.3,
            (200, 100, 0),
            2,
            cv.LINE_AA,
        )
else:
    print("No markers detected.")

cv.imshow("Detected ArUco", img)
cv.waitKey(0)
cv.destroyAllWindows()