import numpy as np
import cv2

# Load camera calibration data
data = np.load('camera_calib.npz')
mtx = data['mtx']
dist = data['dist']

# Load one checkerboard image for overlay
img = cv2.imread('images/Photo on 11-12-25 at 8.31 PM #6.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
chessboard_size = (7, 7)  # For 8x8 squares
ret, corners = cv2.findChessboardCorners(gray, chessboard_size, None)

if ret:
    # Prepare 3D object points (0,0,0), (1,0,0), ..., (6,6,0)
    objp = np.zeros((chessboard_size[0]*chessboard_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)

    # Find the rotation and translation of the checkerboard
    retval, rvec, tvec = cv2.solvePnP(objp, corners, mtx, dist)

    # Define the cube 3D coordinates (in same units as chessboard squares)
    square_size = 1  # if squares are 1x1 units. Adjust as needed.
    cube = np.array([
        [0, 0, 0], [0, 0, -square_size], [square_size, 0, -square_size], [square_size, 0, 0],
        [0, square_size, 0], [0, square_size, -square_size], [square_size, square_size, -square_size], [square_size, square_size, 0]
    ], dtype=np.float32)

    # Project cube points to image plane
    imgpts, _ = cv2.projectPoints(cube, rvec, tvec, mtx, dist)
    imgpts = np.int32(imgpts).reshape(-1, 2)

    # Draw cube edges on image
    def draw_cube(img, imgpts):
        # draw bottom face
        img = cv2.drawContours(img, [imgpts[:4]], -1, (0, 255, 0), -3)
        # pillars
        for i, j in zip(range(4), range(4, 8)):
            img = cv2.line(img, tuple(imgpts[i]), tuple(imgpts[j]), (255, 0, 0), 3)
        # top face
        img = cv2.drawContours(img, [imgpts[4:]], -1, (0, 0, 255), 3)
        return img

    output_img = draw_cube(img, imgpts)
    cv2.imwrite('ar_overlay.png', output_img)
    print("AR overlay saved as ar_overlay.png")
else:
    print("Chessboard corners not detected. Check your image and grid size.")

