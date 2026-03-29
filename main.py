
import cv2
import numpy as np
import HandTrackingModule as htm
import time
import pyautogui

##########################
wCam, hCam = 640, 480
frameR = 100               # Frame Reduction
smoothening = 5
#########################

pTime = 0
plocX, plocY = 0, 0
clocX, clocY = 0, 0

cap = cv2.VideoCapture(0)  # Use 1 if your phone camera is index 1
cap.set(3, wCam)
cap.set(4, hCam)

detector = htm.handDetector(maxHands=1)
wScr, hScr = pyautogui.size()   # Get screen size

# State for mouse button
mouse_down = False

while True:
    success, img = cap.read()
    if not success:
        break

    img = detector.findHands(img)
    lmList, bbox = detector.findPosition(img)

    if len(lmList) != 0:
        # Thumb tip (4), index tip (8), middle tip (12)
        x1, y1 = lmList[8][1], lmList[8][2]        # index
        x_thumb, y_thumb = lmList[4][1], lmList[4][2]  # thumb
        x2, y2 = lmList[12][1], lmList[12][2]      # middle (for moving mode)

        fingers = detector.fingersUp()

        # Draw active area rectangle
        cv2.rectangle(img, (frameR, frameR), (wCam - frameR, hCam - frameR),
                      (255, 0, 255), 2)

        # ---------- Moving mode (only index finger up) ----------
        if len(fingers) >= 3 and fingers[1] == 1 and fingers[2] == 0:
            # Map coordinates to screen
            x3 = np.interp(x1, (frameR, wCam - frameR), (0, wScr))
            y3 = np.interp(y1, (frameR, hCam - frameR), (0, hScr))

            # Smooth movement
            clocX = plocX + (x3 - plocX) / smoothening
            clocY = plocY + (y3 - plocY) / smoothening

            # Move mouse (mirror X because camera is flipped)
            pyautogui.moveTo(wScr - clocX, clocY)
            cv2.circle(img, (x1, y1), 15, (255, 0, 255), cv2.FILLED)
            plocX, plocY = clocX, clocY

        # ---------- Pinch detection for mouse button ----------
        # Distance between thumb and index
        length = detector.findDistance(4, 8, img, draw=False)[0]

        # Visual feedback: draw line and circles when pinched
        if length < 30:
            cv2.line(img, (x_thumb, y_thumb), (x1, y1), (0, 255, 0), 3)
            cv2.circle(img, (x_thumb, y_thumb), 15, (0, 255, 0), cv2.FILLED)
            cv2.circle(img, (x1, y1), 15, (0, 255, 0), cv2.FILLED)

            if not mouse_down:
                # Press left button down
                pyautogui.mouseDown(button='left')
                mouse_down = True
        else:
            if mouse_down:
                # Release left button
                pyautogui.mouseUp(button='left')
                mouse_down = False

    # FPS display
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime
    cv2.putText(img, str(int(fps)), (20, 50), cv2.FONT_HERSHEY_PLAIN, 3,
                (255, 0, 0), 3)

    cv2.imshow("Image", img)
    key = cv2.waitKey(1)

    if key == ord('q'):
        break

# Release mouse button if still pressed
if mouse_down:
    pyautogui.mouseUp(button='left')

cap.release()
cv2.destroyAllWindows()