import cv2
import datetime
import time
import os

# Create folder if it doesn't exist
os.makedirs("videos", exist_ok=True)

cap = cv2.VideoCapture(0)
ret, frame1 = cap.read()
ret, frame2 = cap.read()

fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = None
recording = False
last_motion_time = None
motion_timeout = 5  # seconds to wait after motion stops

while cap.isOpened():
    diff = cv2.absdiff(frame1, frame2)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
    dilated = cv2.dilate(thresh, None, iterations=3)
    contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    motion_detected = False

    for contour in contours:
        if cv2.contourArea(contour) < 1000:   # ignore small movements
            continue
        motion_detected = True
        (x, y, w, h) = cv2.boundingRect(contour)
        cv2.rectangle(frame1, (x, y), (x+w, y+h), (0, 255, 0), 2)

    current_time = time.time()

    if motion_detected:
        last_motion_time = current_time

        # Start video recording if not already started
        if not recording:
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            out = cv2.VideoWriter(f"videos/motion_{timestamp}.avi", fourcc, 20.0, (frame1.shape[1], frame1.shape[0]))
            print("🎥 Recording started")
            recording = True

    # Stop recording after motion_timeout seconds without motion
    if recording and last_motion_time and (current_time - last_motion_time > motion_timeout):
        out.release()
        out = None
        recording = False
        print("🎥 Motion stopped, video saved")

    if recording and out:
        out.write(frame1)

    cv2.imshow("Security Camera", frame1)
    frame1 = frame2
    ret, frame2 = cap.read()

    if cv2.waitKey(10) == ord('q'):
        break

cap.release()
if out:
    out.release()
cv2.destroyAllWindows()
