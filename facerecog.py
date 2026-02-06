import cv2
face_cap = cv2.CascadeClassifier("/Users/tejaskatare/Desktop/face recognition /.venv/lib/python3.13/site-packages/cv2/data/haarcascade_frontalface_default.xml")
video_cap = cv2.VideoCapture(0)

while True:
    ret, video_data = video_cap.read()
    col = cv2.cvtColor(video_data, cv2.COLOR_BGR2GRAY)
    faces = face_cap.detectMultiScale(col,scaleFactor=1.1,minNeighbors=5,minSize=(30,30),flags=cv2.CASCADE_SCALE_IMAGE)
    for(X,Y,W,H) in faces:
        cv2.rectangle(video_data,(X,Y),(X+W,Y+H),(0,255,0),2)
    if not ret:
        print("Failed to capture video frame")
        break
    cv2.imshow("video_live", video_data)
    if cv2.waitKey(10) == ord("a"):  # Corrected method name
        break

video_cap.release()  # Moved outside the loop
cv2.destroyAllWindows()  # Added to close the OpenCV window