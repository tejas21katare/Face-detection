import cv2

# Load the Haar Cascade for face detection
face_cap = cv2.CascadeClassifier("/Library/Frameworks/Python.framework/Versions/<version>/lib/python<version>/site-packages/cv2/data/haarcascade_frontalface_default.xml")
if face_cap.empty():
    print("Error: Could not load cascade classifier. Check the file path.")
    exit()

# Initialize video capture
video_cap = cv2.VideoCapture(0)
if not video_cap.isOpened():
    print("Error: Could not open camera.")
    exit()

while True:
    # Read a frame from the video capture
    ret, video_data = video_cap.read()
    if not ret:
        print("Failed to capture video frame")
        break

    # Convert the frame to grayscale
    col = cv2.cvtColor(video_data, cv2.COLOR_BGR2GRAY)

    # Detect faces in the frame
    faces = face_cap.detectMultiScale(
        col, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30), flags=cv2.CASCADE_SCALE_IMAGE
    )

    # Draw rectangles around detected faces
    for (X, Y, W, H) in faces:
        cv2.rectangle(video_data, (X, Y), (X + W, Y + H), (0, 255, 0), 2)

    # Display the video feed with detected faces
    cv2.imshow("video_live", video_data)

    # Break the loop if the 'a' key is pressed
    if cv2.waitKey(10) == ord("a"):
        break

# Release resources and close windows
video_cap.release()
cv2.destroyAllWindows()