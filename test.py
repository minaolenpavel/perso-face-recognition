import cv2
import face_recognition

# Load my face
known_image = face_recognition.load_image_file("test.png")
known_encoding = face_recognition.face_encodings(known_image)[0]

# Open the default camera
cam = cv2.VideoCapture(0)

while True:
    ret, frame = cam.read()
    if not ret:
        break

    # Mirror the frame (optional)
    frame = cv2.flip(frame, 1)

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect faces
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

    for face_encoding, (top, right, bottom, left) in zip(face_encodings, face_locations):
        # Compare faces
        matches = face_recognition.compare_faces([known_encoding], face_encoding)
        distance = face_recognition.face_distance([known_encoding], face_encoding)[0]

        # Convert distance to confidence %
        confidence = max(0, min(1, 1 - distance))  # simple 0–1 scale
        confidence_percent = confidence * 100

        if matches[0]:
            label = f"Paul ({confidence_percent:.1f}%)"
            cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        else:
            label = f"Unknown ({confidence_percent:.1f}%)"
            cv2.putText(frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    # Draw rectangles around faces
    for (top, right, bottom, left) in face_locations:
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

    # Show the frame
    cv2.imshow('Face Recognition', frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
