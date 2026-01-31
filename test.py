import cv2
import face_recognition
import numpy as np
import os
import utils
import time
import math

def face_distance_to_conf(face_distance, face_match_threshold=0.6):
    if face_distance > face_match_threshold:
        # Distance is high (bad match), scale it between 0% and 50%
        range_val = (1.0 - face_match_threshold)
        linear_val = (1.0 - face_distance) / (range_val * 2.0)
        return max(0, linear_val)
    else:
        # Distance is low (good match), use an S-curve to boost confidence
        range_val = face_match_threshold
        linear_val = 1.0 - (face_distance / (range_val * 2.0))
        # This formula curves the result so a distance of 0.3 feels like ~90%
        return pow((linear_val - 0.5) * 2, 0.2)

def load_known_encodings():
    encodings = []
    for filename in os.listdir("paul"):
        image = face_recognition.load_image_file(f"paul/{filename}")
        face_encs = face_recognition.face_encodings(image)

    if len(face_encs) == 1:
        encodings.append(face_encs[0])
    return np.mean(encodings, axis=0)

# Load my face
known_encoding = load_known_encodings()

# Open the default camera
cam = cv2.VideoCapture(0)

hide_rectangle = False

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

    display_frame = frame.copy()
    for face_encoding, (top, right, bottom, left) in zip(face_encodings, face_locations):
        # Compare faces
        matches = face_recognition.compare_faces([known_encoding], face_encoding)
        distance = face_recognition.face_distance([known_encoding], face_encoding)[0]

        # Convert distance to confidence %
        confidence = face_distance_to_conf(distance)
        #confidence = max(0, min(1, 1 - distance))  # simple 0–1 scale
        confidence_percent = confidence * 100

        if matches[0]:
            label = f"Paul ({confidence_percent:.1f}%)"
            cv2.putText(display_frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        else:
            label = f"Unknown ({confidence_percent:.1f}%)"
            cv2.putText(display_frame, label, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    # Draw rectangles around faces
    for (top, right, bottom, left) in face_locations:
        cv2.rectangle(display_frame, (left, top), (right, bottom), (0, 255, 0), 2)

    # Show the frame
    cv2.imshow('Face Recognition', display_frame)

    if cv2.waitKey(1) == ord('y'):
        index = utils.folder_length("./paul/") + 1
        cv2.imwrite(f"paul/paul_{index}.png", frame)

    # Press 'q' to quit
    if cv2.waitKey(1)== ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
