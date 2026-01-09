import cv2
import face_recognition
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

path = "paul/paul_1.png"
image = face_recognition.load_image_file(path)
face_landmarks_list = face_recognition.face_landmarks(image)

for face_landmarks in face_landmarks_list:
    # Convert RGB → BGR for OpenCV
    image_cv = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # Collect relevant points for glasses region
    all_x = []
    all_y = []

    # Top: left and right eyebrow
    for pt in face_landmarks['left_eyebrow'] + face_landmarks['right_eyebrow']:
        all_x.append(pt[0])
        all_y.append(pt[1])

    # Bottom: nose bridge
    for pt in face_landmarks['nose_bridge']:
        all_x.append(pt[0])
        all_y.append(pt[1])

    # Slight padding
    pad_x = 5
    pad_y = 5
    x_min = max(min(all_x) - pad_x, 0)
    x_max = min(max(all_x) + pad_x, image_cv.shape[1])
    y_min = max(min(all_y) - pad_y, 0)
    y_max = min(max(all_y) + pad_y, image_cv.shape[0])

    # Crop with PIL
    img_pil = Image.open(path)
    glasses_region = img_pil.crop((x_min, y_min, x_max, y_max))

    plt.figure()
    plt.imshow(glasses_region)
    plt.title("Potential Glasses Region")
    plt.axis('off')
    plt.show()

    # Convert to OpenCV for edge detection
    img_blur = cv2.GaussianBlur(np.array(glasses_region), (3,3), sigmaX=0, sigmaY=0)
    edges = cv2.Canny(image=img_blur, threshold1=100, threshold2=200)

    plt.figure()
    plt.imshow(edges, cmap='gray')
    plt.title("Edges in Glasses Region")
    plt.axis('off')
    plt.show()

    # Simple center-line check
    edges_center = edges.T[int(edges.shape[1]/2)]
    if 255 in edges_center:
        print("Glasses are present")
    else:
        print("Glasses are absent")
