# detect.py

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model
from imutils.video import VideoStream
import numpy as np
import imutils
import time
import cv2
import os
import pickle


# ==============================
# LOAD LABEL ENCODER
# ==============================
print("[INFO] Loading label encoder...")
with open("label_encoder.pickle", "rb") as f:
    lb = pickle.load(f)

print("[INFO] Classes:", lb.classes_)


# ==============================
# FACE + MASK PREDICTION FUNCTION
# ==============================
def detect_and_predict_mask(frame, faceNet, maskNet):
    (h, w) = frame.shape[:2]

    blob = cv2.dnn.blobFromImage(
        frame, 1.0, (300, 300),
        (104.0, 177.0, 123.0)
    )

    faceNet.setInput(blob)
    detections = faceNet.forward()

    faces = []
    locs = []
    preds = []

    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence > 0.5:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            startX = max(0, startX)
            startY = max(0, startY)
            endX = min(w - 1, endX)
            endY = min(h - 1, endY)

            face = frame[startY:endY, startX:endX]

            if face.size == 0:
                continue

            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = cv2.resize(face, (224, 224))
            face = img_to_array(face)
            face = preprocess_input(face)

            faces.append(face)
            locs.append((startX, startY, endX, endY))

    if len(faces) > 0:
        faces = np.array(faces, dtype="float32")
        preds = maskNet.predict(faces, batch_size=32)

    return (locs, preds)


# ==============================
# LOAD FACE DETECTOR
# ==============================
print("[INFO] Loading face detector...")
prototxtPath = os.path.join("face_detector", "deploy.prototxt")
weightsPath = os.path.join("face_detector", "res10_300x300_ssd_iter_140000.caffemodel")

faceNet = cv2.dnn.readNet(prototxtPath, weightsPath)


# ==============================
# LOAD TRAINED MASK MODEL
# ==============================
print("[INFO] Loading mask detector model...")
try:
    maskNet = load_model("mask_detector.h5")
except OSError:
    print("[ERROR] mask_detector.h5 not found. Train the model first.")
    exit()


# ==============================
# START CAMERA
# ==============================
print("[INFO] Starting video stream...")
vs = VideoStream(src=0).start()
time.sleep(2.0)


# ==============================
# MAIN LOOP
# ==============================
while True:
    frame = vs.read()
    frame = imutils.resize(frame, width=800)

    (locs, preds) = detect_and_predict_mask(frame, faceNet, maskNet)

    for (box, pred) in zip(locs, preds):
        (startX, startY, endX, endY) = box

        class_idx = np.argmax(pred)
        label = lb.classes_[class_idx]
        probability = pred[class_idx]

        # Assign colors dynamically
        if label == "with_mask":
            color = (0, 255, 0)  # Green
            display_label = "Mask"
        elif label == "without_mask":
            color = (0, 0, 255)  # Red
            display_label = "No Mask"
        else:
            color = (0, 165, 255)  # Orange
            display_label = label

        text = f"{display_label}: {probability * 100:.2f}%"

        cv2.putText(frame, text, (startX, startY - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        cv2.rectangle(frame, (startX, startY),
                      (endX, endY), color, 2)

    cv2.imshow("Face Mask Detection", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break


cv2.destroyAllWindows()
vs.stop()