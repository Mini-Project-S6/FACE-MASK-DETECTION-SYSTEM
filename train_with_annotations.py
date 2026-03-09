import os
import cv2
import json
import numpy as np
import pickle
import matplotlib.pyplot as plt

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import AveragePooling2D, Dropout, Flatten, Dense, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


# ========================
# PARAMETERS
# ========================
INIT_LR = 1e-4
EPOCHS = 20
BS = 32

IMAGE_DIR = "C:/Users/admin/OneDrive/Desktop/face mask detection/celestial-voyager (2)/celestial-voyager/dataset/images"
ANNOTATION_DIR = "C:/Users/admin/OneDrive/Desktop/face mask detection/celestial-voyager (2)/celestial-voyager/dataset/images"

print("[INFO] Loading dataset using LabelMe annotations...")

data = []
labels = []

# ========================
# READ JSON FILES
# ========================
for file in os.listdir(ANNOTATION_DIR):

    if not file.endswith(".json"):
        continue

    json_path = os.path.join(ANNOTATION_DIR, file)

    with open(json_path, "r") as f:
        annotation = json.load(f)

    image_filename = annotation["imagePath"]
    image_path = os.path.join(IMAGE_DIR, image_filename)

    if not os.path.exists(image_path):
        print(f"[WARNING] Image {image_filename} not found.")
        continue

    image = cv2.imread(image_path)
    (h, w) = image.shape[:2]

    # Loop over all shapes (objects)
    for shape in annotation["shapes"]:

        label = shape["label"]
        points = shape["points"]

        # LabelMe rectangle has 2 points (top-left and bottom-right)
        (x1, y1) = points[0]
        (x2, y2) = points[1]

        xmin = int(min(x1, x2))
        ymin = int(min(y1, y2))
        xmax = int(max(x1, x2))
        ymax = int(max(y1, y2))

        # Clamp to image
        xmin = max(0, xmin)
        ymin = max(0, ymin)
        xmax = min(w - 1, xmax)
        ymax = min(h - 1, ymax)

        face = image[ymin:ymax, xmin:xmax]

        if face.size == 0:
            continue

        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
        face = cv2.resize(face, (224, 224))
        face = preprocess_input(face)

        data.append(face)
        labels.append(label)


# count dataset  
#from collections import Counter
#print(Counter(labels))

if len(data) == 0:
    print("[ERROR] No data found. Check dataset structure.")
    exit()

data = np.array(data, dtype="float32")
labels = np.array(labels)

# ========================
# ENCODE LABELS
# ========================
lb = LabelEncoder()
labels = lb.fit_transform(labels)
labels = to_categorical(labels)


with open("label_encoder.pickle", "wb") as f:
    pickle.dump(lb, f)

# ========================
# TRAIN TEST SPLIT
# ========================
(trainX, testX, trainY, testY) = train_test_split(
    data, labels,
    test_size=0.2,
    stratify=labels,
    random_state=42
)

# ========================
# BUILD MODEL
# ========================
print("[INFO] Building model...")

baseModel = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_tensor=Input(shape=(224, 224, 3))
)

for layer in baseModel.layers:
    layer.trainable = False

headModel = baseModel.output
headModel = AveragePooling2D(pool_size=(7, 7))(headModel)
headModel = Flatten()(headModel)
headModel = Dense(128, activation="relu")(headModel)
headModel = Dropout(0.5)(headModel)
headModel = Dense(len(lb.classes_), activation="softmax")(headModel)

model = Model(inputs=baseModel.input, outputs=headModel)

opt = Adam(learning_rate=INIT_LR)
model.compile(
    loss="categorical_crossentropy",
    optimizer=opt,
    metrics=["accuracy"]
)

# ========================
# TRAIN
# ========================
print("[INFO] Training model...")

H = model.fit(
    trainX, trainY,
    validation_data=(testX, testY),
    batch_size=BS,
    epochs=EPOCHS
)

# ========================
# EVALUATE
# ========================
print("[INFO] Evaluating model...")

predIdxs = model.predict(testX, batch_size=BS)
predIdxs = np.argmax(predIdxs, axis=1)

print(classification_report(
    testY.argmax(axis=1),
    predIdxs,
    target_names=lb.classes_
))

# ========================
# SAVE MODEL
# ========================
model.save("mask_detector.h5")

# Plot training
plt.style.use("ggplot")
plt.figure()
plt.plot(H.history["loss"], label="train_loss")
plt.plot(H.history["val_loss"], label="val_loss")
plt.plot(H.history["accuracy"], label="train_acc")
plt.plot(H.history["val_accuracy"], label="val_acc")
plt.legend()
plt.savefig("training_plot.png")

print("[INFO] Training complete.")