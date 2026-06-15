import cv2
import numpy as np
import os
import pickle

dataset_path = "dataset"

recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []
label_map = {}
current_id = 0

for image_name in os.listdir(dataset_path):
    if image_name.endswith(".jpg"):
        name = image_name.split("_")[0]   # Akash_1.jpg → Akash

        if name not in label_map:
            label_map[name] = current_id
            current_id += 1

        label = label_map[name]

        img_path = os.path.join(dataset_path, image_name)
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        faces.append(gray)
        labels.append(label)

# Train model
recognizer.train(faces, np.array(labels))

os.makedirs("trainer", exist_ok=True)
recognizer.save("trainer/trainer.yml")

# Save label-name mapping
with open("trainer/labels.pkl", "wb") as f:
    pickle.dump(label_map, f)

print("✅ Model trained successfully")
print("Label mapping:", label_map)
