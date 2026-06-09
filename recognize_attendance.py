import cv2
import pickle
import pandas as pd
import os
from datetime import datetime

# ---------------- SETTINGS ----------------
KNOWN_USERS = {"Akash", "Snehal", "Pranav", "Shivani", "Manswini"}
MAX_USERS = 5

CONFIDENCE_THRESHOLD = 75      # STRICT threshold (lower = better)
REQUIRED_FRAMES = 3            # Must be detected 3 times to confirm

# ------------------------------------------
os.makedirs("attendance", exist_ok=True)

# Load trained model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer/trainer.yml")

# Load label mapping
with open("trainer/labels.pkl", "rb") as f:
    label_map = pickle.load(f)

# Reverse map (id -> name)
id_name = {v: k for k, v in label_map.items()}

# Load Haar Cascade
faceCascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cam = cv2.VideoCapture(0)

attendance = {}        # name -> first detection time
detection_count = {}   # name -> frame count

print("System running...")
print("Waiting for 5 known users...")
print("Press ESC to exit")

while True:
    ret, img = cam.read()
    if not ret:
        break

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = faceCascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=3, minSize=(80, 80)
    )

    for (x, y, w, h) in faces:
        id, confidence = recognizer.predict(gray[y:y+h, x:x+w])

        if confidence < CONFIDENCE_THRESHOLD:
            raw_name = id_name.get(id, "Unknown")

            # Clean name (handles User.Akash format)
            if raw_name.startswith("User."):
                name = raw_name.split(".")[1]
            else:
                name = raw_name

            if name in KNOWN_USERS:

                # Increase detection count
                detection_count[name] = detection_count.get(name, 0) + 1

                # Confirm attendance only after REQUIRED_FRAMES
                if (
                    detection_count[name] >= REQUIRED_FRAMES
                    and name not in attendance
                ):
                    attendance[name] = datetime.now().strftime("%H:%M:%S")
                    print(f"✅ Attendance marked: {name}")

                label = f"{name} [{detection_count[name]}]"
                color = (0, 255, 0)
            else:
                label = "Unknown"
                color = (0, 0, 255)
        else:
            label = "Unknown"
            color = (0, 0, 255)

        cv2.putText(img, label,
                    (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, color, 2)

        cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)

    cv2.imshow("Face Attendance System", img)

    # Auto-stop if all 5 users are marked
    if len(attendance) == MAX_USERS:
        print("✅ All 5 users marked")
        break

    if cv2.waitKey(1) == 27:   # ESC
        break

cam.release()
cv2.destroyAllWindows()

# ---------------- SAVE CSV ----------------
if attendance:
    df = pd.DataFrame(
        [(name, attendance[name]) for name in sorted(attendance.keys())],
        columns=["Name", "Time"]
    )
    df["Date"] = datetime.now().strftime("%d-%m-%Y")

    filename = f"attendance/attendance_{datetime.now().strftime('%H%M%S')}.csv"
    df.to_csv(filename, index=False)

    print(f"✅ Attendance saved: {filename}")
else:
    print("❌ No attendance recorded")
