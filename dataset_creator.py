import cv2
import os

cam = cv2.VideoCapture(0)
cam.set(3, 640)
cam.set(4, 480)

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if detector.empty():
    print("❌ Cascade not loaded")
    exit()

face_id = input("Enter User ID: ")
count = 0

os.makedirs("dataset", exist_ok=True)

print("👉 Sit close to camera, face clearly visible")

while True:
    ret, img = cam.read()
    if not ret:
        print("❌ Camera error")
        break

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.05,
        minNeighbors=3,
        minSize=(80, 80)
    )

    print("Faces:", len(faces))

    for (x, y, w, h) in faces:
        count += 1
        face_img = gray[y:y+h, x:x+w]

        cv2.imwrite(f"dataset/User.{face_id}.{count}.jpg", face_img)

        cv2.rectangle(img, (x,y), (x+w,y+h), (0,255,0), 2)
        cv2.putText(img, f"Saved {count}", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Dataset Creator", img)

    if cv2.waitKey(1) == 27 or count >= 30:
        break

print("✅ Total images saved:", count)

cam.release()
cv2.destroyAllWindows()
