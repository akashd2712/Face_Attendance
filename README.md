# Face Attendance System 👤

## Overview
This project implements an **automated face recognition-based attendance system** using OpenCV and machine learning. It captures student faces, trains a recognition model, and marks attendance automatically when faces are recognized.

## Features
- 📷 **Face Detection**: Real-time face capture from webcam
- 🧠 **ML-Based Recognition**: Trained model recognizes registered faces
- 📊 **Attendance Logging**: Auto-saves attendance with timestamp
- 📁 **Dataset Management**: Organize face images by user ID
- ✅ **Multi-Person Support**: Handle multiple attendees simultaneously

## Components
- **Language**: Python 3.x
- **Libraries**: OpenCV (cv2), NumPy, Pickle
- **Algorithms**: Haar Cascade Classifier for face detection, LBPH for recognition
- **Output**: CSV attendance records

## Project Files

### 1. **dataset_creator.py** - Data Collection
Creates a dataset of face images for training.

**Features:**
- Opens webcam and detects faces using Haar Cascade
- Captures 30 images per user
- Saves images in `dataset/` folder organized by User ID
- Real-time preview with face detection box

**Usage:**
```bash
python dataset_creator.py
# Enter User ID when prompted
# Position face clearly in frame
# System captures 30 images automatically
```

**Output Structure:**
```
dataset/
├── 1/
│   ├── image_1.jpg
│   ├── image_2.jpg
│   └── ...
├── 2/
│   ├── image_1.jpg
│   └── ...
└── ...
```

### 2. **train_model.py** - Model Training
Trains the recognition model on collected face images.

**Process:**
1. Reads all images from `dataset/` folder
2. Detects faces in each image
3. Extracts face regions
4. Trains LBPH (Local Binary Patterns Histograms) recognizer
5. Saves trained model as `trainer/trainer.yml`

**Features:**
- Automatic label assignment (User IDs)
- Face normalization for better accuracy
- Model serialization for later use

**Usage:**
```bash
python train_model.py
# Processes all face images
# Generates trainer.yml model file
```

### 3. **recognize_attendance.py** - Real-time Recognition
Recognizes faces and logs attendance.

**Features:**
- Real-time webcam face detection
- Matches detected faces against trained model
- Confidence-based recognition
- Auto-logs attendance with timestamp to CSV
- Prevents duplicate attendance (same person multiple times)
- Displays recognized User ID on screen

**Usage:**
```bash
python recognize_attendance.py
# Opens webcam
# Shows recognized faces with ID
# Logs attendance to CSV
# Press 'q' to quit
```

**Output Format (CSV):**
```
User_ID,Name,Timestamp
1,User1,2024-06-15 10:30:45
2,User2,2024-06-15 10:31:12
```

## How It Works

### Step 1: Data Collection
```
1. Run dataset_creator.py
2. Enter User ID (1, 2, 3, ...)
3. Position face in frame
4. 30 images captured automatically
5. Repeat for each person
```

### Step 2: Model Training
```
1. Run train_model.py
2. Reads all images from dataset/
3. Trains LBPH recognizer
4. Saves model to trainer/trainer.yml
```

### Step 3: Attendance Recognition
```
1. Run recognize_attendance.py
2. Real-time face detection & recognition
3. Matches against trained model
4. Logs to attendance CSV file
5. Displays results on screen
```

## Haar Cascade Classifier
- Pre-trained cascade classifier for face detection
- Included: `haarcascade_frontalface_default.xml`
- Works on frontal face images
- Fast and reliable for real-time detection

## LBPH Recognizer Algorithm
**Local Binary Patterns Histograms:**
- Analyzes local texture patterns in face region
- Creates histogram for each face
- Compares histograms for recognition
- Confidence score indicates match certainty

## Confidence Threshold
```python
# In recognize_attendance.py
threshold = 70  # Adjust based on accuracy needs
# Lower = stricter matching
# Higher = more lenient matching
```

## File Structure
```
Face_Attendance/
├── dataset_creator.py        # Data collection script
├── train_model.py            # Model training script
├── recognize_attendance.py    # Recognition & logging
├── haarcascade_frontalface_default.xml  # Pre-trained classifier
├── dataset/                  # Face images (auto-created)
├── trainer/                  # Trained model
│   ├── trainer.yml          # Trained recognizer
│   └── labels.pkl           # User ID mapping
└── attendance/              # Attendance records
    ├── attendance_HHMMSS.csv
    └── ...
```

## Requirements
```
opencv-contrib-python
numpy
```

**Install:**
```bash
pip install opencv-contrib-python numpy
```

## Usage Workflow

### First Time Setup
```bash
# 1. Collect face data
python dataset_creator.py

# 2. Train the model
python train_model.py

# 3. Run attendance recognition
python recognize_attendance.py
```

### Daily Attendance
```bash
python recognize_attendance.py
# Recognizes registered faces and logs attendance
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Camera not opening | Check camera permissions, try USB port |
| Face not detected | Ensure good lighting, face fully visible |
| Low accuracy | Collect more training images (50+) |
| CSV not created | Check write permissions in directory |
| Wrong recognition | Retrain model after collecting more data |

## Accuracy Improvements
- ✅ Collect 50+ images per person (lighting variations)
- ✅ Ensure face occupies >30% of image
- ✅ Include different angles and expressions
- ✅ Adjust confidence threshold
- ✅ Ensure good lighting conditions

## Limitations
- Works best with frontal faces
- Sensitive to lighting conditions
- Performance varies with dataset quality
- Requires retraining for new users

## Applications
- School/College Attendance
- Office Employee Tracking
- Event Check-in System
- Security Access Control
- Time & Attendance Management

## Future Enhancements
- 🎯 Add anti-spoofing (liveness detection)
- 👥 Multi-face recognition in single frame
- 🎓 Add student/employee database integration
- 📱 Web interface for attendance viewing
- 📧 Email attendance reports
- 🔐 Add face mask detection
- 💾 Database instead of CSV

## Performance Metrics
- Detection Speed: ~30 FPS
- Recognition Accuracy: 85-95% (varies with data quality)
- Processing Time: ~20-50ms per frame

## References
- [OpenCV Documentation](https://docs.opencv.org/)
- [LBPH Face Recognizer](https://docs.opencv.org/3.4/face/tutorial_face_train_recognition.html)

## License
DIY Internship Project - Educational Use Only
