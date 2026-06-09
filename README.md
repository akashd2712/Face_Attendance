# Face Attendance System

A computer vision-based attendance system that uses facial recognition to automatically mark attendance. Built with OpenCV and Python.

## Features

- 📸 **Dataset Creation**: Capture face images for training the model
- 🤖 **Model Training**: Train LBPH (Local Binary Patterns Histograms) face recognizer
- 👤 **Face Recognition**: Real-time face detection and attendance marking
- 📊 **Attendance Logging**: Automatic CSV-based attendance records with timestamps
- 🎯 **High Accuracy**: Configurable confidence thresholds for accurate recognition

## Project Structure

```
Face_Attendance/
├── dataset_creator.py              # Capture face images for training
├── train_model.py                   # Train the face recognition model
├── recognize_attendance.py          # Real-time face recognition & attendance marking
├── haarcascade_frontalface_default.xml  # Pre-trained cascade classifier
├── dataset/                         # Folder containing training images
├── trainer/                         # Folder containing trained model files
│   ├── trainer.yml                 # Trained LBPH model
│   └── labels.pkl                  # User ID mapping
└── attendance/                      # Folder containing attendance CSV files

```

## Requirements

- Python 3.7+
- OpenCV (cv2)
- NumPy
- Pandas

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/Face_Attendance.git
   cd Face_Attendance
   ```

2. **Install dependencies**
   ```bash
   pip install opencv-python numpy pandas opencv-contrib-python
   ```

3. **Ensure webcam is connected** to your system

## How to Run

### Step 1: Create Dataset (Capture Face Images)

Run the dataset creator to capture face images:

```bash
python dataset_creator.py
```

**Instructions:**
- Enter a User ID when prompted (e.g., 1, 2, 3 or use the naming convention from `recognize_attendance.py`)
- Sit close to the camera with your face clearly visible
- The system will capture 30-40 clear face images
- Press `q` to finish capturing for that user
- Repeat for each person you want to register

**Output:** Images are saved in the `dataset/` folder as `User.{ID}.{count}.jpg`

### Step 2: Train the Model

Run the model training script:

```bash
python train_model.py
```

**Instructions:**
- Ensure you have captured dataset images for at least 1 user
- The script will read all images from the `dataset/` folder
- It trains an LBPH face recognizer and saves the model
- Creates `trainer/trainer.yml` and `trainer/labels.pkl`

**Output:**
```
✅ Model trained successfully
Label mapping: {'Akash': 0, 'Snehal': 1, 'Pranav': 2, ...}
```

### Step 3: Run Face Recognition & Mark Attendance

Run the recognition system:

```bash
python recognize_attendance.py
```

**Instructions:**
- The system will recognize registered faces in real-time
- Attendance is marked automatically after detecting a face 3 times (configurable)
- Confidence threshold is set to 75 (stricter = lower value)
- Attendance records are saved in CSV format with timestamps
- Press `ESC` key to exit

**Output:** Attendance records are saved in `attendance/` folder as CSV files with timestamp.

## Configuration

You can adjust these settings in `recognize_attendance.py`:

```python
KNOWN_USERS = {"Akash", "Snehal", "Pranav", "Shivani", "Manswini"}  # Known user names
MAX_USERS = 5                              # Expected number of users
CONFIDENCE_THRESHOLD = 75                  # Lower = Stricter recognition
REQUIRED_FRAMES = 3                        # Frames required for confirmation
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| Camera not detected | Check if your webcam is connected and not in use by another app |
| "Cascade not loaded" error | Ensure `haarcascade_frontalface_default.xml` is in the project folder |
| Low accuracy | Capture more diverse face images (different angles, lighting conditions) |
| Model file not found | Run `train_model.py` after creating dataset |

## How It Works

1. **Face Detection**: Uses Haar Cascade Classifier to detect faces in video frames
2. **Face Recognition**: LBPH algorithm compares detected faces with trained model
3. **Attendance Marking**: When confidence is high enough, marks attendance with timestamp
4. **Data Storage**: Saves attendance in CSV format for easy analysis

## Attendance Record Example

```csv
Name,Time
Akash,2024-06-09 14:23:45
Snehal,2024-06-09 14:24:12
Pranav,2024-06-09 14:25:30
```

## Future Enhancements

- [ ] Web interface for attendance viewing
- [ ] Database integration (MySQL/PostgreSQL)
- [ ] Mobile app for attendance verification
- [ ] Multi-face detection optimization
- [ ] Deep learning models (CNN/DNN) for better accuracy

## License

This project is open source and available under the MIT License.

## Author

Created as a face recognition attendance system project.

## Support

For issues, questions, or suggestions, please open an issue on GitHub.
