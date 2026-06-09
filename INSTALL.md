# INSTALL.md – Detailed Installation Guide

## Platform-Specific Instructions

---

## Linux (Ubuntu / Debian)

```bash
# 1. System dependencies
sudo apt-get update
sudo apt-get install -y \
    python3-dev python3-pip python3-venv \
    build-essential cmake \
    libgtk-3-dev libboost-all-dev \
    libssl-dev libffi-dev

# 2. Create and activate virtualenv
python3 -m venv venv
source venv/bin/activate

# 3. Install Python packages
pip install --upgrade pip
pip install -r requirements.txt
```

---

## macOS

```bash
# 1. Install Homebrew (if not already installed)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# 2. System dependencies
brew install cmake boost

# 3. Create virtualenv
python3 -m venv venv
source venv/bin/activate

# 4. Install Python packages
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Windows 10 / 11

### Method A – Pre-built dlib wheel (RECOMMENDED for students)

```powershell
# 1. Create virtualenv
python -m venv venv
venv\Scripts\activate

# 2. Install pre-built dlib for Python 3.10
pip install https://github.com/jloh02/dlib/releases/download/v19.22/dlib-19.22.0-cp310-cp310-win_amd64.whl

# For Python 3.9:
# pip install https://github.com/jloh02/dlib/releases/download/v19.22/dlib-19.22.0-cp39-cp39-win_amd64.whl

# 3. Install remaining packages
pip install face-recognition opencv-python mediapipe numpy Pillow
```

### Method B – Build from source

```powershell
# 1. Install CMake from https://cmake.org/download/
# 2. Install Visual Studio 2022 Build Tools
#    → https://visualstudio.microsoft.com/downloads/
#    → Select: "Desktop development with C++"

# 3. Create virtualenv
python -m venv venv
venv\Scripts\activate

# 4. Install all packages
pip install --upgrade pip
pip install cmake dlib face-recognition
pip install -r requirements.txt
```

---

## Verifying Your Installation

```bash
python utils.py
```

Expected output:
```
  Library Status
  Library              Status   Version
  -------------------- --------  ---------------
  opencv-python          OK      4.8.x
  numpy                  OK      1.24.x
  Pillow                 OK      10.x
  face_recognition       OK      1.3.0
  mediapipe              OK      0.10.x
  sqlite3                OK      ?
  tkinter                OK      ?

  ✓  All libraries available. Ready to run.
```

---

## Running Without dlib (Demo Mode)

If dlib installation fails, the system automatically runs in **Demo Mode**:

- Face recognition uses a dummy encoding (always returns "DEMO_USER")
- Glasses and mask detection still work (uses MediaPipe only)
- Blink detection falls back to Haar cascade eye detector
- All GUI panels, logging, and liveness challenges work normally

This allows you to demonstrate the system architecture and GUI without
needing a full dlib installation.

---

## Camera Troubleshooting

```python
# Test camera in Python:
import cv2
cap = cv2.VideoCapture(0)
print("Camera opened:", cap.isOpened())
ret, frame = cap.read()
print("Frame captured:", ret, "Shape:", frame.shape if ret else "N/A")
cap.release()
```

If camera index 0 does not work, try 1 or 2 in `config.py`:
```python
CAMERA_INDEX: int = 1
```

---

## Raspberry Pi (Bonus – IoT Deployment)

```bash
# Install on Raspberry Pi OS (Bullseye)
sudo apt-get install -y python3-opencv python3-pip cmake libatlas-base-dev

pip3 install mediapipe-rpi4  # or mediapipe-rpi3
pip3 install face-recognition numpy Pillow

# Note: face_recognition on Pi is slow (~2-3 FPS)
# Reduce resolution in config.py:
#   FRAME_WIDTH  = 320
#   FRAME_HEIGHT = 240
#   FRAME_INTERVAL_MS = 100  # 10 FPS target
```
