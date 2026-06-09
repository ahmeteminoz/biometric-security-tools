# Biometric Security Tools

Face-recognition based biometric access-control prototype for a Computer and Network Security course.

The system demonstrates a physical biometric security tool using:

- Face recognition with 128-dimensional face encodings
- Blink-based liveness detection
- Head-movement challenge
- Texture-based anti-spoofing
- Glasses and mask detection
- Security score
- SQLite audit logging
- FAR / FRR educational report

## Project Goal

This project shows how a biometric authentication system can combine identity recognition with extra security layers. A face match alone is not enough; the application also checks whether the face appears live, whether the image may be a spoofing attempt, and whether accessories reduce reliability.

## Folder Structure

```text
auth/                 Face authentication and registration
database/             SQLite logging
detection/            Glasses and mask detection
gui/                  Tkinter desktop GUI
liveness/             Blink, head movement, anti-spoofing
security/             Security helpers
assets/               Static assets
scripts/              Setup helper scripts
docs/                 Project documentation
main.py               Main application
test_scenarios.py     Test suite
far_frr_report.py     FAR / FRR report helper
requirements.txt      Python dependencies
```

More detail: [docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md)

## Requirements

- Windows
- Python 3.10.x
- Webcam
- dlib wheel for Python 3.10, for example:

```text
dlib-19.22.99-cp310-cp310-win_amd64.whl
```

The dlib wheel is not committed to GitHub. Keep it next to the project folder or inside the project root during setup.

## Installation

Open PowerShell:

```powershell
cd C:\deneme
python -m venv venv
.\venv\Scripts\activate
python -m pip install --upgrade pip
pip install .\dlib-19.22.99-cp310-cp310-win_amd64.whl
pip install -r requirements.txt
python scripts\prepare_local_resources.py
```

Why `prepare_local_resources.py`?

Some native libraries fail when model files are under a Windows path with non-ASCII characters. The script copies dlib, MediaPipe, and OpenCV resource files into local ASCII-only project folders.

## Run

```powershell
cd C:\deneme
.\venv\Scripts\activate
python main.py
```

If the virtual environment is already installed but not activated:

```powershell
cd C:\deneme
venv\Scripts\python.exe main.py
```

## Test

```powershell
$env:PYTHONIOENCODING='utf-8'
python -u test_scenarios.py
```

Expected result:

```text
RESULTS: 7/7 tests passed
```

## FAR / FRR Report

```powershell
python far_frr_report.py
```

The report uses labelled genuine/impostor attempts and prints:

- False Acceptance Rate (FAR)
- False Rejection Rate (FRR)
- Accuracy
- Threshold sweep

## How It Works

1. The user registers with `Register User`.
2. The registration module checks frame quality before saving samples.
3. The camera pipeline runs liveness checks: blink and head movement.
4. Anti-spoofing checks texture, colour, and frequency features.
5. Face recognition compares the current face encoding with registered encodings.
6. Mask/glasses penalties are applied.
7. A security score is calculated.
8. The result is logged into SQLite.

## Security Notes

This is an educational prototype, not a production biometric system. A production-grade system should add:

- Encrypted biometric template storage
- Stronger anti-spoofing model
- Better labelled FAR/FRR evaluation dataset
- Hardware-backed camera/depth/IR checks
- Centralized audit log security

## GitHub Notes

These folders are intentionally ignored:

- `venv/`
- `dataset/`
- `database/*.db`
- `face_recognition_models/`
- `vendor/`
- `cascades/`

They contain local runtime files, biometric samples, or large model resources.
