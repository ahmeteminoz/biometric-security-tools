# Project Structure

```text
biometric-security/
├── auth/                 # Face authentication and user registration
├── database/             # SQLite log manager
├── detection/            # Glasses and mask detection modules
├── gui/                  # Tkinter desktop interface
├── liveness/             # Blink, head movement, anti-spoofing checks
├── security/             # Security helpers, if used by the project
├── assets/               # Static visual assets
├── scripts/              # Setup/helper scripts
├── config.py             # Tunable thresholds and app config
├── main.py               # Application entry point
├── test_scenarios.py     # Smoke/integration test suite
├── far_frr_report.py     # Labelled FAR/FRR report helper
├── security_metrics.py   # Educational metric/attack explanation script
├── requirements.txt      # Python dependencies
└── README.md             # Setup, usage, and project explanation
```

## Not committed to GitHub

The following are generated or machine-specific and should not be committed:

- `venv/`
- `dataset/`
- `database/*.db`
- `face_recognition_models/`
- `vendor/`
- `cascades/`
- `__pycache__/`

`scripts/prepare_local_resources.py` recreates local model/resource folders after dependencies are installed.
