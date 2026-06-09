"""
Copy native model/resource files into ASCII-only project paths.

Run after installing dependencies:

    python scripts/prepare_local_resources.py

This is useful on Windows when the Python installation path contains Turkish or
other non-ASCII characters. Some native libraries such as dlib, MediaPipe, and
OpenCV can fail to open model files from those paths.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def copy_file(src: str | os.PathLike, dst: Path) -> None:
    src = Path(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return
    shutil.copyfile(src, dst)
    print(f"copied: {dst.relative_to(ROOT)}")


def prepare_face_recognition_models() -> None:
    import face_recognition_models as frm

    package_dir = ROOT / "face_recognition_models"
    models_dir = package_dir / "models"
    models = {
        "shape_predictor_68_face_landmarks.dat": frm.pose_predictor_model_location(),
        "shape_predictor_5_face_landmarks.dat": frm.pose_predictor_five_point_model_location(),
        "dlib_face_recognition_resnet_model_v1.dat": frm.face_recognition_model_location(),
        "mmod_human_face_detector.dat": frm.cnn_face_detector_model_location(),
    }

    package_dir.mkdir(exist_ok=True)
    (package_dir / "__init__.py").write_text(
        '''# -*- coding: utf-8 -*-
"""Project-local model paths for face_recognition/dlib."""

import os

__version__ = "0.1.0"
_MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

def pose_predictor_model_location():
    return os.path.join(_MODELS_DIR, "shape_predictor_68_face_landmarks.dat")

def pose_predictor_five_point_model_location():
    return os.path.join(_MODELS_DIR, "shape_predictor_5_face_landmarks.dat")

def face_recognition_model_location():
    return os.path.join(_MODELS_DIR, "dlib_face_recognition_resnet_model_v1.dat")

def cnn_face_detector_model_location():
    return os.path.join(_MODELS_DIR, "mmod_human_face_detector.dat")
''',
        encoding="utf-8",
    )

    for name, src in models.items():
        copy_file(src, models_dir / name)


def prepare_mediapipe_resources() -> None:
    import mediapipe

    src_modules = Path(mediapipe.__file__).resolve().parent / "modules"
    dst_modules = ROOT / "vendor" / "mediapipe" / "modules"
    if src_modules.exists():
        shutil.copytree(src_modules, dst_modules, dirs_exist_ok=True)
        print(f"copied: {dst_modules.relative_to(ROOT)}")


def prepare_cascades() -> None:
    import cv2

    dst = ROOT / "cascades"
    for name in ["haarcascade_frontalface_default.xml", "haarcascade_eye.xml"]:
        copy_file(Path(cv2.data.haarcascades) / name, dst / name)


def main() -> None:
    prepare_face_recognition_models()
    prepare_mediapipe_resources()
    prepare_cascades()
    print("Local resources are ready.")


if __name__ == "__main__":
    main()
