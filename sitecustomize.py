"""
Local compatibility hooks for native libraries that cannot read non-ASCII paths.

Python can access packages installed under "C:\\Users\\Ahmet Oz", but dlib,
MediaPipe, and OpenCV may fail when their native code receives a path containing
Turkish characters. This module is imported automatically by Python at startup
and redirects model/resource paths to project-local ASCII paths.
"""

from __future__ import annotations

import importlib
import os
import shutil


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
VENDOR_DIR = os.path.join(PROJECT_DIR, "vendor")
FACE_MODELS_DIR = os.path.join(VENDOR_DIR, "face_recognition_models", "models")
MEDIAPIPE_DIR = os.path.join(VENDOR_DIR, "mediapipe")


def _copy_if_needed(src: str, dst: str) -> None:
    if os.path.exists(dst) and os.path.getsize(dst) == os.path.getsize(src):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)


def _patch_face_recognition_models() -> None:
    try:
        models = importlib.import_module("face_recognition_models")
    except Exception:
        return

    model_names = {
        "pose_predictor_model_location": "shape_predictor_68_face_landmarks.dat",
        "pose_predictor_five_point_model_location": "shape_predictor_5_face_landmarks.dat",
        "face_recognition_model_location": "dlib_face_recognition_resnet_model_v1.dat",
        "cnn_face_detector_model_location": "mmod_human_face_detector.dat",
    }

    for getter_name, filename in model_names.items():
        try:
            src = getattr(models, getter_name)()
            dst = os.path.join(FACE_MODELS_DIR, filename)
            _copy_if_needed(src, dst)
        except Exception:
            continue

    def _local_model(filename: str):
        return lambda: os.path.join(FACE_MODELS_DIR, filename)

    for getter_name, filename in model_names.items():
        setattr(models, getter_name, _local_model(filename))


def _patch_mediapipe_resources() -> None:
    try:
        mediapipe = importlib.import_module("mediapipe")
        solution_base = importlib.import_module("mediapipe.python.solution_base")
    except Exception:
        return

    src_root = os.path.dirname(os.path.abspath(mediapipe.__file__))
    src_modules = os.path.join(src_root, "modules")
    dst_modules = os.path.join(MEDIAPIPE_DIR, "modules")

    try:
        if os.path.isdir(src_modules):
            shutil.copytree(src_modules, dst_modules, dirs_exist_ok=True)
    except Exception:
        return

    local_solution_base = os.path.join(MEDIAPIPE_DIR, "python", "solution_base.py")
    os.makedirs(os.path.dirname(local_solution_base), exist_ok=True)
    if not os.path.exists(local_solution_base):
        with open(local_solution_base, "w", encoding="utf-8") as f:
            f.write("# Placeholder used only for ASCII resource path resolution.\n")

    solution_base.__file__ = local_solution_base


_patch_face_recognition_models()
_patch_mediapipe_resources()
