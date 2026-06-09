"""
=============================================================================
  register_cli.py  –  Command-Line User Registration Tool
=============================================================================

PURPOSE:
  Register new users directly from the terminal WITHOUT launching the full
  GUI. Useful when:
    • The display is unavailable (SSH session, server)
    • You want to batch-register multiple users from existing photos
    • You're debugging the registration pipeline in isolation

USAGE:
  # Register from webcam (interactive)
  python register_cli.py --name "Alice"

  # Register from an existing image file
  python register_cli.py --name "Bob" --image path/to/photo.jpg

  # List all registered users
  python register_cli.py --list

  # Remove a user
  python register_cli.py --remove "Alice"
=============================================================================
"""

import sys
import os
import argparse
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from auth.face_auth     import FaceAuthenticator
from auth.user_register import UserRegister
from database.logs      import LogManager


def register_from_webcam(name: str, n_samples: int = 5) -> None:
    """Capture face samples interactively from the webcam."""
    try:
        import cv2
    except ImportError:
        print("ERROR: OpenCV is not installed.")
        sys.exit(1)

    fa  = FaceAuthenticator()
    fa.load_known_faces()
    reg = UserRegister(fa, n_samples=n_samples)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam.")
        sys.exit(1)

    print(f"\nRegistering '{name}' – {n_samples} samples needed.")
    print("Look at the camera. Press SPACE to capture, Q to quit.\n")

    captured = 0
    while captured < n_samples:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)

        # Overlay instructions
        cv2.putText(frame,
            f"Registering: {name}  [{captured}/{n_samples}]",
            (10, 30), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 150), 2)
        cv2.putText(frame,
            "SPACE = capture | Q = quit",
            (10, 60), cv2.FONT_HERSHEY_DUPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow(f"Register – {name}", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("Registration cancelled.")
            break
        elif key == ord(' '):
            ok = reg.register_from_frame(frame, name, captured,
                                         callback=lambda m: print(f"  {m}"))
            if ok:
                captured += 1
                time.sleep(0.4)   # brief pause between captures

    cap.release()
    cv2.destroyAllWindows()

    if captured == n_samples:
        lm = LogManager()
        lm.setup()
        lm.register_user(name)
        print(f"\n✓ '{name}' registered successfully with {captured} samples.")
    else:
        print(f"\n✗ Registration incomplete ({captured}/{n_samples} samples).")


def register_from_image(name: str, image_path: str) -> None:
    """Register a user from a single existing image file."""
    try:
        import cv2
    except ImportError:
        print("ERROR: OpenCV not installed.")
        sys.exit(1)

    if not os.path.exists(image_path):
        print(f"ERROR: File not found: {image_path}")
        sys.exit(1)

    frame = cv2.imread(image_path)
    if frame is None:
        print(f"ERROR: Could not read image: {image_path}")
        sys.exit(1)

    fa  = FaceAuthenticator()
    fa.load_known_faces()
    reg = UserRegister(fa, n_samples=1)

    ok = reg.register_from_frame(frame, name, 0,
                                  callback=lambda m: print(f"  {m}"))
    if ok:
        lm = LogManager()
        lm.setup()
        lm.register_user(name)
        print(f"\n✓ '{name}' registered from image: {image_path}")
    else:
        print(f"\n✗ No face detected in {image_path}")


def list_users() -> None:
    """Print all registered users."""
    fa = FaceAuthenticator()
    fa.load_known_faces()
    users = fa.get_registered_users()
    if not users:
        print("No registered users found.")
    else:
        print(f"\nRegistered users ({len(users)}):")
        for u in sorted(users):
            count = fa.known_names.count(u)
            print(f"  • {u}  ({count} encoding{'s' if count != 1 else ''})")


def remove_user(name: str) -> None:
    """Remove a user from the system."""
    fa = FaceAuthenticator()
    fa.load_known_faces()
    if fa.remove_user(name):
        print(f"✓ '{name}' removed.")
    else:
        print(f"✗ '{name}' not found.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Biometric Security – User Registration CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python register_cli.py --name "Alice"
  python register_cli.py --name "Bob" --image photo.jpg
  python register_cli.py --list
  python register_cli.py --remove "Alice"
        """
    )
    parser.add_argument("--name",    type=str, help="Name of the user to register")
    parser.add_argument("--image",   type=str, help="Path to an image file (optional)")
    parser.add_argument("--samples", type=int, default=5, help="Number of samples (default 5)")
    parser.add_argument("--list",    action="store_true", help="List all registered users")
    parser.add_argument("--remove",  type=str, help="Remove a user by name")

    args = parser.parse_args()

    if args.list:
        list_users()
    elif args.remove:
        remove_user(args.remove)
    elif args.name:
        if args.image:
            register_from_image(args.name, args.image)
        else:
            register_from_webcam(args.name, args.samples)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
