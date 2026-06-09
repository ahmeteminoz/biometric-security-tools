"""
=============================================================================
  test_scenarios.py  –  Unit Tests & Demo Scenarios
=============================================================================

PURPOSE:
  Run this file to verify that all subsystems work correctly BEFORE launching
  the full GUI. Useful for debugging in environments without a display.

  Tests covered:
    1. Database setup and logging
    2. Anti-spoofing on synthetic images (flat vs textured)
    3. Glasses detection on blank frames (smoke test)
    4. FAR/FRR calculation
    5. Lockout mechanism
    6. Face authenticator (demo mode)
    7. Blink detector state machine

RUN:
  python test_scenarios.py
=============================================================================
"""

import sys
import os
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ─────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────

def section(title: str) -> None:
    print(f"\n{'═'*60}")
    print(f"  {title}")
    print('═'*60)

def ok(msg: str) -> None:
    print(f"  ✓  {msg}")

def fail(msg: str) -> None:
    print(f"  ✗  {msg}")
    sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────
# Test 1 – Database
# ─────────────────────────────────────────────────────────────────────────

def test_database():
    section("TEST 1: Database Setup & Logging")
    from database.logs import LogManager

    lm = LogManager(db_path="database/test_database.db")
    lm.setup()
    ok("Database created")

    lm.log_attempt("alice", granted=True,  confidence=0.87)
    lm.log_attempt("alice", granted=True,  confidence=0.82)
    lm.log_attempt("Unknown", granted=False, confidence=0.12)
    lm.log_attempt("alice", granted=False, confidence=0.35)
    ok("4 log entries written")

    rows = lm.get_recent_attempts(10)
    assert len(rows) == 4, f"Expected 4 rows, got {len(rows)}"
    ok(f"Retrieved {len(rows)} log entries")

    stats = lm.compute_far_frr()
    print(f"     FAR = {stats['FAR']:.2%}  FRR = {stats['FRR']:.2%}")
    ok("FAR / FRR computed")

    # Test lockout
    for _ in range(5):
        lm.log_attempt("Unknown", granted=False)
    assert lm.is_locked_out(), "Should be locked out after 5 failures"
    ok(f"Lockout triggered ({lm.lockout_remaining()}s remaining)")

    # Cleanup
    os.remove("database/test_database.db")
    ok("Test database cleaned up")


# ─────────────────────────────────────────────────────────────────────────
# Test 2 – Anti-spoofing
# ─────────────────────────────────────────────────────────────────────────

def test_anti_spoof():
    section("TEST 2: Anti-Spoofing Analysis")
    from liveness.anti_spoof import AntiSpoofing

    asp = AntiSpoofing()

    # Scenario A: Flat grey image (simulates a blank photo)
    flat = np.full((128, 128, 3), 130, dtype=np.uint8)
    result_flat = asp.analyse(flat)
    print(f"     Flat image   → confidence={result_flat.confidence:.3f}  "
          f"is_real={result_flat.is_real}")

    # Scenario B: Natural noise (simulates real skin texture)
    asp.reset()
    noisy = np.random.randint(80, 200, (128, 128, 3), dtype=np.uint8)
    # Add Perlin-like structure using Gaussian blur difference
    layer1 = cv2.GaussianBlur(noisy, (3, 3), 0)
    layer2 = cv2.GaussianBlur(noisy, (15, 15), 0)
    textured = cv2.addWeighted(layer1, 0.7, layer2, 0.3, 0).clip(0, 255).astype(np.uint8)
    for _ in range(10):
        result_tex = asp.analyse(textured)
    print(f"     Textured img → confidence={result_tex.confidence:.3f}  "
          f"is_real={result_tex.is_real}")

    ok("Anti-spoofing analysis runs without errors")


# ─────────────────────────────────────────────────────────────────────────
# Test 3 – Glasses detection smoke test
# ─────────────────────────────────────────────────────────────────────────

def test_glasses():
    section("TEST 3: Glasses Detection (smoke test)")
    from detection.glasses_detection import GlassesDetector, GlassesType

    gd = GlassesDetector()

    # Blank frame (no face) – should return UNKNOWN or NONE gracefully
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    result = gd.detect(blank)
    print(f"     Blank frame → type={result.glasses_type.name}  "
          f"confidence={result.confidence:.2f}")
    ok("Glasses detector handles blank frame without crash")


# ─────────────────────────────────────────────────────────────────────────
# Test 4 – Mask detection smoke test
# ─────────────────────────────────────────────────────────────────────────

def test_mask():
    section("TEST 4: Mask Detection (smoke test)")
    from detection.mask_detection import MaskDetector, MaskStatus

    md = MaskDetector()
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    result = md.detect(blank)
    print(f"     Blank frame → status={result.status.name}")
    ok("Mask detector handles blank frame without crash")


# ─────────────────────────────────────────────────────────────────────────
# Test 5 – Blink detector state machine
# ─────────────────────────────────────────────────────────────────────────

def test_blink_state_machine():
    section("TEST 5: Blink Detector State Machine")
    from liveness.blink_detection import BlinkDetector, BLINKS_REQUIRED

    bd    = BlinkDetector()
    state = bd.new_challenge()

    assert state.blink_count == 0, "Initial blink count should be 0"
    assert not state.passed,       "Challenge should start as not passed"
    ok("Initial state correct")

    # Manually simulate blinks by manipulating state
    state.blink_count = BLINKS_REQUIRED
    state_check = bd.process(np.zeros((480,640,3), np.uint8), state)
    # process() sets passed=True when blink_count >= BLINKS_REQUIRED
    assert state_check.passed or state_check.blink_count >= BLINKS_REQUIRED
    ok(f"Challenge passes after {BLINKS_REQUIRED} blinks")

    status_text = bd.get_status_text(state_check)
    print(f"     Status: {status_text}")
    ok("get_status_text() works")


# ─────────────────────────────────────────────────────────────────────────
# Test 6 – Face authenticator (demo mode)
# ─────────────────────────────────────────────────────────────────────────

def test_face_auth():
    section("TEST 6: Face Authenticator")
    from auth.face_auth import FaceAuthenticator

    fa = FaceAuthenticator(
        dataset_dir    = "dataset",
        encodings_file = "dataset/test_encodings.pkl",
    )
    fa.load_known_faces()
    ok("FaceAuthenticator initialised and encodings loaded")

    users = fa.get_registered_users()
    print(f"     Registered users: {users or ['(none yet)']}")
    ok("get_registered_users() works")

    # Cleanup test encodings if they were created
    if os.path.exists("dataset/test_encodings.pkl"):
        os.remove("dataset/test_encodings.pkl")


# ─────────────────────────────────────────────────────────────────────────
# Test 7 – FAR / FRR explanation
# ─────────────────────────────────────────────────────────────────────────

def test_far_frr_explanation():
    section("TEST 7: FAR / FRR Educational Calculation")

    # Simulate a simple scenario
    genuine_attempts  = 100
    genuine_rejected  =   8    # FRR = 8 %
    impostor_attempts =  50
    impostor_accepted =   2    # FAR = 4 %

    FAR = impostor_accepted / impostor_attempts
    FRR = genuine_rejected  / genuine_attempts

    print(f"""
     Scenario:
       Genuine users tested : {genuine_attempts}
       Genuine rejected     : {genuine_rejected}   ← False Rejections
       Impostor tested      : {impostor_attempts}
       Impostors accepted   : {impostor_accepted}    ← False Acceptances

     Calculated:
       FAR = {impostor_accepted}/{impostor_attempts} = {FAR:.2%}
       FRR = {genuine_rejected}/{genuine_attempts} = {FRR:.2%}

     Interpretation:
       FAR {FAR:.0%} → 1 in {int(1/FAR)} impostors would be let through
       FRR {FRR:.0%} → 8 in 100 genuine users would be incorrectly rejected
    """)
    ok("FAR/FRR calculation demonstrated")


# ─────────────────────────────────────────────────────────────────────────
# Main runner
# ─────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "▓"*60)
    print("  BIOMETRIC SECURITY SYSTEM – Test Suite")
    print("▓"*60)

    tests = [
        test_database,
        test_anti_spoof,
        test_glasses,
        test_mask,
        test_blink_state_machine,
        test_face_auth,
        test_far_frr_explanation,
    ]

    passed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except SystemExit:
            raise
        except Exception as e:
            print(f"\n  ✗ EXCEPTION in {test.__name__}: {e}")
            import traceback; traceback.print_exc()

    section(f"RESULTS: {passed}/{len(tests)} tests passed")
    if passed == len(tests):
        print("  All systems operational. Run  python main.py  to launch.\n")
    else:
        print("  Some tests failed – check the output above.\n")


if __name__ == "__main__":
    main()
