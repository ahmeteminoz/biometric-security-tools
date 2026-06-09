"""liveness package – Blink, head-movement, and anti-spoofing detection."""
from .blink_detection import BlinkDetector, BlinkState
from .head_movement   import HeadMovementDetector, HeadChallengeState
from .anti_spoof      import AntiSpoofing, SpoofAnalysis
__all__ = ["BlinkDetector","BlinkState","HeadMovementDetector",
           "HeadChallengeState","AntiSpoofing","SpoofAnalysis"]
