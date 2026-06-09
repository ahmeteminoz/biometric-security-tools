"""detection package – Glasses and mask accessory detection."""
from .glasses_detection import GlassesDetector, GlassesResult, GlassesType
from .mask_detection    import MaskDetector, MaskResult, MaskStatus
__all__ = ["GlassesDetector","GlassesResult","GlassesType",
           "MaskDetector","MaskResult","MaskStatus"]
