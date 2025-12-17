"""Face detection modules."""
from .base import BaseFaceDetector, FaceDetection
from .opencv_detector import OpenCVDetector

# DINO detector is optional (requires extra dependencies)
try:
    from .dino_detector import DINODetector
    HAS_DINO = True
except ImportError:
    HAS_DINO = False
    DINODetector = None


def get_detector(name: str, **kwargs) -> BaseFaceDetector:
    """
    Factory function to get a detector by name.
    
    Args:
        name: "opencv" or "dino"
        **kwargs: Additional arguments for the detector
    
    Returns:
        Initialized detector instance
    """
    if name.lower() == "opencv":
        return OpenCVDetector(**kwargs)
    elif name.lower() == "dino":
        if not HAS_DINO:
            raise ImportError(
                "DINO detector not available. Install with: "
                "uv pip install transformers torch"
            )
        return DINODetector(**kwargs)
    else:
        raise ValueError(f"Unknown detector: {name}. Use 'opencv' or 'dino'")


__all__ = [
    "BaseFaceDetector", 
    "FaceDetection", 
    "OpenCVDetector", 
    "DINODetector",
    "get_detector",
    "HAS_DINO"
]
