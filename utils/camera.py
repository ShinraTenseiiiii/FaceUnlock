"""
Camera utilities for webcam capture.
"""
import cv2
import numpy as np
from typing import Optional, Tuple


class Camera:
    """Webcam capture handler."""
    
    def __init__(self, device_id: int = 0):
        """
        Initialize camera.
        
        Args:
            device_id: Webcam device ID (default 0 for primary webcam)
        """
        self.device_id = device_id
        self.cap: Optional[cv2.VideoCapture] = None
        
    def open(self) -> bool:
        """Open the camera. Returns True if successful."""
        if self.cap is not None and self.cap.isOpened():
            return True
        
        self.cap = cv2.VideoCapture(self.device_id, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            # Try without DirectShow
            self.cap = cv2.VideoCapture(self.device_id)
        
        if self.cap.isOpened():
            # Set resolution for better performance
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return True
        return False
    
    def capture_frame(self) -> Optional[np.ndarray]:
        """
        Capture a single frame from the webcam.
        
        Returns:
            BGR image as numpy array, or None if capture fails
        """
        if self.cap is None or not self.cap.isOpened():
            if not self.open():
                return None
        
        ret, frame = self.cap.read()
        if ret:
            return frame
        return None
    
    def get_resolution(self) -> Tuple[int, int]:
        """Get current camera resolution (width, height)."""
        if self.cap is None:
            return (0, 0)
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (width, height)
    
    def close(self) -> None:
        """Release the camera."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
    
    def __enter__(self) -> "Camera":
        self.open()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
