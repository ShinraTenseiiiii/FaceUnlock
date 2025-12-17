"""
OpenCV-based face detector using DNN or Haar cascades.
"""
import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional
from .base import BaseFaceDetector, FaceDetection


class OpenCVDetector(BaseFaceDetector):
    """
    Face detector using OpenCV's DNN module with a pre-trained model.
    Falls back to Haar cascades if DNN model is not available.
    """
    
    def __init__(self, confidence_threshold: float = 0.5, use_dnn: bool = True):
        super().__init__(confidence_threshold)
        self.use_dnn = use_dnn
        self._dnn_net: Optional[cv2.dnn.Net] = None
        self._haar_cascade: Optional[cv2.CascadeClassifier] = None
        self._initialized = False
        
    def _init_detector(self) -> None:
        """Initialize the face detector (lazy loading)."""
        if self._initialized:
            return
            
        if self.use_dnn:
            try:
                # Try to load DNN face detector
                # Using OpenCV's built-in face detector from opencv_zoo
                model_path = Path(__file__).parent / "models"
                model_path.mkdir(exist_ok=True)
                
                prototxt = model_path / "deploy.prototxt"
                caffemodel = model_path / "res10_300x300_ssd_iter_140000.caffemodel"
                
                if prototxt.exists() and caffemodel.exists():
                    self._dnn_net = cv2.dnn.readNetFromCaffe(
                        str(prototxt), str(caffemodel)
                    )
                    print("[OpenCVDetector] Using DNN face detector")
                    self._initialized = True
                    return
            except Exception as e:
                print(f"[OpenCVDetector] DNN init failed: {e}")
        
        # Fallback to Haar cascades
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._haar_cascade = cv2.CascadeClassifier(cascade_path)
        print("[OpenCVDetector] Using Haar cascade face detector")
        self._initialized = True
    
    def detect(self, image: np.ndarray) -> List[FaceDetection]:
        """Detect faces in the image."""
        self._init_detector()
        
        if self._dnn_net is not None:
            return self._detect_dnn(image)
        else:
            return self._detect_haar(image)
    
    def _detect_dnn(self, image: np.ndarray) -> List[FaceDetection]:
        """Detect faces using DNN."""
        h, w = image.shape[:2]
        
        # Prepare blob
        blob = cv2.dnn.blobFromImage(
            cv2.resize(image, (300, 300)), 
            1.0, (300, 300), 
            (104.0, 177.0, 123.0)
        )
        
        self._dnn_net.setInput(blob)
        detections = self._dnn_net.forward()
        
        faces = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            
            if confidence > self.confidence_threshold:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                x1, y1, x2, y2 = box.astype(int)
                
                # Ensure valid bounds
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                
                if x2 > x1 and y2 > y1:
                    face_img = self._crop_face(image, (x1, y1, x2, y2))
                    faces.append(FaceDetection(
                        bbox=(x1, y1, x2, y2),
                        confidence=float(confidence),
                        face_image=face_img
                    ))
        
        return faces
    
    def _detect_haar(self, image: np.ndarray) -> List[FaceDetection]:
        """Detect faces using Haar cascades."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        rects = self._haar_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        faces = []
        for (x, y, w, h) in rects:
            x1, y1, x2, y2 = x, y, x + w, y + h
            face_img = self._crop_face(image, (x1, y1, x2, y2))
            faces.append(FaceDetection(
                bbox=(x1, y1, x2, y2),
                confidence=1.0,  # Haar doesn't provide confidence
                face_image=face_img
            ))
        
        return faces
    
    def name(self) -> str:
        if self._dnn_net is not None:
            return "OpenCV DNN"
        return "OpenCV Haar"
