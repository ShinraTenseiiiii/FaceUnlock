"""
Grounding DINO-based face detector.
Uses text prompt "a face" for open-vocabulary detection.
"""
import numpy as np
from typing import List, Optional
from .base import BaseFaceDetector, FaceDetection


class DINODetector(BaseFaceDetector):
    """
    Face detector using Grounding DINO for open-set object detection.
    Detects faces using the text prompt "face" or "a person's face".
    """
    
    def __init__(
        self, 
        confidence_threshold: float = 0.35,
        text_prompt: str = "face",
        device: str = "cuda"
    ):
        super().__init__(confidence_threshold)
        self.text_prompt = text_prompt
        self.device = device
        self._model = None
        self._processor = None
        self._initialized = False
        
    def _init_detector(self) -> None:
        """Initialize Grounding DINO model (lazy loading)."""
        if self._initialized:
            return
            
        try:
            import torch
            from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
            
            print("[DINODetector] Loading Grounding DINO model...")
            
            # Use the official HuggingFace model
            model_id = "IDEA-Research/grounding-dino-tiny"
            
            self._processor = AutoProcessor.from_pretrained(model_id)
            self._model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
            
            # Move to GPU if available
            if self.device == "cuda" and torch.cuda.is_available():
                self._model = self._model.to("cuda")
                print(f"[DINODetector] Using GPU: {torch.cuda.get_device_name(0)}")
            else:
                self.device = "cpu"
                print("[DINODetector] Using CPU")
            
            self._model.eval()
            self._initialized = True
            print("[DINODetector] Model loaded successfully")
            
        except ImportError as e:
            raise ImportError(
                "Grounding DINO requires transformers and torch. "
                "Install with: uv pip install transformers torch"
            ) from e
        except Exception as e:
            raise RuntimeError(f"Failed to load Grounding DINO: {e}") from e
    
    def detect(self, image: np.ndarray) -> List[FaceDetection]:
        """Detect faces in the image using Grounding DINO."""
        self._init_detector()
        
        import torch
        from PIL import Image
        
        # Convert BGR to RGB and then to PIL
        rgb_image = image[:, :, ::-1]
        pil_image = Image.fromarray(rgb_image)
        
        # Prepare inputs
        inputs = self._processor(
            images=pil_image, 
            text=self.text_prompt, 
            return_tensors="pt"
        )
        
        if self.device == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        
        # Run inference
        with torch.no_grad():
            outputs = self._model(**inputs)
        
        # Post-process results
        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            box_threshold=self.confidence_threshold,
            text_threshold=self.confidence_threshold,
            target_sizes=[pil_image.size[::-1]]  # (height, width)
        )[0]
        
        h, w = image.shape[:2]
        faces = []
        
        boxes = results["boxes"].cpu().numpy()
        scores = results["scores"].cpu().numpy()
        
        for box, score in zip(boxes, scores):
            x1, y1, x2, y2 = map(int, box)
            
            # Ensure valid bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            if x2 > x1 and y2 > y1:
                face_img = self._crop_face(image, (x1, y1, x2, y2))
                faces.append(FaceDetection(
                    bbox=(x1, y1, x2, y2),
                    confidence=float(score),
                    face_image=face_img
                ))
        
        return faces
    
    def name(self) -> str:
        return "Grounding DINO"
