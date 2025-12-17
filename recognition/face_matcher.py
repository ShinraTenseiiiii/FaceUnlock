"""
Face matching using CLIP embeddings.
Compares detected faces against enrolled reference faces.
"""
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List
import cv2


class FaceMatcher:
    """
    Matches detected faces against enrolled reference faces using CLIP embeddings.
    """
    
    def __init__(
        self, 
        threshold: float = 0.6,
        device: str = "cuda"
    ):
        """
        Initialize face matcher.
        
        Args:
            threshold: Similarity threshold (0-1) for a match
            device: "cuda" or "cpu"
        """
        self.threshold = threshold
        self.device = device
        self._model = None
        self._processor = None
        self._initialized = False
        self._reference_embedding: Optional[np.ndarray] = None
        self._reference_image_path: Optional[str] = None
        
    def _init_model(self) -> None:
        """Initialize CLIP model (lazy loading)."""
        if self._initialized:
            return
            
        try:
            import torch
            from transformers import CLIPProcessor, CLIPModel
            
            print("[FaceMatcher] Loading CLIP model...")
            
            model_id = "openai/clip-vit-base-patch32"
            
            self._processor = CLIPProcessor.from_pretrained(model_id)
            self._model = CLIPModel.from_pretrained(model_id)
            
            if self.device == "cuda" and torch.cuda.is_available():
                self._model = self._model.to("cuda")
                print(f"[FaceMatcher] Using GPU: {torch.cuda.get_device_name(0)}")
            else:
                self.device = "cpu"
                print("[FaceMatcher] Using CPU")
            
            self._model.eval()
            self._initialized = True
            print("[FaceMatcher] CLIP model loaded successfully")
            
        except ImportError as e:
            raise ImportError(
                "FaceMatcher requires transformers and torch. "
                "Install with: uv pip install transformers torch"
            ) from e
    
    def _get_embedding(self, image: np.ndarray) -> np.ndarray:
        """Extract CLIP embedding from face image."""
        import torch
        from PIL import Image
        
        # Resize to reasonable size
        resized = cv2.resize(image, (224, 224))
        
        # Convert BGR to RGB
        rgb = resized[:, :, ::-1]
        pil_image = Image.fromarray(rgb)
        
        # Get CLIP embedding
        inputs = self._processor(images=pil_image, return_tensors="pt")
        
        if self.device == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        
        with torch.no_grad():
            image_features = self._model.get_image_features(**inputs)
            
        # Normalize embedding
        embedding = image_features.cpu().numpy().flatten()
        embedding = embedding / np.linalg.norm(embedding)
        
        return embedding
    
    def load_reference(self, image_path: str) -> bool:
        """
        Load reference face image for matching.
        
        Args:
            image_path: Path to the reference face image
            
        Returns:
            True if loaded successfully
        """
        self._init_model()
        
        path = Path(image_path)
        if not path.exists():
            print(f"[FaceMatcher] Reference image not found: {image_path}")
            return False
        
        # Load image
        image = cv2.imread(str(path))
        if image is None:
            print(f"[FaceMatcher] Failed to load image: {image_path}")
            return False
        
        # Extract embedding
        self._reference_embedding = self._get_embedding(image)
        self._reference_image_path = str(path)
        print(f"[FaceMatcher] Reference face loaded from: {image_path}")
        
        return True
    
    def load_reference_from_array(self, image: np.ndarray) -> bool:
        """
        Load reference face from numpy array.
        
        Args:
            image: BGR image as numpy array
            
        Returns:
            True if loaded successfully
        """
        self._init_model()
        
        self._reference_embedding = self._get_embedding(image)
        self._reference_image_path = None
        print("[FaceMatcher] Reference face loaded from array")
        
        return True
    
    def save_reference_embedding(self, save_path: str) -> None:
        """Save the reference embedding to file."""
        if self._reference_embedding is not None:
            np.save(save_path, self._reference_embedding)
            print(f"[FaceMatcher] Embedding saved to: {save_path}")
    
    def load_reference_embedding(self, load_path: str) -> bool:
        """Load a pre-computed reference embedding."""
        path = Path(load_path)
        if path.exists():
            self._reference_embedding = np.load(str(path))
            print(f"[FaceMatcher] Embedding loaded from: {load_path}")
            return True
        return False
    
    def match(self, face_image: np.ndarray) -> Tuple[bool, float]:
        """
        Check if a face matches the reference.
        
        Args:
            face_image: BGR face image to compare
            
        Returns:
            Tuple of (is_match, similarity_score)
        """
        if self._reference_embedding is None:
            print("[FaceMatcher] No reference face loaded!")
            return False, 0.0
        
        self._init_model()
        
        # Get embedding for the detected face
        face_embedding = self._get_embedding(face_image)
        
        # Compute cosine similarity
        similarity = float(np.dot(self._reference_embedding, face_embedding))
        
        is_match = similarity >= self.threshold
        
        return is_match, similarity
    
    def match_best(self, face_images: List[np.ndarray]) -> Tuple[bool, float, int]:
        """
        Find the best matching face from a list.
        
        Args:
            face_images: List of BGR face images
            
        Returns:
            Tuple of (any_match, best_similarity, best_index)
        """
        if not face_images:
            return False, 0.0, -1
        
        best_similarity = 0.0
        best_index = -1
        
        for i, face_img in enumerate(face_images):
            is_match, similarity = self.match(face_img)
            if similarity > best_similarity:
                best_similarity = similarity
                best_index = i
        
        is_match = best_similarity >= self.threshold
        return is_match, best_similarity, best_index
    
    @property
    def has_reference(self) -> bool:
        """Check if a reference face is loaded."""
        return self._reference_embedding is not None
