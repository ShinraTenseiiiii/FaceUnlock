"""
Configuration loader for Face Wake System.
"""
import json
from pathlib import Path
from dataclasses import dataclass
from typing import Literal, Optional


@dataclass
class Config:
    """Configuration settings for the face wake system."""
    detector: Literal["opencv", "dino"] = "opencv"
    webcam_id: int = 0
    detection_confidence: float = 0.5
    face_match_threshold: float = 0.6
    check_interval_seconds: float = 1.0
    enrolled_faces_dir: str = "enrolled_faces"
    reference_image: Optional[str] = None
    show_preview: bool = True
    keystroke_to_simulate: str = "shift"
    cooldown_seconds: float = 5.0
    
    @classmethod
    def load(cls, config_path: str = "config.json") -> "Config":
        """Load configuration from JSON file."""
        path = Path(config_path)
        if path.exists():
            with open(path, "r") as f:
                data = json.load(f)
            return cls(**data)
        return cls()
    
    def save(self, config_path: str = "config.json") -> None:
        """Save configuration to JSON file."""
        with open(config_path, "w") as f:
            json.dump(self.__dict__, f, indent=4)


# Global config instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = Config.load()
    return _config
