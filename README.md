# Face Wake System 🔓

A Python-based system that detects your face via webcam and **automatically wakes your PC** from sleep by simulating keystrokes.

## Features

- 📷 **Real-time face detection** using OpenCV or Grounding DINO
- 🎯 **Face recognition** using CLIP embeddings
- ⌨️ **Automatic keystroke simulation** to wake PC when your face is detected
- ⚡ **CUDA GPU acceleration** for fast inference
- ✅ **Live preview window** to see detections

## Quick Start

### 1. Install UV (if not installed)
```powershell
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. Create Virtual Environment & Install Dependencies
```bash
cd x:\python\face
uv venv
.venv\Scripts\activate
uv pip install -e .
```

### 3. Enroll Your Face
Run the enrollment script and press 'c' when your face is visible:
```bash
python enroll_face.py
```

Or, if you already have a photo of yourself, update `config.json`:
```json
{
    "reference_image": "path/to/your/photo.jpg"
}
```

### 4. Run the System
```bash
python main.py
```

Press `q` to quit the preview window.

## Configuration

Edit `config.json` to customize:

| Setting | Description | Default |
|---------|-------------|---------|
| `detector` | `"opencv"` or `"dino"` | `"opencv"` |
| `webcam_id` | Webcam device ID | `0` |
| `detection_confidence` | Min confidence for face detection | `0.5` |
| `face_match_threshold` | Min similarity for face match | `0.6` |
| `check_interval_seconds` | Seconds between checks | `1.0` |
| `reference_image` | Path to your face photo | `null` |
| `show_preview` | Show live preview window | `true` |
| `keystroke_to_simulate` | Key to press on wake | `"shift"` |
| `cooldown_seconds` | Min seconds between keystrokes | `5.0` |

## Detector Options

### OpenCV (Lightweight - Recommended for CPU)
- Uses Haar cascades for face detection
- Fast, lightweight, works on any system
- Set `"detector": "opencv"` in config

### Grounding DINO (Advanced - Requires GPU)
- State-of-the-art vision transformer
- More accurate but slower
- Requires NVIDIA GPU with CUDA
- Set `"detector": "dino"` in config

## Project Structure

```
face/
├── main.py              # Main application
├── enroll_face.py       # Face enrollment script
├── config.py            # Config loader
├── config.json          # Settings
├── pyproject.toml       # UV/pip dependencies
├── detectors/
│   ├── base.py          # Base detector class
│   ├── opencv_detector.py  # OpenCV implementation
│   └── dino_detector.py    # DINO implementation
├── recognition/
│   └── face_matcher.py  # CLIP-based face matching
├── utils/
│   ├── camera.py        # Webcam capture
│   └── wake_controller.py  # Keystroke simulation
└── enrolled_faces/      # Your enrolled face images
```

## How It Works

1. **Webcam Capture**: Continuously grabs frames from your webcam
2. **Face Detection**: Detects faces using OpenCV or DINO
3. **Face Matching**: Compares detected faces against your enrolled face using CLIP embeddings
4. **Wake PC**: When your face matches, simulates a keystroke (Shift key) to wake PC from sleep

## Requirements

- Python 3.10+
- Windows (for keystroke simulation)
- Webcam
- NVIDIA GPU with CUDA (recommended, required for DINO)

## Troubleshooting

### Camera not opening
- Check webcam ID in config (try `0`, `1`, etc.)
- Ensure no other app is using the camera

### Low match accuracy
- Ensure good lighting when enrolling
- Lower `face_match_threshold` in config (try `0.5`)
- Re-enroll with a clearer photo

### DINO not loading
- Ensure CUDA is installed: `nvidia-smi`
- Install PyTorch with CUDA: `uv pip install torch --index-url https://download.pytorch.org/whl/cu121`
