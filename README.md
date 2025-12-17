# Face Wake System

A Python-based system that automatically wakes your PC from sleep when your face is detected through the webcam.

## Overview

Face Wake System continuously monitors your webcam for your face. When you sit down in front of your computer, it detects your face, matches it against your enrolled reference image, and simulates a keystroke to wake the PC from sleep mode.

## Features

- **Real-time Face Detection** - Supports both OpenCV (lightweight) and Grounding DINO (advanced)
- **Face Recognition** - Uses CLIP embeddings for accurate face matching
- **Automatic Wake** - Simulates keystrokes to wake PC from sleep
- **Configurable** - Easy JSON-based configuration
- **Live Preview** - Optional real-time detection preview window
- **GPU Acceleration** - CUDA support for faster inference

## Requirements

- Python 3.10 or higher
- Windows OS
- Webcam
- NVIDIA GPU with CUDA (recommended for DINO detector)

## Installation

### 1. Clone or Download

Download this repository to your machine.

### 2. Create Virtual Environment

```bash
cd x:\python\face
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install opencv-python numpy pynput pillow torch torchvision transformers supervision
```

For GPU acceleration (recommended):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## Quick Start

### 1. Enroll Your Face

Run the enrollment script to capture your reference face:

```bash
python enroll_face.py
```

**Instructions:**
- Position your face in the webcam view
- Press `c` to capture your face
- Press `q` to quit

Your face will be saved to `enrolled_faces/reference_face.jpg` and the config will be updated automatically.

**Alternative:** If you already have a photo, place it in the `enrolled_faces` folder and update `config.json`:

```json
{
    "reference_image": "enrolled_faces/my_photo.jpg"
}
```

### 2. Run the System

```bash
python main.py
```

The system will:
- Open your webcam
- Continuously detect faces
- Match detected faces against your reference
- Simulate a keystroke when your face is detected
- Show a live preview window (press `q` to quit)

## Configuration

Edit `config.json` to customize behavior:

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `detector` | string | `"opencv"` | Face detector to use: `"opencv"` or `"dino"` |
| `webcam_id` | int | `0` | Webcam device ID (0 for default) |
| `detection_confidence` | float | `0.5` | Minimum confidence for face detection |
| `face_match_threshold` | float | `0.6` | Minimum similarity for face match (0-1) |
| `check_interval_seconds` | float | `1.0` | Seconds between detection checks |
| `enrolled_faces_dir` | string | `"enrolled_faces"` | Directory for enrolled faces |
| `reference_image` | string | `null` | Path to your reference face image |
| `show_preview` | bool | `true` | Show live preview window |
| `keystroke_to_simulate` | string | `"shift"` | Key to press on wake |
| `cooldown_seconds` | float | `5.0` | Minimum seconds between keystrokes |

### Detector Options

**OpenCV (Default)**
- Fast and lightweight
- Works on CPU
- Good for most use cases
- Uses Haar cascades or DNN

**Grounding DINO**
- State-of-the-art detection
- More accurate
- Requires GPU for acceptable performance
- Larger model download (~2GB)

### Adjusting Face Match Threshold

If the system is not recognizing your face:
- Lower the `face_match_threshold` (try `0.5` or `0.4`)
- Ensure good lighting when enrolling
- Re-enroll with a clearer photo

If the system matches too many false positives:
- Increase the `face_match_threshold` (try `0.7` or `0.8`)

## How It Works

1. **Webcam Capture** - Continuously captures frames from your webcam
2. **Face Detection** - Detects faces using OpenCV or DINO
3. **Face Matching** - Compares detected faces against your enrolled reference using CLIP embeddings
4. **Wake Trigger** - When a match is found, simulates a keystroke (Shift key by default)
5. **Cooldown** - Waits for cooldown period before sending another keystroke

## Project Structure

```
face/
├── main.py                    # Main application entry point
├── enroll_face.py            # Face enrollment script
├── config.py                 # Configuration loader
├── config.json               # User configuration
├── pyproject.toml            # Project dependencies
├── README.md                 # This file
├── .gitignore                # Git ignore rules
├── detectors/
│   ├── __init__.py
│   ├── base.py               # Base detector class
│   ├── opencv_detector.py   # OpenCV implementation
│   └── dino_detector.py     # Grounding DINO implementation
├── recognition/
│   ├── __init__.py
│   └── face_matcher.py      # CLIP-based face matching
├── utils/
│   ├── __init__.py
│   ├── camera.py            # Webcam capture utilities
│   └── wake_controller.py  # Keystroke simulation
└── enrolled_faces/          # Your enrolled face images
```

## Troubleshooting

### Camera Not Opening

- Check the `webcam_id` in config (try `0`, `1`, `2`)
- Ensure no other application is using the webcam
- Verify webcam permissions in Windows settings

### Module Not Found Errors

Make sure the virtual environment is activated:

```bash
.venv\Scripts\activate
```

Then reinstall dependencies:

```bash
pip install opencv-python numpy pynput pillow torch torchvision transformers supervision
```

### Low Face Match Accuracy

- Ensure good lighting when enrolling your face
- Lower `face_match_threshold` in config.json
- Re-enroll with multiple angles
- Try using a higher quality reference photo

### DINO Detector Not Loading

- Ensure CUDA is installed: `nvidia-smi`
- Install PyTorch with CUDA support:
  ```bash
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
  ```
- Check GPU memory (DINO requires ~2GB VRAM)

### System Not Waking PC

- Verify Windows sleep settings allow keyboard wake
- Try different keys in `keystroke_to_simulate` (`"space"`, `"enter"`)
- Check if the system prevents apps from waking the PC

## Technical Details

### Face Detection

- **OpenCV**: Uses Haar cascades or DNN-based detection
- **DINO**: Uses Grounding DINO with text prompt "face"

### Face Recognition

- Extracts CLIP embeddings from detected faces
- Compares using cosine similarity
- Threshold-based matching

### Wake Mechanism

- Uses `pynput` library to simulate keyboard input
- Configurable key and cooldown period
- Non-invasive wake method

## License

This project is open source and available for personal use.

## Credits

Built with:
- OpenCV for computer vision
- HuggingFace Transformers for CLIP and DINO models
- PyTorch for deep learning
- pynput for keyboard simulation

## Support

For issues or questions, please check the troubleshooting section above or review the code comments in the source files.
