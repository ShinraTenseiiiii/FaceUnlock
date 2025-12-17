"""
Face Enrollment Script.

Captures your face from webcam and saves it as the reference image
for the Face Wake System.
"""
import cv2
import sys
from pathlib import Path

from config import get_config, Config
from utils.camera import Camera
from detectors import get_detector


def main():
    """Capture and save reference face."""
    config = get_config()
    
    print("=" * 50)
    print("  Face Enrollment")
    print("=" * 50)
    print("\nThis will capture your face for recognition.")
    print("Press 'c' to capture, 'q' to quit.\n")
    
    # Initialize
    camera = Camera(device_id=config.webcam_id)
    if not camera.open():
        print("[ERROR] Failed to open camera!")
        sys.exit(1)
    
    detector = get_detector("opencv", confidence_threshold=0.5)
    
    enrolled_dir = Path(config.enrolled_faces_dir)
    enrolled_dir.mkdir(exist_ok=True)
    
    captured = False
    
    try:
        while True:
            frame = camera.capture_frame()
            if frame is None:
                continue
            
            # Detect faces
            detections = detector.detect(frame)
            
            # Draw face boxes
            for det in detections:
                x1, y1, x2, y2 = det.bbox
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Instructions
            status = f"Faces detected: {len(detections)}"
            cv2.putText(
                frame, status, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
            )
            cv2.putText(
                frame, "Press 'c' to capture, 'q' to quit", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1
            )
            
            cv2.imshow("Face Enrollment", frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('c'):
                if len(detections) == 0:
                    print("[Warning] No face detected! Try again.")
                elif len(detections) > 1:
                    print("[Warning] Multiple faces detected! Only your face should be visible.")
                else:
                    # Save the full frame (face detection area)
                    save_path = enrolled_dir / "reference_face.jpg"
                    
                    # Use face region with some context
                    det = detections[0]
                    x1, y1, x2, y2 = det.bbox
                    h, w = frame.shape[:2]
                    
                    # Expand region by 50%
                    pad_w = int((x2 - x1) * 0.5)
                    pad_h = int((y2 - y1) * 0.5)
                    x1 = max(0, x1 - pad_w)
                    y1 = max(0, y1 - pad_h)
                    x2 = min(w, x2 + pad_w)
                    y2 = min(h, y2 + pad_h)
                    
                    face_region = frame[y1:y2, x1:x2]
                    cv2.imwrite(str(save_path), face_region)
                    
                    print(f"\n[SUCCESS] Face saved to: {save_path}")
                    
                    # Update config
                    config.reference_image = str(save_path)
                    config.save()
                    print(f"[SUCCESS] Config updated with reference image path")
                    
                    captured = True
                    break
                    
    except KeyboardInterrupt:
        pass
    finally:
        camera.close()
        cv2.destroyAllWindows()
    
    if captured:
        print("\n" + "=" * 50)
        print("  Enrollment Complete!")
        print("=" * 50)
        print("\nYou can now run: python main.py")
    else:
        print("\n[Cancelled] No face was enrolled.")


if __name__ == "__main__":
    main()
