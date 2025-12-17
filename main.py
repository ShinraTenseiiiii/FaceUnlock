"""
Face Wake System - Main entry point.

Continuously monitors webcam and wakes PC when your face is detected.
"""
import time
import sys
import cv2
from pathlib import Path

from config import get_config
from utils.camera import Camera
from utils.wake_controller import WakeController
from detectors import get_detector, FaceDetection
from recognition import FaceMatcher


def draw_detection(
    frame, 
    detection: FaceDetection, 
    is_match: bool, 
    similarity: float
) -> None:
    """Draw detection box and info on frame."""
    x1, y1, x2, y2 = detection.bbox
    
    color = (0, 255, 0) if is_match else (0, 0, 255)
    label = f"Match: {similarity:.2f}" if is_match else f"No Match: {similarity:.2f}"
    
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        frame, label, (x1, y1 - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
    )


def main():
    """Main application loop."""
    config = get_config()
    
    print("=" * 50)
    print("  Face Wake System")
    print("=" * 50)
    print(f"  Detector: {config.detector}")
    print(f"  Webcam ID: {config.webcam_id}")
    print(f"  Match Threshold: {config.face_match_threshold}")
    print(f"  Check Interval: {config.check_interval_seconds}s")
    print(f"  Show Preview: {config.show_preview}")
    print("=" * 50)
    
    # Check for reference image
    if config.reference_image is None:
        print("\n[ERROR] No reference image configured!")
        print("Please set 'reference_image' in config.json to your face photo path.")
        print("Or run: python enroll_face.py")
        sys.exit(1)
    
    ref_path = Path(config.reference_image)
    if not ref_path.exists():
        print(f"\n[ERROR] Reference image not found: {config.reference_image}")
        sys.exit(1)
    
    # Initialize components
    print("\n[Init] Loading detector...")
    detector = get_detector(
        config.detector,
        confidence_threshold=config.detection_confidence
    )
    print(f"[Init] Using: {detector.name()}")
    
    print("[Init] Loading face matcher...")
    matcher = FaceMatcher(
        threshold=config.face_match_threshold,
        device="cuda"
    )
    
    print("[Init] Loading reference face...")
    if not matcher.load_reference(str(ref_path)):
        print("[ERROR] Failed to load reference face!")
        sys.exit(1)
    
    print("[Init] Initializing wake controller...")
    wake_ctrl = WakeController(
        key=config.keystroke_to_simulate,
        cooldown=config.cooldown_seconds
    )
    
    print("[Init] Opening camera...")
    camera = Camera(device_id=config.webcam_id)
    if not camera.open():
        print("[ERROR] Failed to open camera!")
        sys.exit(1)
    
    print("\n[Running] Monitoring for your face... Press 'q' to quit.\n")
    
    try:
        while True:
            frame = camera.capture_frame()
            if frame is None:
                print("[Warning] Failed to capture frame, retrying...")
                time.sleep(0.5)
                continue
            
            # Detect faces
            detections = detector.detect(frame)
            
            face_matched = False
            best_similarity = 0.0
            
            for detection in detections:
                is_match, similarity = matcher.match(detection.face_image)
                
                if similarity > best_similarity:
                    best_similarity = similarity
                
                if is_match:
                    face_matched = True
                
                if config.show_preview:
                    draw_detection(frame, detection, is_match, similarity)
            
            # Wake PC if face matched
            if face_matched:
                if wake_ctrl.wake():
                    print(f"[WAKE] Face detected! Similarity: {best_similarity:.2f} - Sending keystroke")
            
            # Show preview window
            if config.show_preview:
                status = "MATCHED" if face_matched else "No match"
                cv2.putText(
                    frame, f"Status: {status}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
                )
                
                cv2.imshow("Face Wake System", frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
            
            time.sleep(config.check_interval_seconds)
            
    except KeyboardInterrupt:
        print("\n[Stopped] Shutting down...")
    finally:
        camera.close()
        cv2.destroyAllWindows()
        print("[Done] Face Wake System stopped.")


if __name__ == "__main__":
    main()
