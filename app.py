import argparse

from src.config import Settings


def main():
    parser = argparse.ArgumentParser(description="Face recognition attendance application.")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0).")
    parser.add_argument("--threshold", type=float, default=1.10, help="Face embedding distance threshold.")
    parser.add_argument("--confidence", type=float, default=0.45, help="Face detector confidence threshold.")
    args = parser.parse_args()

    settings = Settings(
        camera_index=args.camera,
        recognition_distance_threshold=args.threshold,
        detection_confidence=args.confidence,
    ).validate()

    # Import GUI only when the application is actually launched. No camera/model work on module import.
    from src.ui import FaceAttendanceApp
    FaceAttendanceApp(settings).run()


if __name__ == "__main__":
    main()
