import argparse
import sys
from pathlib import Path
from typing import Literal, Optional, Protocol, Sequence


class CameraProtocol(Protocol):
    def capture(self, output_path: str) -> None:
        ...


class _PicameraZeroProtocol(Protocol):
    def capture(self, output_path: str, use_video_port: bool = False) -> None:
        ...


class PicameraZeroCamera:
    def __init__(self, camera: _PicameraZeroProtocol) -> None:
        self.camera = camera

    def capture(self, output_path: str) -> None:
        self.camera.capture(output_path, use_video_port=False)


class OpenCVCamera:
    def __init__(self, device_index: int = 0) -> None:
        self.device_index = device_index

    def capture(self, output_path: str) -> None:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("opencv-python-headless is required for USB camera captures") from exc

        camera = cv2.VideoCapture(self.device_index)
        try:
            if not camera.isOpened():
                raise RuntimeError(f"Could not open USB camera device {self.device_index}")

            captured, frame = camera.read()
            if not captured:
                raise RuntimeError(f"Could not capture a frame from USB camera device {self.device_index}")
            if not cv2.imwrite(output_path, frame):
                raise RuntimeError(f"Could not save captured image to {output_path}")
        finally:
            camera.release()


def create_camera(camera_type: Literal["picamera", "usb"] = "picamera", device_index: int = 0) -> CameraProtocol:
    if camera_type == "usb":
        return OpenCVCamera(device_index=device_index)
    if camera_type == "picamera":
        try:
            import picamzero
        except ImportError as exc:
            raise RuntimeError("picamzero is required for real captures on a Raspberry Pi") from exc

        return PicameraZeroCamera(picamzero.Camera())
    raise ValueError(f"Unsupported camera type: {camera_type}")


def capture_image(output_dir: str, filename: str = "capture.jpg", camera: Optional[CameraProtocol] = None) -> Path:
    if not output_dir or not output_dir.strip():
        raise ValueError("output_dir must be a non-empty string")

    target_dir = Path(output_dir).expanduser().resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    image_path = target_dir / filename

    if camera is None:
        camera = create_camera()

    camera.capture(str(image_path))
    return image_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Capture an image from a camera")
    parser.add_argument("output_dir", nargs="?", default=".", help="Directory where the captured image will be saved")
    parser.add_argument("--filename", default="capture.jpg", help="Name of the captured image file")
    parser.add_argument(
        "--camera",
        choices=("picamera", "usb"),
        default="picamera",
        help="Camera backend to use",
    )
    parser.add_argument(
        "--device-index",
        type=int,
        default=0,
        help="USB camera device index (default: 0)",
    )
    return parser


def main(args: Optional[Sequence[str]] = None, camera: Optional[CameraProtocol] = None) -> int:
    parser = build_parser()
    parsed_args = parser.parse_args(list(args) if args is not None else None)

    try:
        if camera is None:
            camera = create_camera(parsed_args.camera, parsed_args.device_index)
        image_path = capture_image(parsed_args.output_dir, filename=parsed_args.filename, camera=camera)
    except (RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(str(image_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
