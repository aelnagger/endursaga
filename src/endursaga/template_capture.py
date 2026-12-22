import argparse
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

from gpiozero.exc import GPIOZeroError

from endursaga.camera_capture import CameraProtocol, capture_image, create_camera
from endursaga.dice_vision import SUPPORTED_SIDES
from endursaga.mosfet_pulse import GPIOOutput, MosfetPulseController


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Capture labeled die-face templates")
    parser.add_argument("--templates-dir", default="templates", help="Root directory for die template sets")
    parser.add_argument("--die-name", required=True, help="Name used for this die's template directory")
    parser.add_argument(
        "--sides",
        type=int,
        choices=SUPPORTED_SIDES,
        default=20,
        help="Number of die faces",
    )
    parser.add_argument(
        "--first-face",
        type=int,
        choices=(0, 1),
        default=1,
        help="Lowest face label (use 0 for a d10 labeled 0-9)",
    )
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
    parser.add_argument(
        "--warmup-frames",
        type=int,
        default=0,
        help="USB camera frames to discard before each capture",
    )
    parser.add_argument("--pulse-seconds", type=float, default=0.25, help="Duration of each GPIO pulse")
    parser.add_argument(
        "--settle-seconds",
        type=float,
        default=0.0,
        help="Delay between the pulse and image capture",
    )
    return parser


def _next_sample_filename(face_directory: Path) -> str:
    sample_number = 1
    while (face_directory / f"sample-{sample_number:03d}.jpg").exists():
        sample_number += 1
    return f"sample-{sample_number:03d}.jpg"


def _validate_die_name(die_name: str) -> None:
    if (
        not die_name
        or die_name in (".", "..")
        or die_name != die_name.strip()
        or "/" in die_name
        or "\\" in die_name
        or "\0" in die_name
    ):
        raise ValueError("die_name must be a non-empty directory name without path separators")


def capture_templates(
    templates_dir: str,
    die_name: str,
    sides: int,
    first_face: int,
    camera: CameraProtocol,
    input_fn: Optional[Callable[[str], str]] = None,
    output_fn: Optional[Callable[[str], None]] = None,
    gpio_driver: Optional[GPIOOutput] = None,
    pulse_seconds: float = 0.25,
    settle_seconds: float = 0.0,
    pause: Optional[Callable[[float], None]] = None,
) -> int:
    if sides not in SUPPORTED_SIDES:
        raise ValueError(f"sides must be one of {SUPPORTED_SIDES}")
    if first_face not in (0, 1):
        raise ValueError("first_face must be 0 or 1")
    if pulse_seconds <= 0:
        raise ValueError("pulse_seconds must be greater than 0")
    if settle_seconds < 0:
        raise ValueError("settle_seconds must be greater than or equal to 0")
    _validate_die_name(die_name)

    read_input = input_fn or input
    write_output = output_fn or print
    wait = pause or time.sleep
    template_root = (Path(templates_dir).expanduser() / die_name).resolve()
    valid_faces = range(first_face, first_face + sides)
    captured_count = 0
    controller: Optional[MosfetPulseController] = None

    try:
        while True:
            try:
                response = read_input("Press Enter to pulse and capture, or q to quit: ")
            except EOFError:
                write_output("Finished template capture.")
                return captured_count

            if response.strip().lower() in ("q", "quit"):
                write_output("Finished template capture.")
                return captured_count

            if response.strip():
                write_output("Press Enter to capture, or q to quit.")
                continue

            if controller is None:
                controller = MosfetPulseController(gpio_driver=gpio_driver)
            controller.pulse_once(duration_seconds=pulse_seconds)
            if settle_seconds > 0:
                wait(settle_seconds)

            template_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".pending-", dir=template_root) as pending_directory:
                pending_path = capture_image(pending_directory, filename="capture.jpg", camera=camera)

                while True:
                    try:
                        response = read_input(
                            f"Captured image. Enter the landed face ({first_face}-{first_face + sides - 1}), "
                            "or q to discard and quit: "
                        )
                    except EOFError:
                        write_output("Discarded unlabeled image. Finished template capture.")
                        return captured_count

                    if response.strip().lower() in ("q", "quit"):
                        write_output("Discarded unlabeled image. Finished template capture.")
                        return captured_count

                    try:
                        face = int(response)
                    except ValueError:
                        write_output("Enter the landed face as a number, or q to discard and quit.")
                        continue

                    if face not in valid_faces:
                        write_output(f"Face label must be between {first_face} and {first_face + sides - 1}.")
                        continue

                    face_directory = template_root / str(face)
                    filename = _next_sample_filename(face_directory)
                    face_directory.mkdir(parents=True, exist_ok=True)
                    image_path = pending_path.replace(face_directory / filename)
                    write_output(f"Saved template: {image_path}")
                    break

            captured_count += 1
    finally:
        if controller is not None:
            controller.close()


def main(
    args: Optional[Sequence[str]] = None,
    camera: Optional[CameraProtocol] = None,
    gpio_driver: Optional[GPIOOutput] = None,
    input_fn: Optional[Callable[[str], str]] = None,
    output_fn: Optional[Callable[[str], None]] = None,
    pause: Optional[Callable[[float], None]] = None,
) -> int:
    parsed_args = build_parser().parse_args(list(args) if args is not None else None)

    try:
        if camera is None:
            camera = create_camera(
                parsed_args.camera,
                parsed_args.device_index,
                warmup_frames=parsed_args.warmup_frames,
            )
        capture_templates(
            templates_dir=parsed_args.templates_dir,
            die_name=parsed_args.die_name,
            sides=parsed_args.sides,
            first_face=parsed_args.first_face,
            camera=camera,
            input_fn=input_fn,
            output_fn=output_fn,
            gpio_driver=gpio_driver,
            pulse_seconds=parsed_args.pulse_seconds,
            settle_seconds=parsed_args.settle_seconds,
            pause=pause,
        )
    except (GPIOZeroError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
