import argparse
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from endursaga.dice_vision import IMAGE_SUFFIXES, SUPPORTED_SIDES, OrbDieRecognizer


@dataclass(frozen=True)
class ValidationResult:
    image_path: Path
    expected: int
    predicted: Optional[int]


def validate_templates(
    templates_dir: Path,
    sides: int,
    first_face: int = 1,
) -> list[ValidationResult]:
    if sides not in SUPPORTED_SIDES:
        raise ValueError(f"sides must be one of {SUPPORTED_SIDES}")
    if first_face not in (0, 1):
        raise ValueError("first_face must be 0 or 1")

    template_root = Path(templates_dir).expanduser()
    if not template_root.is_dir():
        raise FileNotFoundError(f"Template directory not found: {template_root}")

    images_by_face = {
        face: sorted(
            image_path
            for image_path in (template_root / str(face)).iterdir()
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES
        )
        if (template_root / str(face)).is_dir()
        else []
        for face in range(first_face, first_face + sides)
    }
    insufficient_faces = [face for face, images in images_by_face.items() if len(images) < 2]
    if insufficient_faces:
        raise ValueError(
            "Leave-one-out validation requires at least two image files per face; "
            f"insufficient samples for labels: {insufficient_faces}"
        )

    results = []
    for expected, image_paths in images_by_face.items():
        for query_path in image_paths:
            with tempfile.TemporaryDirectory() as temporary_directory:
                fold_root = Path(temporary_directory)
                for face, template_paths in images_by_face.items():
                    face_directory = fold_root / str(face)
                    face_directory.mkdir()
                    for template_path in template_paths:
                        if template_path != query_path:
                            shutil.copy2(template_path, face_directory / template_path.name)

                recognizer = OrbDieRecognizer(fold_root, sides=sides, first_face=first_face)
                predicted = recognizer.evaluate(query_path)
                results.append(ValidationResult(query_path, expected, predicted))

    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Measure ORB template recognition with leave-one-out validation")
    parser.add_argument("--templates-dir", required=True, help="Die-specific root containing one folder per face")
    parser.add_argument("--sides", type=int, choices=SUPPORTED_SIDES, required=True, help="Number of die faces")
    parser.add_argument(
        "--first-face",
        type=int,
        choices=(0, 1),
        default=1,
        help="Lowest face label (use 0 for a d10 labeled 0-9)",
    )
    return parser


def main(args: Optional[Sequence[str]] = None) -> int:
    parsed_args = build_parser().parse_args(list(args) if args is not None else None)

    try:
        results = validate_templates(
            Path(parsed_args.templates_dir),
            sides=parsed_args.sides,
            first_face=parsed_args.first_face,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    correct = sum(result.predicted == result.expected for result in results)
    for result in results:
        status = "correct" if result.predicted == result.expected else "incorrect"
        print(f"{result.image_path}: expected {result.expected}, predicted {result.predicted} ({status})")
    print(f"Leave-one-out accuracy: {correct}/{len(results)} ({correct / len(results):.1%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
