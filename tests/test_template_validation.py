import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from endursaga.template_validation import validate_templates


class TemplateValidationTests(unittest.TestCase):
    def test_requires_independent_samples_for_every_face(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            template_root = Path(temporary_directory)
            for face in range(1, 5):
                face_directory = template_root / str(face)
                face_directory.mkdir()
                self._write_face_image(face_directory / "sample-001.png", face)

            with self.assertRaisesRegex(ValueError, "at least two image files per face"):
                validate_templates(template_root, sides=4)

    def test_leave_one_out_classifies_samples_without_matching_them_to_themselves(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            template_root = Path(temporary_directory)
            for face in range(1, 5):
                face_directory = template_root / str(face)
                face_directory.mkdir()
                self._write_face_image(face_directory / "sample-001.png", face)
                self._write_face_image(face_directory / "sample-002.png", face)

            results = validate_templates(template_root, sides=4)

        self.assertEqual(len(results), 8)
        self.assertTrue(all(result.predicted == result.expected for result in results))

    @staticmethod
    def _write_face_image(path: Path, face: int) -> None:
        image = np.full((240, 360, 3), (0, 220, 255), dtype=np.uint8)
        cv2.putText(image, str(face), (45, 175), cv2.FONT_HERSHEY_SIMPLEX, 4, (200, 0, 0), 8)
        if not cv2.imwrite(str(path), image):
            raise AssertionError(f"Could not write test template {path}")


if __name__ == "__main__":
    unittest.main()
