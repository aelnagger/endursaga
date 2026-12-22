import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from endursaga.template_capture import capture_templates, main


class FakeCamera:
    def __init__(self) -> None:
        self.saved_paths: list[Path] = []

    def capture(self, output_path: str) -> None:
        image_path = Path(output_path)
        image_path.write_bytes(b"fake-image")
        self.saved_paths.append(image_path)


class TemplateCaptureTests(unittest.TestCase):
    def test_captures_samples_under_labels_without_overwriting(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            templates_dir = Path(tmpdir) / "templates"
            die_directory = templates_dir / "d20-green"
            existing_sample = die_directory / "7" / "sample-001.jpg"
            existing_sample.parent.mkdir(parents=True)
            existing_sample.write_bytes(b"existing-image")
            camera = FakeCamera()
            responses = iter(("", "7", "", "2", "q"))
            output = []
            expected_paths = [
                die_directory / "7" / "sample-002.jpg",
                die_directory / "2" / "sample-001.jpg",
            ]

            captured_count = capture_templates(
                str(templates_dir),
                die_name="d20-green",
                sides=20,
                first_face=1,
                camera=camera,
                input_fn=lambda _: next(responses),
                output_fn=output.append,
                gpio_driver=Mock(),
                pulse_seconds=0.001,
                settle_seconds=0,
            )
            self.assertEqual(existing_sample.read_bytes(), b"existing-image")
            self.assertTrue(all(path.read_bytes() == b"fake-image" for path in expected_paths))

        self.assertEqual(captured_count, 2)
        self.assertEqual(len(camera.saved_paths), 2)
        self.assertTrue(all(not path.exists() for path in camera.saved_paths))
        self.assertEqual(len(output), 3)

    def test_invalid_face_labels_do_not_save_captured_image(self):
        camera = FakeCamera()
        responses = iter(("", "not-a-face", "21", "q"))
        output = []

        with tempfile.TemporaryDirectory() as tmpdir:
            captured_count = capture_templates(
                tmpdir,
                die_name="d20",
                sides=20,
                first_face=1,
                camera=camera,
                input_fn=lambda _: next(responses),
                output_fn=output.append,
                gpio_driver=Mock(),
            )

        self.assertEqual(captured_count, 0)
        self.assertEqual(len(camera.saved_paths), 1)
        self.assertEqual(len(output), 3)

    def test_pulses_then_waits_then_captures_each_valid_face(self):
        events = []
        camera = FakeCamera()
        camera.capture = Mock(
            side_effect=lambda path: (events.append("capture"), Path(path).write_bytes(b"fake-image"))
        )
        responses = iter(("", "3", "q"))
        controller = Mock()
        controller.pulse_once.side_effect = lambda **kwargs: events.append("pulse")

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("endursaga.template_capture.MosfetPulseController", return_value=controller):
                captured_count = capture_templates(
                    tmpdir,
                    die_name="d4",
                    sides=4,
                    first_face=1,
                    camera=camera,
                    input_fn=lambda prompt: events.append(
                        "ready" if prompt.startswith("Press Enter") else "label"
                    )
                    or next(responses),
                    output_fn=Mock(),
                    pulse_seconds=0.25,
                    settle_seconds=0.5,
                    pause=lambda seconds: events.append(("settle", seconds)),
                )

        self.assertEqual(captured_count, 1)
        self.assertEqual(events, ["ready", "pulse", ("settle", 0.5), "capture", "label", "ready"])
        controller.pulse_once.assert_called_once_with(duration_seconds=0.25)
        controller.close.assert_called_once_with()

    def test_default_pulse_duration_is_quarter_second_without_settle_delay(self):
        responses = iter(("", "1", "q"))
        controller = Mock()
        pause = Mock()

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("endursaga.template_capture.MosfetPulseController", return_value=controller):
                capture_templates(
                    tmpdir,
                    die_name="d4",
                    sides=4,
                    first_face=1,
                    camera=FakeCamera(),
                    input_fn=lambda _: next(responses),
                    output_fn=Mock(),
                    pause=pause,
                )

        controller.pulse_once.assert_called_once_with(duration_seconds=0.25)
        pause.assert_not_called()

    def test_cli_selects_camera_and_warmup_configuration(self):
        camera = FakeCamera()
        responses = iter(("q",))

        with patch("endursaga.template_capture.create_camera", return_value=camera) as create_camera:
            result = main(
                [
                    "--camera",
                    "usb",
                    "--die-name",
                    "d6",
                    "--device-index",
                    "1",
                    "--warmup-frames",
                    "45",
                ],
                input_fn=lambda _: next(responses),
                output_fn=Mock(),
            )

        self.assertEqual(result, 0)
        create_camera.assert_called_once_with("usb", 1, warmup_frames=45)

    def test_cli_passes_mosfet_timing_and_gpio_driver(self):
        camera = FakeCamera()
        gpio_driver = Mock()
        responses = iter(("", "1", "q"))

        with tempfile.TemporaryDirectory() as templates_dir:
            with patch("endursaga.template_capture.MosfetPulseController") as controller_class:
                result = main(
                    [
                        "--die-name",
                        "d4",
                        "--templates-dir",
                        templates_dir,
                        "--pulse-seconds",
                        "0.25",
                        "--settle-seconds",
                        "0.5",
                    ],
                    camera=camera,
                    gpio_driver=gpio_driver,
                    input_fn=lambda _: next(responses),
                    output_fn=Mock(),
                    pause=Mock(),
                )

        self.assertEqual(result, 0)
        controller_class.assert_called_once_with(gpio_driver=gpio_driver)
        controller_class.return_value.pulse_once.assert_called_once_with(duration_seconds=0.25)

    def test_rejects_die_name_that_is_not_a_directory_name(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(ValueError, "directory name"):
                capture_templates(
                    tmpdir,
                    die_name="../other-die",
                    sides=4,
                    first_face=1,
                    camera=FakeCamera(),
                    input_fn=lambda _: "q",
                )


if __name__ == "__main__":
    unittest.main()
