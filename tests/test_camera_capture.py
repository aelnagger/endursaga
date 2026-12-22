import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from endursaga.camera_capture import OpenCVCamera, PicameraZeroCamera, capture_image, main


class FakeCamera:
    def __init__(self):
        self.saved_paths = []

    def capture(self, output_path, use_video_port=False):
        self.saved_paths.append(str(output_path))
        Path(output_path).write_bytes(b"fake-image")


class CameraCaptureTests(unittest.TestCase):
    def test_capture_image_saves_file_to_requested_directory(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            camera = FakeCamera()
            image_path = capture_image(tmpdir, filename="die.jpg", camera=camera)

            self.assertTrue(image_path.exists())
            self.assertEqual(image_path.name, "die.jpg")
            self.assertEqual(camera.saved_paths, [str(image_path)])

    def test_capture_image_uses_default_filename_when_not_provided(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            camera = FakeCamera()
            image_path = capture_image(tmpdir, camera=camera)

            self.assertTrue(image_path.exists())
            self.assertEqual(image_path.name, "capture.jpg")

    def test_capture_image_requires_a_directory(self):
        with self.assertRaises(ValueError):
            capture_image("   ", camera=FakeCamera())

    def test_main_captures_image_from_cli_arguments(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            camera = FakeCamera()
            output_dir = Path(tmpdir)
            exit_code = main([str(output_dir), "--filename", "cli.jpg"], camera=camera)

            self.assertEqual(exit_code, 0)
            self.assertEqual(camera.saved_paths, [str(output_dir / "cli.jpg")])
            self.assertTrue((output_dir / "cli.jpg").exists())

    def test_capture_image_uses_picamzero_when_available(self):
        class FakePicamZeroCamera:
            def __init__(self):
                self.calls = []

            def capture(self, output_path, use_video_port=False):
                self.calls.append((output_path, use_video_port))
                Path(output_path).write_bytes(b"picamzero")

        fake_module = types.SimpleNamespace(Camera=FakePicamZeroCamera)

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.dict("sys.modules", {"picamzero": fake_module}):
                image_path = capture_image(tmpdir)

            self.assertTrue(image_path.exists())
            self.assertEqual(image_path.name, "capture.jpg")
            self.assertEqual(image_path.read_bytes(), b"picamzero")

    def test_usb_camera_captures_and_releases_selected_device(self):
        frame = types.SimpleNamespace(shape=(1080, 1920, 3))
        capture = Mock()
        capture.isOpened.return_value = True
        capture.read.return_value = (True, frame)

        def write_image(output_path, captured_frame):
            self.assertIs(captured_frame, frame)
            Path(output_path).write_bytes(b"usb-image")
            return True

        fake_cv2 = types.SimpleNamespace(
            CAP_PROP_FRAME_WIDTH=3,
            CAP_PROP_FRAME_HEIGHT=4,
            VideoCapture=Mock(return_value=capture),
            imwrite=Mock(side_effect=write_image),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch.dict("sys.modules", {"cv2": fake_cv2}):
                image_path = capture_image(tmpdir, camera=OpenCVCamera(device_index=2))
            self.assertEqual(image_path.read_bytes(), b"usb-image")

        fake_cv2.VideoCapture.assert_called_once_with(2)
        self.assertEqual(
            capture.set.call_args_list,
            [call(fake_cv2.CAP_PROP_FRAME_WIDTH, 1920), call(fake_cv2.CAP_PROP_FRAME_HEIGHT, 1080)],
        )
        capture.release.assert_called_once_with()

    def test_usb_camera_discards_warmup_frames_before_saving(self):
        warmup_frame = types.SimpleNamespace(shape=(1080, 1920, 3))
        captured_frame = types.SimpleNamespace(shape=(1080, 1920, 3))
        capture = Mock()
        capture.isOpened.return_value = True
        capture.read.side_effect = [
            (True, warmup_frame),
            (True, warmup_frame),
            (True, captured_frame),
        ]
        fake_cv2 = types.SimpleNamespace(
            CAP_PROP_FRAME_WIDTH=3,
            CAP_PROP_FRAME_HEIGHT=4,
            VideoCapture=Mock(return_value=capture),
            imwrite=Mock(return_value=True),
        )

        with patch.dict("sys.modules", {"cv2": fake_cv2}):
            OpenCVCamera().capture("unused.jpg", warmup_frames=2)

        self.assertEqual(capture.read.call_count, 3)
        fake_cv2.imwrite.assert_called_once_with("unused.jpg", captured_frame)
        capture.release.assert_called_once_with()

    def test_picamera_rejects_usb_only_warmup_setting(self):
        camera = Mock()

        with self.assertRaisesRegex(ValueError, "only supported by the USB camera"):
            PicameraZeroCamera(camera).capture("unused.jpg", warmup_frames=2)

        camera.capture.assert_not_called()

    def test_usb_camera_reports_when_requested_resolution_is_unavailable(self):
        frame = types.SimpleNamespace(shape=(480, 640, 3))
        capture = Mock()
        capture.isOpened.return_value = True
        capture.read.return_value = (True, frame)
        fake_cv2 = types.SimpleNamespace(
            CAP_PROP_FRAME_WIDTH=3,
            CAP_PROP_FRAME_HEIGHT=4,
            VideoCapture=Mock(return_value=capture),
            imwrite=Mock(),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = str(Path(tmpdir) / "unused.jpg")
            with patch.dict("sys.modules", {"cv2": fake_cv2}):
                with self.assertRaisesRegex(RuntimeError, "returned 640x480; requested 1920x1080"):
                    OpenCVCamera().capture(output_path)

        fake_cv2.imwrite.assert_not_called()
        capture.release.assert_called_once_with()

    def test_usb_camera_reports_failure_to_open_device(self):
        capture = Mock()
        capture.isOpened.return_value = False
        fake_cv2 = types.SimpleNamespace(VideoCapture=Mock(return_value=capture))

        with patch.dict("sys.modules", {"cv2": fake_cv2}):
            with self.assertRaisesRegex(RuntimeError, "Could not open USB camera device 0"):
                OpenCVCamera().capture("unused.jpg")

        capture.release.assert_called_once_with()

    def test_main_accepts_usb_camera_options(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_camera = OpenCVCamera(device_index=1)
            with patch("endursaga.camera_capture.create_camera", return_value=fake_camera) as create_camera:
                with patch("endursaga.camera_capture.capture_image") as capture:
                    capture.return_value = Path(tmpdir) / "usb.jpg"
                    exit_code = main(
                        [
                            tmpdir,
                            "--camera",
                            "usb",
                            "--device-index",
                            "1",
                            "--warmup-frames",
                            "45",
                        ]
                    )

        self.assertEqual(exit_code, 0)
        create_camera.assert_called_once_with("usb", 1, warmup_frames=45)
        capture.assert_called_once_with(tmpdir, filename="capture.jpg", camera=fake_camera)


if __name__ == "__main__":
    unittest.main()
