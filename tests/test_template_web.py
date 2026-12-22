import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import Mock, patch

from endursaga.template_web import (
    PendingCaptureError,
    TemplateCaptureService,
    _handler_for,
)


class FakeCamera:
    def capture(self, output_path: str) -> None:
        Path(output_path).write_bytes(b"fake-image")


class TemplateCaptureServiceTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.gpio_driver = Mock()
        self.controller_patcher = patch("endursaga.template_web.MosfetPulseController")
        self.controller_class = self.controller_patcher.start()
        self.service = TemplateCaptureService(
            templates_dir=self.temporary_directory.name,
            die_name="d4-caltrop",
            sides=4,
            first_face=1,
            camera=FakeCamera(),
            gpio_driver=self.gpio_driver,
            pulse_seconds=0.25,
            settle_seconds=0.5,
            pause=Mock(),
        )

    def tearDown(self):
        self.service.close()
        self.controller_patcher.stop()
        self.temporary_directory.cleanup()

    def test_capture_is_pending_until_labeled_and_saved_under_face(self):
        capture_id = self.service.capture()

        self.assertEqual(self.service.read_pending_image(capture_id), b"fake-image")
        self.assertEqual(self.service.state()["capture_id"], capture_id)
        self.assertEqual(self.service.state()["counts"], {1: 0, 2: 0, 3: 0, 4: 0})
        self.controller_class.assert_called_once_with(gpio_driver=self.gpio_driver)

        saved_as, counts = self.service.save(capture_id, 3)

        self.assertEqual(saved_as, "3/sample-001.jpg")
        self.assertEqual(counts, {1: 0, 2: 0, 3: 1, 4: 0})
        saved_image = Path(self.temporary_directory.name) / "d4-caltrop" / saved_as
        self.assertEqual(saved_image.read_bytes(), b"fake-image")
        self.assertIsNone(self.service.state()["capture_id"])
        self.controller_class.return_value.pulse_once.assert_called_once_with(duration_seconds=0.25)
        self.controller_class.return_value.close.assert_not_called()

    def test_pulses_then_settles_then_captures(self):
        events = []

        class RecordingCamera:
            def capture(self, output_path: str) -> None:
                events.append("capture")
                Path(output_path).write_bytes(b"fake-image")

        self.service.camera = RecordingCamera()
        self.controller_class.return_value.pulse_once.side_effect = lambda **kwargs: events.append("pulse")
        self.service.pause = lambda seconds: events.append(("settle", seconds))

        self.service.capture()

        self.assertEqual(events, ["pulse", ("settle", 0.5), "capture"])

    def test_default_pulse_duration_is_quarter_second_without_settle_delay(self):
        pause = Mock()
        service = TemplateCaptureService(
            self.temporary_directory.name,
            "d4",
            4,
            1,
            FakeCamera(),
            gpio_driver=self.gpio_driver,
            pause=pause,
        )
        try:
            service.capture()
        finally:
            service.close()

        self.controller_class.return_value.pulse_once.assert_called_once_with(duration_seconds=0.25)
        pause.assert_not_called()

    def test_prevents_another_roll_until_pending_image_is_labeled_or_discarded(self):
        capture_id = self.service.capture()

        with self.assertRaises(PendingCaptureError):
            self.service.capture()

        self.service.discard(capture_id)
        self.assertIsNone(self.service.state()["capture_id"])
        self.controller_class.return_value.pulse_once.assert_called_once_with(duration_seconds=0.25)

    def test_rejects_invalid_face_and_unknown_capture(self):
        capture_id = self.service.capture()

        with self.assertRaises(ValueError):
            self.service.save(capture_id, 5)
        with self.assertRaises(KeyError):
            self.service.save("not-current", 2)

    def test_lists_and_reads_saved_face_samples(self):
        capture_id = self.service.capture()
        self.service.save(capture_id, 2)

        self.assertEqual(self.service.list_samples(2), ["sample-001.jpg"])
        self.assertEqual(self.service.read_sample_image(2, "sample-001.jpg"), b"fake-image")
        with self.assertRaises(ValueError):
            self.service.read_sample_image(2, "../sample-001.jpg")

    def test_rejects_unsafe_die_directory_name(self):
        with self.assertRaisesRegex(ValueError, "directory name"):
            TemplateCaptureService(
                self.temporary_directory.name,
                "../outside",
                4,
                1,
                FakeCamera(),
            )

    def test_can_select_profile_after_server_starts_unconfigured(self):
        service = TemplateCaptureService(
            self.temporary_directory.name,
            None,
            None,
            1,
            FakeCamera(),
        )
        try:
            initial_state = service.state()
            self.assertFalse(initial_state["configured"])
            self.assertEqual(initial_state["die_names"], ["d4-caltrop"])

            state = service.configure("d6-blue", 6)

            self.assertTrue(state["configured"])
            self.assertEqual(state["die_name"], "d6-blue")
            self.assertEqual(state["sides"], 6)
            self.assertEqual(state["face_labels"], [1, 2, 3, 4, 5, 6])
            self.assertIn("d6-blue", state["die_names"])
        finally:
            service.close()


class TemplateCaptureHttpTests(unittest.TestCase):
    def test_http_app_requires_token_for_capture_api_and_serves_pending_photo(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("endursaga.template_web.MosfetPulseController") as controller_class:
                service = TemplateCaptureService(
                    templates_dir=tmpdir,
                    die_name=None,
                    sides=None,
                    first_face=1,
                    camera=FakeCamera(),
                    gpio_driver=Mock(),
                    settle_seconds=0,
                )
                server = ThreadingHTTPServer(("127.0.0.1", 0), _handler_for(service, "test-secret"))
                server.daemon_threads = True
                thread = threading.Thread(target=server.serve_forever)
                thread.start()
                base_url = f"http://127.0.0.1:{server.server_port}"

                try:
                    with self.assertRaises(HTTPError) as unauthorized:
                        urlopen(Request(f"{base_url}/api/state"))
                    self.assertEqual(unauthorized.exception.code, 401)
                    controller_class.assert_not_called()

                    with urlopen(f"{base_url}/") as response:
                        page = response.read().decode()
                    self.assertIn('id="die-select"', page)
                    self.assertIn('id="sides"', page)

                    configure_request = Request(
                        f"{base_url}/api/configure",
                        data=json.dumps({"die_name": "d4-caltrop", "sides": 4}).encode(),
                        method="POST",
                        headers={
                            "Authorization": "Bearer test-secret",
                            "Content-Type": "application/json",
                        },
                    )
                    with urlopen(configure_request) as response:
                        configuration = json.loads(response.read())
                    self.assertEqual(configuration["die_name"], "d4-caltrop")
                    self.assertEqual(configuration["face_labels"], [1, 2, 3, 4])

                    request = Request(
                        f"{base_url}/api/capture",
                        data=b"",
                        method="POST",
                        headers={"Authorization": "Bearer test-secret"},
                    )
                    with urlopen(request) as response:
                        capture_id = json.loads(response.read())["capture_id"]

                    image_request = Request(
                        f"{base_url}/api/image/{capture_id}",
                        headers={"Authorization": "Bearer test-secret"},
                    )
                    with urlopen(image_request) as response:
                        self.assertEqual(response.headers["Content-Type"], "image/jpeg")
                        self.assertEqual(response.read(), b"fake-image")

                    label_request = Request(
                        f"{base_url}/api/label",
                        data=json.dumps({"capture_id": capture_id, "face": 2}).encode(),
                        method="POST",
                        headers={
                            "Authorization": "Bearer test-secret",
                            "Content-Type": "application/json",
                        },
                    )
                    with urlopen(label_request) as response:
                        payload = json.loads(response.read())
                    self.assertEqual(payload["saved_as"], "2/sample-001.jpg")

                    samples_request = Request(
                        f"{base_url}/api/samples?face=2",
                        headers={"Authorization": "Bearer test-secret"},
                    )
                    with urlopen(samples_request) as response:
                        samples = json.loads(response.read())["samples"]
                    self.assertEqual(samples, [{
                        "filename": "sample-001.jpg",
                        "url": "/api/samples/2/sample-001.jpg",
                    }])

                    sample_image_request = Request(
                        f"{base_url}/api/samples/2/sample-001.jpg",
                        headers={"Authorization": "Bearer test-secret"},
                    )
                    with urlopen(sample_image_request) as response:
                        self.assertEqual(response.headers["Content-Type"], "image/jpeg")
                        self.assertEqual(response.read(), b"fake-image")
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join()
                    service.close()


if __name__ == "__main__":
    unittest.main()
