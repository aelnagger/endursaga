import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from unittest.mock import Mock, call, patch

from endursaga.template_web import (
    PendingCaptureError,
    TemplateCaptureService,
    _handler_for,
)


class FakeCamera:
    def __init__(self):
        self.warmup_frames = []

    def capture(self, output_path: str, warmup_frames=None) -> None:
        self.warmup_frames.append(warmup_frames)
        Path(output_path).write_bytes(b"fake-image")


class TemplateCaptureServiceTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.gpio_driver = Mock()
        self.controller_patcher = patch("endursaga.template_web.MosfetPulseController")
        self.controller_class = self.controller_patcher.start()
        self.service = TemplateCaptureService(
            templates_dir=self.temporary_directory.name,
            evaluation_dir=str(Path(self.temporary_directory.name) / "held-out"),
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
            def capture(self, output_path: str, warmup_frames=None) -> None:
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

    def test_keeps_multiple_pending_photos_until_each_is_labeled_or_discarded(self):
        capture_ids = [self.service.capture(), self.service.capture()]

        self.assertEqual(self.service.state()["pending_captures"], capture_ids)
        self.service.discard(capture_ids[0])
        self.service.save(capture_ids[1], 4)

        self.assertEqual(self.service.state()["pending_captures"], [])
        self.controller_class.return_value.pulse_once.assert_has_calls([
            call(duration_seconds=0.25),
            call(duration_seconds=0.25),
        ])

    def test_collection_modes_keep_pending_and_labeled_images_separate(self):
        template_capture_id = self.service.capture()

        evaluation_state = self.service.set_collection_mode("evaluation")
        self.assertEqual(evaluation_state["pending_captures"], [])
        evaluation_capture_id = self.service.capture()
        self.assertEqual(
            self.service.state()["pending_captures"],
            [evaluation_capture_id],
        )
        self.service.save(evaluation_capture_id, 2)

        held_out_sample = (
            Path(self.temporary_directory.name)
            / "held-out"
            / "d4-caltrop"
            / "2"
            / "sample-001.jpg"
        )
        self.assertEqual(held_out_sample.read_bytes(), b"fake-image")
        self.assertEqual(
            self.service.state()["counts"],
            {1: 0, 2: 1, 3: 0, 4: 0},
        )

        template_state = self.service.set_collection_mode("templates")
        self.assertEqual(template_state["pending_captures"], [template_capture_id])
        self.service.save(template_capture_id, 3)
        template_sample = (
            Path(self.temporary_directory.name)
            / "d4-caltrop"
            / "3"
            / "sample-001.jpg"
        )
        self.assertEqual(template_sample.read_bytes(), b"fake-image")

    def test_rejects_invalid_collection_mode(self):
        with self.assertRaisesRegex(ValueError, "collection_mode"):
            self.service.set_collection_mode("unknown")

    def test_batch_capture_queues_photos_and_applies_warmup_setting(self):
        state = self.service.start_batch(3, warmup_frames=12)
        self.assertTrue(state["batch"]["running"])
        self.service._batch_thread.join(timeout=2)

        final_state = self.service.state()
        self.assertFalse(final_state["batch"]["running"])
        self.assertEqual(final_state["batch"]["completed"], 3)
        self.assertEqual(len(final_state["pending_captures"]), 3)
        self.assertEqual(self.service.camera.warmup_frames, [12, 12, 12])
        self.controller_class.return_value.pulse_once.assert_has_calls(
            [call(duration_seconds=0.25)] * 3
        )

    def test_pending_batch_photos_survive_service_restart(self):
        capture_id = self.service.capture()
        self.service.close()
        restarted_service = TemplateCaptureService(
            self.temporary_directory.name,
            "d4-caltrop",
            4,
            1,
            FakeCamera(),
            evaluation_dir=str(Path(self.temporary_directory.name) / "held-out"),
        )
        try:
            self.assertEqual(restarted_service.state()["pending_captures"], [capture_id])
            self.assertEqual(restarted_service.read_pending_image(capture_id), b"fake-image")
        finally:
            restarted_service.close()

    def test_batch_capture_rejects_out_of_range_values(self):
        with self.assertRaises(ValueError):
            self.service.start_batch(0)
        with self.assertRaises(ValueError):
            self.service.start_batch(1, warmup_frames=301)

    def test_batch_failure_keeps_successful_photos_and_reports_error(self):
        class FailingCamera:
            def __init__(self):
                self.capture_count = 0

            def capture(self, output_path: str, warmup_frames=None) -> None:
                self.capture_count += 1
                if self.capture_count == 2:
                    raise RuntimeError("camera disconnected")
                Path(output_path).write_bytes(b"fake-image")

        self.service.camera = FailingCamera()
        self.service.start_batch(3)
        self.service._batch_thread.join(timeout=2)

        state = self.service.state()
        self.assertEqual(state["batch"]["completed"], 1)
        self.assertEqual(state["batch"]["error"], "camera disconnected")
        self.assertFalse(state["batch"]["running"])
        self.assertEqual(len(state["pending_captures"]), 1)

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
                    evaluation_dir=str(Path(tmpdir) / "held-out"),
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
                    self.assertIn('id="collection-mode"', page)
                    self.assertIn('id="roll-count"', page)
                    self.assertIn('id="warmup-frames"', page)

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

                    mode_request = Request(
                        f"{base_url}/api/collection-mode",
                        data=json.dumps({"collection_mode": "evaluation"}).encode(),
                        method="POST",
                        headers={
                            "Authorization": "Bearer test-secret",
                            "Content-Type": "application/json",
                        },
                    )
                    with urlopen(mode_request) as response:
                        mode_state = json.loads(response.read())
                    self.assertEqual(mode_state["collection_mode"], "evaluation")

                    evaluation_capture_request = Request(
                        f"{base_url}/api/capture",
                        data=b"",
                        method="POST",
                        headers={"Authorization": "Bearer test-secret"},
                    )
                    with urlopen(evaluation_capture_request) as response:
                        evaluation_capture_id = json.loads(response.read())["capture_id"]
                    evaluation_label_request = Request(
                        f"{base_url}/api/label",
                        data=json.dumps({
                            "capture_id": evaluation_capture_id,
                            "face": 3,
                        }).encode(),
                        method="POST",
                        headers={
                            "Authorization": "Bearer test-secret",
                            "Content-Type": "application/json",
                        },
                    )
                    with urlopen(evaluation_label_request):
                        pass
                    held_out_sample = (
                        Path(tmpdir) / "held-out" / "d4-caltrop" / "3" / "sample-001.jpg"
                    )
                    self.assertEqual(held_out_sample.read_bytes(), b"fake-image")

                    template_mode_request = Request(
                        f"{base_url}/api/collection-mode",
                        data=json.dumps({"collection_mode": "templates"}).encode(),
                        method="POST",
                        headers={
                            "Authorization": "Bearer test-secret",
                            "Content-Type": "application/json",
                        },
                    )
                    with urlopen(template_mode_request) as response:
                        self.assertEqual(
                            json.loads(response.read())["collection_mode"],
                            "templates",
                        )

                    batch_request = Request(
                        f"{base_url}/api/batch-capture",
                        data=json.dumps({"count": 2, "warmup_frames": 0}).encode(),
                        method="POST",
                        headers={
                            "Authorization": "Bearer test-secret",
                            "Content-Type": "application/json",
                        },
                    )
                    with urlopen(batch_request) as response:
                        batch_state = json.loads(response.read())
                        self.assertEqual(response.status, 202)
                    self.assertEqual(batch_state["batch"]["requested"], 2)
                    service._batch_thread.join(timeout=2)
                    self.assertEqual(service.state()["batch"]["completed"], 2)
                    self.assertEqual(len(service.state()["pending_captures"]), 2)
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join()
                    service.close()


if __name__ == "__main__":
    unittest.main()
