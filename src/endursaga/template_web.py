import argparse
import json
import mimetypes
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Optional, Sequence
from urllib.parse import parse_qs, unquote, urlsplit
from uuid import uuid4

from gpiozero.exc import GPIOZeroError

from endursaga.camera_capture import (
    CameraProtocol,
    OpenCVCamera,
    PicameraZeroCamera,
    capture_image,
    create_camera,
)
from endursaga.dice_vision import IMAGE_SUFFIXES, SUPPORTED_SIDES
from endursaga.mosfet_pulse import GPIOOutput, MosfetPulseController


_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Endursaga image capture</title>
  <style>
    body { font: 16px system-ui, sans-serif; max-width: 760px; margin: 2rem auto; padding: 0 1rem; }
    button, input, select { font: inherit; padding: .6rem .8rem; margin: .25rem; }
    button { cursor: pointer; }
    button:disabled { cursor: wait; opacity: .6; }
    #preview { display: block; max-width: 100%; max-height: 65vh; margin: 1rem 0; }
    #status { min-height: 1.5em; }
    #faces { display: flex; flex-wrap: wrap; gap: .5rem; }
    .counts { color: #555; }
    #sample-gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: .75rem; }
    #sample-gallery figure { margin: 0; }
    #sample-gallery img { width: 100%; height: auto; }
    #pending-captures { display: flex; flex-wrap: wrap; gap: .5rem; }
    #pending-captures button[aria-pressed="true"] { outline: 2px solid currentColor; }
  </style>
</head>
<body>
  <h1>Remote die image capture</h1>
  <p>Connect with the access token printed by the server. Choose whether to collect training templates or held-out evaluation images, then select or create a die profile.</p>
  <label>Access token <input id="token" type="password" autocomplete="current-password"></label>
  <button id="connect">Connect</button>
  <p id="status" role="status"></p>
  <section id="configuration" hidden>
    <h2>Collection mode</h2>
    <label>Save images as
      <select id="collection-mode">
        <option value="templates">Training templates</option>
        <option value="evaluation">Held-out evaluation images</option>
      </select>
    </label>
    <h2>Die profile</h2>
    <label>Die
      <select id="die-select">
        <option value="">Select a die</option>
        <option value="__new__">Create a new die…</option>
      </select>
    </label>
    <label id="new-die-label" hidden>New die name
      <input id="new-die-name" maxlength="80" autocomplete="off">
    </label>
    <label>Number of sides
      <select id="sides">
        <option value="4">4</option>
        <option value="6">6</option>
        <option value="8">8</option>
        <option value="10">10</option>
        <option value="12">12</option>
        <option value="20">20</option>
      </select>
    </label>
    <button id="configure">Use this die</button>
  </section>
  <h2 id="active-profile" hidden></h2>
  <section id="batch-controls" hidden>
    <h2>Capture a batch</h2>
    <label>Number of rolls
      <input id="roll-count" type="number" min="1" max="100" value="10">
    </label>
    <label>USB frames to wait before each photo
      <input id="warmup-frames" type="number" min="0" max="300" value="0">
    </label>
    <button id="capture" disabled>Roll and capture batch</button>
  </section>
  <p id="batch-status" role="status"></p>
  <h2 id="pending-title" hidden>Photos awaiting review</h2>
  <div id="pending-captures"></div>
  <button id="discard" hidden>Discard photo</button>
  <img id="preview" alt="Captured die preview" hidden>
  <h2 id="label-title" hidden>Which face landed?</h2>
  <div id="faces"></div>
  <h2 id="counts-title" hidden></h2>
  <ul id="counts"></ul>
  <section id="gallery" hidden>
    <h2 id="gallery-title"></h2>
    <div id="sample-gallery"></div>
  </section>
  <script>
    const tokenInput = document.querySelector("#token");
    const statusText = document.querySelector("#status");
    const configuration = document.querySelector("#configuration");
    const collectionModeSelect = document.querySelector("#collection-mode");
    const dieSelect = document.querySelector("#die-select");
    const newDieLabel = document.querySelector("#new-die-label");
    const newDieName = document.querySelector("#new-die-name");
    const sidesSelect = document.querySelector("#sides");
    const configureButton = document.querySelector("#configure");
    const activeProfile = document.querySelector("#active-profile");
    const batchControls = document.querySelector("#batch-controls");
    const rollCount = document.querySelector("#roll-count");
    const warmupFrames = document.querySelector("#warmup-frames");
    const batchStatus = document.querySelector("#batch-status");
    const pendingTitle = document.querySelector("#pending-title");
    const pendingCaptures = document.querySelector("#pending-captures");
    const countsTitle = document.querySelector("#counts-title");
    const gallery = document.querySelector("#gallery");
    const galleryTitle = document.querySelector("#gallery-title");
    const sampleGallery = document.querySelector("#sample-gallery");
    const captureButton = document.querySelector("#capture");
    const discardButton = document.querySelector("#discard");
    const preview = document.querySelector("#preview");
    const labelTitle = document.querySelector("#label-title");
    const faceButtons = document.querySelector("#faces");
    let token = sessionStorage.getItem("endursaga-token") || "";
    let captureId = null;
    let previewUrl = null;
    let galleryFace = null;
    let galleryUrls = [];
    let faces = [];
    tokenInput.value = token;

    async function api(path, options = {}) {
      const headers = new Headers(options.headers || {});
      headers.set("Authorization", `Bearer ${token}`);
      if (options.body) headers.set("Content-Type", "application/json");
      const response = await fetch(path, { ...options, headers, cache: "no-store" });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(body.error || `Request failed (${response.status})`);
      return body;
    }

    function showPending(id) {
      captureId = id;
      labelTitle.hidden = !id;
      discardButton.hidden = !id;
      faceButtons.replaceChildren();
      if (!id) {
        preview.hidden = true;
        if (previewUrl) URL.revokeObjectURL(previewUrl);
        previewUrl = null;
        return;
      }
      for (const face of faces) {
        const button = document.createElement("button");
        button.textContent = `Save as ${face}`;
        button.addEventListener("click", () => labelCapture(face));
        faceButtons.append(button);
      }
      loadPreview(id);
    }

    function renderPendingQueue(ids) {
      pendingCaptures.replaceChildren();
      pendingTitle.hidden = ids.length === 0;
      if (!ids.includes(captureId)) showPending(ids[0] || null);
      for (const [index, id] of ids.entries()) {
        const button = document.createElement("button");
        button.textContent = `Review photo ${index + 1}`;
        button.setAttribute("aria-pressed", String(id === captureId));
        button.addEventListener("click", () => {
          for (const item of pendingCaptures.children) item.setAttribute("aria-pressed", "false");
          button.setAttribute("aria-pressed", "true");
          showPending(id);
        });
        pendingCaptures.append(button);
      }
    }

    function showConfiguration(state) {
      configuration.hidden = false;
      collectionModeSelect.value = state.collection_mode;
      collectionModeSelect.disabled = Boolean(state.batch.running);
      const currentSelection = dieSelect.value;
      const names = state.die_names;
      dieSelect.replaceChildren(new Option("Select a die", ""));
      for (const name of names) dieSelect.add(new Option(name, name));
      dieSelect.add(new Option("Create a new die…", "__new__"));
      if (state.die_name && names.includes(state.die_name)) {
        dieSelect.value = state.die_name;
      } else if (currentSelection === "__new__") {
        dieSelect.value = "__new__";
      } else {
        dieSelect.value = "";
      }
      newDieLabel.hidden = dieSelect.value !== "__new__";
      if (state.sides) sidesSelect.value = String(state.sides);
      faces = state.face_labels;
      configureButton.disabled = Boolean(state.batch.running);
      activeProfile.hidden = !state.configured;
      activeProfile.textContent = state.configured
        ? `Active profile: ${state.die_name} (d${state.sides})`
        : "";
      countsTitle.hidden = !state.configured;
      countsTitle.textContent = state.collection_mode === "evaluation"
        ? "Held-out images (select a face to view)"
        : "Saved templates (select a face to view)";
      batchControls.hidden = !state.configured;
      captureButton.disabled = !state.configured || Boolean(state.batch.running);
      rollCount.disabled = Boolean(state.batch.running);
      warmupFrames.disabled = Boolean(state.batch.running) || !state.supports_warmup_frames;
      if (!state.supports_warmup_frames) {
        warmupFrames.value = "0";
      } else if (state.warmup_frames !== undefined && warmupFrames.dataset.initialized !== "true") {
        warmupFrames.value = String(state.warmup_frames);
        warmupFrames.dataset.initialized = "true";
      }
      batchStatus.textContent = state.batch.running
        ? `Capturing ${state.batch.completed} of ${state.batch.requested} photo(s)…`
        : state.batch.error
          ? `Batch stopped after ${state.batch.completed} of ${state.batch.requested}: ${state.batch.error}`
          : state.batch.requested
            ? `Batch complete: ${state.batch.completed} photo(s) captured.`
            : state.supports_warmup_frames
              ? "Photos are saved for review after the batch."
              : "Frame discard is available only with the USB camera backend.";
      const counts = document.querySelector("#counts");
      counts.replaceChildren();
      for (const face of faces) {
        const item = document.createElement("li");
        const button = document.createElement("button");
        button.textContent = `${face}: ${state.counts[face] || 0}`;
        button.title = `View saved samples for face ${face}`;
        button.addEventListener("click", () => viewFaceSamples(face));
        item.append(button);
        counts.append(item);
      }
    }

    function clearGallery() {
      for (const url of galleryUrls) URL.revokeObjectURL(url);
      galleryUrls = [];
      sampleGallery.replaceChildren();
      gallery.hidden = true;
      galleryFace = null;
    }

    async function viewFaceSamples(face) {
      clearGallery();
      galleryFace = face;
      gallery.hidden = false;
      galleryTitle.textContent = collectionModeSelect.value === "evaluation"
        ? `Held-out images for face ${face}`
        : `Templates for face ${face}`;
      statusText.textContent = "Loading saved samples…";
      try {
        const result = await api(`/api/samples?face=${encodeURIComponent(face)}`);
        if (result.samples.length === 0) {
          sampleGallery.textContent = collectionModeSelect.value === "evaluation"
            ? "No evaluation images collected for this face yet."
            : "No templates saved for this face yet.";
        }
        for (const sample of result.samples) {
          const response = await fetch(sample.url, {
            headers: { Authorization: `Bearer ${token}` },
            cache: "no-store"
          });
          if (!response.ok) throw new Error(`Could not load ${sample.filename}`);
          const figure = document.createElement("figure");
          const image = document.createElement("img");
          image.src = URL.createObjectURL(await response.blob());
          image.alt = `Saved sample ${sample.filename} for face ${face}`;
          galleryUrls.push(image.src);
          const caption = document.createElement("figcaption");
          caption.textContent = sample.filename;
          figure.append(image, caption);
          sampleGallery.append(figure);
        }
        statusText.textContent = `Showing ${result.samples.length} sample(s) for face ${face}.`;
      } catch (error) {
        statusText.textContent = error.message;
      }
    }

    async function loadPreview(id) {
      try {
        const response = await fetch(`/api/image/${encodeURIComponent(id)}`, {
          headers: { Authorization: `Bearer ${token}` },
          cache: "no-store"
        });
        if (!response.ok) throw new Error("Could not load captured image");
        if (previewUrl) URL.revokeObjectURL(previewUrl);
        previewUrl = URL.createObjectURL(await response.blob());
        preview.src = previewUrl;
        preview.hidden = false;
      } catch (error) {
        statusText.textContent = error.message;
      }
    }

    async function refreshState() {
      const state = await api("/api/state");
      showConfiguration(state);
      renderPendingQueue(state.pending_captures);
      return state;
    }

    async function connect() {
      token = tokenInput.value.trim();
      if (!token) throw new Error("Enter the access token from the server terminal.");
      sessionStorage.setItem("endursaga-token", token);
      await refreshState();
      statusText.textContent = "Connected.";
    }

    async function configureDie() {
      const selectedName = dieSelect.value;
      const dieName = selectedName === "__new__" ? newDieName.value.trim() : selectedName;
      if (!dieName) throw new Error("Select an existing die or enter a name for the new die.");
      const state = await api("/api/configure", {
        method: "POST",
        body: JSON.stringify({ die_name: dieName, sides: Number(sidesSelect.value) })
      });
      clearGallery();
      showConfiguration(state);
      statusText.textContent = `Using ${state.die_name} (d${state.sides}).`;
    }

    async function changeCollectionMode() {
      try {
        const state = await api("/api/collection-mode", {
          method: "POST",
          body: JSON.stringify({ collection_mode: collectionModeSelect.value })
        });
        clearGallery();
        showConfiguration(state);
        renderPendingQueue(state.pending_captures);
        statusText.textContent = state.collection_mode === "evaluation"
          ? "Collecting held-out evaluation images. These are stored separately from training templates."
          : "Collecting training templates.";
      } catch (error) {
        statusText.textContent = error.message;
        try {
          await refreshState();
        } catch (refreshError) {
          statusText.textContent = `${error.message}; ${refreshError.message}`;
        }
      }
    }

    async function labelCapture(face) {
      try {
        statusText.textContent = "Saving sample…";
        await api("/api/label", {
          method: "POST",
          body: JSON.stringify({ capture_id: captureId, face })
        });
        statusText.textContent = `Saved face ${face}.`;
        await refreshState();
        if (galleryFace === face) await viewFaceSamples(face);
      } catch (error) {
        statusText.textContent = error.message;
      }
    }

    document.querySelector("#connect").addEventListener("click", async () => {
      try { await connect(); } catch (error) { statusText.textContent = error.message; }
    });
    dieSelect.addEventListener("change", () => {
      newDieLabel.hidden = dieSelect.value !== "__new__";
    });
    collectionModeSelect.addEventListener("change", changeCollectionMode);
    configureButton.addEventListener("click", async () => {
      try { await configureDie(); } catch (error) { statusText.textContent = error.message; }
    });
    captureButton.addEventListener("click", async () => {
      captureButton.disabled = true;
      statusText.textContent = "Starting capture batch…";
      try {
        let state = await api("/api/batch-capture", {
          method: "POST",
          body: JSON.stringify({
            count: Number(rollCount.value),
            warmup_frames: Number(warmupFrames.value)
          })
        });
        showConfiguration(state);
        renderPendingQueue(state.pending_captures);
        while (state.batch.running) {
          statusText.textContent = `Batch capture: ${state.batch.completed} of ${state.batch.requested}…`;
          await new Promise((resolve) => setTimeout(resolve, 1000));
          state = await refreshState();
        }
        renderPendingQueue(state.pending_captures);
        statusText.textContent = state.batch.error
          ? `Batch stopped: ${state.batch.error}`
          : "Batch captured. Select each photo and label the face that landed.";
      } catch (error) {
        statusText.textContent = error.message;
        try {
          await refreshState();
        } catch (refreshError) {
          statusText.textContent = `${error.message}; ${refreshError.message}`;
        }
      }
    });
    discardButton.addEventListener("click", async () => {
      try {
        await api("/api/discard", {
          method: "POST",
          body: JSON.stringify({ capture_id: captureId })
        });
        await refreshState();
        statusText.textContent = "Photo discarded.";
      } catch (error) {
        statusText.textContent = error.message;
      }
    });
    if (token) connect().catch((error) => { statusText.textContent = error.message; });
  </script>
</body>
</html>
"""

MAX_BATCH_ROLLS = 100
MAX_WARMUP_FRAMES = 300


class PendingCaptureError(RuntimeError):
    pass


class TemplateCaptureService:
    def __init__(
        self,
        templates_dir: str,
        die_name: Optional[str],
        sides: Optional[int],
        first_face: int,
        camera: CameraProtocol,
        gpio_driver: Optional[GPIOOutput] = None,
        pulse_seconds: float = 0.25,
        settle_seconds: float = 0.0,
        pause: Optional[Callable[[float], None]] = None,
        warmup_frames: int = 0,
        evaluation_dir: str = "evaluation/held-out",
    ) -> None:
        if first_face not in (0, 1):
            raise ValueError("first_face must be 0 or 1")
        if pulse_seconds <= 0:
            raise ValueError("pulse_seconds must be greater than 0")
        if settle_seconds < 0:
            raise ValueError("settle_seconds must be greater than or equal to 0")
        if (
            not isinstance(warmup_frames, int)
            or isinstance(warmup_frames, bool)
            or not 0 <= warmup_frames <= MAX_WARMUP_FRAMES
        ):
            raise ValueError(f"warmup_frames must be between 0 and {MAX_WARMUP_FRAMES}")
        if (die_name is None) != (sides is None):
            raise ValueError("die_name and sides must be provided together")

        self.templates_dir = Path(templates_dir).expanduser().resolve()
        self.evaluation_dir = Path(evaluation_dir).expanduser().resolve()
        if self.templates_dir == self.evaluation_dir:
            raise ValueError("evaluation_dir must be separate from templates_dir")
        self.templates_dir.mkdir(parents=True, exist_ok=True)
        self.collection_mode = "templates"
        self.die_name: Optional[str] = None
        self.sides: Optional[int] = None
        self.first_face = first_face
        self.camera = camera
        self.gpio_driver = gpio_driver
        self.pulse_seconds = pulse_seconds
        self.settle_seconds = settle_seconds
        self.pause = pause or time.sleep
        self._lock = threading.Lock()
        self._capture_lock = threading.Lock()
        self._controller: Optional[MosfetPulseController] = None
        self.warmup_frames = warmup_frames
        self._batch_status: dict[str, object] = {
            "running": False,
            "requested": 0,
            "completed": 0,
            "error": None,
        }
        self._batch_thread: Optional[threading.Thread] = None
        if die_name is not None and sides is not None:
            self.configure(die_name, sides)

    @property
    def face_labels(self) -> list[int]:
        if self.sides is None:
            return []
        return list(range(self.first_face, self.first_face + self.sides))

    @property
    def collection_root(self) -> Path:
        if self.die_name is None:
            raise PendingCaptureError("Select a die profile first.")
        root = self.templates_dir if self.collection_mode == "templates" else self.evaluation_dir
        return root / self.die_name

    @property
    def supports_warmup_frames(self) -> bool:
        return isinstance(self.camera, OpenCVCamera)

    def configure(self, die_name: str, sides: int) -> dict[str, object]:
        if sides not in SUPPORTED_SIDES:
            raise ValueError(f"sides must be one of {SUPPORTED_SIDES}")
        if (
            not die_name
            or die_name in (".", "..")
            or die_name != die_name.strip()
            or "/" in die_name
            or "\\" in die_name
            or "\0" in die_name
        ):
            raise ValueError("die_name must be a non-empty directory name without path separators")

        with self._capture_lock:
            with self._lock:
                if self._batch_status["running"]:
                    raise PendingCaptureError("Wait for the current batch to finish before changing die profiles.")
                self.die_name = die_name
                self.sides = sides
                (self.templates_dir / die_name).mkdir(parents=True, exist_ok=True)
                self.collection_root.mkdir(parents=True, exist_ok=True)
                return self._state()

    def set_collection_mode(self, collection_mode: str) -> dict[str, object]:
        if collection_mode not in ("templates", "evaluation"):
            raise ValueError("collection_mode must be 'templates' or 'evaluation'")

        with self._capture_lock:
            with self._lock:
                if self._batch_status["running"]:
                    raise PendingCaptureError("Wait for the current batch to finish before changing collection mode.")
                self.collection_mode = collection_mode
                if self.die_name is not None:
                    self.collection_root.mkdir(parents=True, exist_ok=True)
                return self._state()

    def capture(self, warmup_frames: Optional[int] = None) -> str:
        frames = self._validated_warmup_frames(warmup_frames)
        with self._capture_lock:
            with self._lock:
                if self._batch_status["running"]:
                    raise PendingCaptureError("Wait for the current batch to finish before starting another capture.")
            return self._capture_one_locked(frames)

    def start_batch(self, count: int, warmup_frames: Optional[int] = None) -> dict[str, object]:
        if not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= MAX_BATCH_ROLLS:
            raise ValueError(f"count must be between 1 and {MAX_BATCH_ROLLS}")
        frames = self._validated_warmup_frames(warmup_frames)
        with self._capture_lock:
            with self._lock:
                if self.die_name is None or self.sides is None:
                    raise PendingCaptureError("Select a die profile before capturing.")
                if self._batch_status["running"]:
                    raise PendingCaptureError("A capture batch is already running.")
                self._batch_status = {
                    "running": True,
                    "requested": count,
                    "completed": 0,
                    "error": None,
                }
                self._batch_thread = threading.Thread(
                    target=self._run_batch,
                    args=(count, frames),
                    name="template-capture-batch",
                    daemon=True,
                )
                self._batch_thread.start()
                return self._state()

    def _validated_warmup_frames(self, warmup_frames: Optional[int]) -> int:
        frames = self.warmup_frames if warmup_frames is None else warmup_frames
        if not isinstance(frames, int) or isinstance(frames, bool) or not 0 <= frames <= MAX_WARMUP_FRAMES:
            raise ValueError(f"warmup_frames must be between 0 and {MAX_WARMUP_FRAMES}")
        if frames and isinstance(self.camera, PicameraZeroCamera):
            raise ValueError("warmup_frames is only supported by the USB camera")
        return frames

    def _capture_one(self, warmup_frames: int) -> str:
        with self._capture_lock:
            return self._capture_one_locked(warmup_frames)

    def _capture_one_locked(self, warmup_frames: int) -> str:
        with self._lock:
            if self.die_name is None or self.sides is None:
                raise PendingCaptureError("Select a die profile before capturing.")
            profile_root = self.collection_root
            if self._controller is None:
                self._controller = MosfetPulseController(gpio_driver=self.gpio_driver)
            controller = self._controller

        pending_directory = profile_root / ".pending"
        pending_directory.mkdir(parents=True, exist_ok=True)
        capture_id = f"{time.time_ns():020d}-{uuid4().hex}"
        pending_path = pending_directory / f"{capture_id}.jpg"
        staging_path = pending_directory / f".{capture_id}.part.jpg"
        controller.pulse_once(duration_seconds=self.pulse_seconds)
        if self.settle_seconds > 0:
            self.pause(self.settle_seconds)
        try:
            capture_image(
                str(pending_directory),
                filename=staging_path.name,
                camera=self.camera,
                warmup_frames=warmup_frames,
            )
            staging_path.replace(pending_path)
        except (RuntimeError, ValueError, OSError):
            staging_path.unlink(missing_ok=True)
            raise
        return capture_id

    def _run_batch(self, count: int, warmup_frames: int) -> None:
        for _ in range(count):
            try:
                self._capture_one(warmup_frames)
            except (GPIOZeroError, RuntimeError, OSError, ValueError, PendingCaptureError) as exc:
                with self._lock:
                    self._batch_status["error"] = str(exc)
                    self._batch_status["running"] = False
                return
            with self._lock:
                self._batch_status["completed"] = int(self._batch_status["completed"]) + 1
        with self._lock:
            self._batch_status["running"] = False

    def read_pending_image(self, capture_id: str) -> bytes:
        with self._lock:
            pending_path = self._pending_path(capture_id)
            if pending_path is None:
                raise KeyError("Captured image not found.")
            return pending_path.read_bytes()

    def _pending_directory(self) -> Path:
        return self.collection_root / ".pending"

    def _pending_path(self, capture_id: str) -> Optional[Path]:
        if (
            len(capture_id) != 53
            or not capture_id[:20].isdigit()
            or capture_id[20] != "-"
            or any(character not in "0123456789abcdef" for character in capture_id[21:])
        ):
            return None
        pending_path = self._pending_directory() / f"{capture_id}.jpg"
        return pending_path if pending_path.is_file() else None

    def _pending_ids(self) -> list[str]:
        pending_directory = self._pending_directory()
        if not pending_directory.is_dir():
            return []
        captures = (
            image_path.stem
            for image_path in pending_directory.iterdir()
            if image_path.is_file()
            and image_path.suffix.lower() == ".jpg"
            and len(image_path.stem) == 53
            and image_path.stem[:20].isdigit()
            and image_path.stem[20] == "-"
            and all(character in "0123456789abcdef" for character in image_path.stem[21:])
        )
        return sorted(captures)

    def list_samples(self, face: int) -> list[str]:
        with self._lock:
            if self.sides is None:
                raise PendingCaptureError("Select a die profile first.")
            if isinstance(face, bool) or face not in self.face_labels:
                raise ValueError(f"face must be one of {self.face_labels}")
            face_directory = self.collection_root / str(face)
            if not face_directory.is_dir():
                return []
            return sorted(
                image_path.name
                for image_path in face_directory.iterdir()
                if image_path.is_file()
                and image_path.suffix.lower() in IMAGE_SUFFIXES
                and image_path.resolve().parent == face_directory.resolve()
            )

    def read_sample_image(self, face: int, filename: str) -> bytes:
        if not filename or Path(filename).name != filename or "\\" in filename:
            raise ValueError("Invalid sample filename.")
        if Path(filename).suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError("Unsupported sample image type.")

        with self._lock:
            if self.sides is None:
                raise PendingCaptureError("Select a die profile first.")
            if isinstance(face, bool) or face not in self.face_labels:
                raise ValueError(f"face must be one of {self.face_labels}")
            face_directory = self.collection_root / str(face)
            image_path = face_directory / filename
            if (
                not image_path.is_file()
                or image_path.resolve().parent != face_directory.resolve()
            ):
                raise KeyError("Sample image not found.")
            return image_path.read_bytes()

    def save(self, capture_id: str, face: int) -> tuple[str, dict[int, int]]:
        with self._lock:
            if self.sides is None:
                raise PendingCaptureError("Select a die profile before labeling a photo.")
            if isinstance(face, bool) or face not in self.face_labels:
                raise ValueError(f"face must be one of {self.face_labels}")
            pending_path = self._pending_path(capture_id)
            if pending_path is None:
                raise KeyError("Captured image not found.")

            face_directory = self.collection_root / str(face)
            face_directory.mkdir(parents=True, exist_ok=True)
            sample_number = 1
            while (face_directory / f"sample-{sample_number:03d}.jpg").exists():
                sample_number += 1
            filename = f"sample-{sample_number:03d}.jpg"
            (face_directory / filename).parent.mkdir(parents=True, exist_ok=True)
            pending_path.replace(face_directory / filename)
            return f"{face}/{filename}", self._sample_counts()

    def discard(self, capture_id: str) -> None:
        with self._lock:
            pending_path = self._pending_path(capture_id)
            if pending_path is None:
                raise KeyError("Captured image not found.")
            pending_path.unlink()

    def state(self) -> dict[str, object]:
        with self._lock:
            return self._state()

    def _state(self) -> dict[str, object]:
        die_names = sorted(
            path.name
            for path in self.templates_dir.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        )
        pending_ids = self._pending_ids() if self.die_name is not None else []
        return {
            "capture_id": pending_ids[0] if pending_ids else None,
            "pending_captures": pending_ids,
            "configured": self.die_name is not None and self.sides is not None,
            "die_names": die_names,
            "die_name": self.die_name,
            "sides": self.sides,
            "collection_mode": self.collection_mode,
            "first_face": self.first_face,
            "face_labels": self.face_labels,
            "counts": self._sample_counts(),
            "batch": dict(self._batch_status),
            "warmup_frames": self.warmup_frames,
            "supports_warmup_frames": self.supports_warmup_frames,
        }

    def _sample_counts(self) -> dict[int, int]:
        if self.sides is None or self.die_name is None:
            return {}
        return {
            face: sum(
                1
                for image_path in (self.collection_root / str(face)).iterdir()
                if image_path.is_file() and image_path.suffix.lower() in IMAGE_SUFFIXES
            )
            if (self.collection_root / str(face)).is_dir()
            else 0
            for face in self.face_labels
        }

    def close(self) -> None:
        if self._batch_thread is not None:
            self._batch_thread.join()
        with self._capture_lock:
            with self._lock:
                if self._controller is not None:
                    self._controller.close()
                    self._controller = None


def _render_page() -> bytes:
    return _PAGE.encode("utf-8")


def _handler_for(
    service: TemplateCaptureService,
    access_token: str,
) -> type[BaseHTTPRequestHandler]:
    page = _render_page()

    class Handler(BaseHTTPRequestHandler):
        server_version = "EndursagaTemplateCapture/1.0"

        def _authorized(self) -> bool:
            authorization = self.headers.get("Authorization", "")
            if secrets.compare_digest(authorization, f"Bearer {access_token}"):
                return True
            self._send_json(401, {"error": "Invalid or missing access token."})
            return False

        def _send_json(self, status: int, payload: dict[str, object]) -> None:
            response = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(response)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(response)

        def _read_json(self) -> dict[str, object]:
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise ValueError("Invalid Content-Length.") from exc
            if content_length <= 0 or content_length > 4096:
                raise ValueError("Request body must be between 1 and 4096 bytes.")
            try:
                body = json.loads(self.rfile.read(content_length))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ValueError("Request body must contain valid JSON.") from exc
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object.")
            return body

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(page)
                return

            if not self._authorized():
                return
            if path == "/api/state":
                self._send_json(200, service.state())
                return
            if path == "/api/samples":
                query = parse_qs(urlsplit(self.path).query)
                try:
                    face_value = query.get("face", [""])[0]
                    face = int(face_value)
                    filenames = service.list_samples(face)
                except PendingCaptureError as exc:
                    self._send_json(409, {"error": str(exc)})
                    return
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                samples = [
                    {
                        "filename": filename,
                        "url": f"/api/samples/{face}/{filename}",
                    }
                    for filename in filenames
                ]
                self._send_json(200, {"samples": samples})
                return
            if path.startswith("/api/samples/"):
                parts = path.split("/")
                if len(parts) != 5:
                    self._send_json(404, {"error": "Not found."})
                    return
                try:
                    face = int(unquote(parts[3]))
                    filename = unquote(parts[4])
                    image = service.read_sample_image(face, filename)
                except PendingCaptureError as exc:
                    self._send_json(409, {"error": str(exc)})
                    return
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self.send_response(200)
                self.send_header("Content-Type", mimetypes.guess_type(filename)[0] or "application/octet-stream")
                self.send_header("Content-Length", str(len(image)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(image)
                return
            if path.startswith("/api/image/"):
                capture_id = path.removeprefix("/api/image/")
                try:
                    image = service.read_pending_image(capture_id)
                except KeyError as exc:
                    self._send_json(404, {"error": str(exc)})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(image)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(image)
                return
            self._send_json(404, {"error": "Not found."})

        def do_POST(self) -> None:
            if not self._authorized():
                return
            path = urlsplit(self.path).path
            try:
                if path == "/api/capture":
                    capture_id = service.capture()
                    self._send_json(200, {"capture_id": capture_id})
                    return

                payload = self._read_json()
                if path == "/api/batch-capture":
                    count = payload.get("count")
                    warmup_frames = payload.get("warmup_frames")
                    if not isinstance(count, int) or isinstance(count, bool):
                        raise ValueError("count must be an integer.")
                    if not isinstance(warmup_frames, int) or isinstance(warmup_frames, bool):
                        raise ValueError("warmup_frames must be an integer.")
                    self._send_json(202, service.start_batch(count, warmup_frames))
                    return

                if path == "/api/collection-mode":
                    collection_mode = payload.get("collection_mode")
                    if not isinstance(collection_mode, str):
                        raise ValueError("collection_mode must be a string.")
                    self._send_json(200, service.set_collection_mode(collection_mode))
                    return

                if path == "/api/configure":
                    die_name = payload.get("die_name")
                    sides = payload.get("sides")
                    if not isinstance(die_name, str):
                        raise ValueError("die_name must be a string.")
                    if not isinstance(sides, int) or isinstance(sides, bool):
                        raise ValueError("sides must be an integer.")
                    self._send_json(200, service.configure(die_name, sides))
                    return

                capture_id = payload.get("capture_id")
                if not isinstance(capture_id, str):
                    raise ValueError("capture_id is required.")

                if path == "/api/label":
                    face = payload.get("face")
                    if not isinstance(face, int) or isinstance(face, bool):
                        raise ValueError("face must be an integer.")
                    saved_as, counts = service.save(capture_id, face)
                    self._send_json(200, {"saved_as": saved_as, "counts": counts})
                    return

                if path == "/api/discard":
                    service.discard(capture_id)
                    self._send_json(200, {"discarded": True})
                    return

                self._send_json(404, {"error": "Not found."})
            except PendingCaptureError as exc:
                self._send_json(409, {"error": str(exc)})
            except KeyError as exc:
                self._send_json(404, {"error": str(exc)})
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
            except (GPIOZeroError, RuntimeError, OSError) as exc:
                self._send_json(500, {"error": str(exc)})

    return Handler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve a LAN web app for capturing labeled die templates")
    parser.add_argument("--templates-dir", default="templates", help="Root directory for die template sets")
    parser.add_argument(
        "--evaluation-dir",
        default="evaluation/held-out",
        help="Separate root directory for held-out evaluation images",
    )
    parser.add_argument("--die-name", help="Optional die profile to select when the app starts")
    parser.add_argument("--sides", type=int, choices=SUPPORTED_SIDES, help="Optional sides count for the startup profile")
    parser.add_argument(
        "--first-face",
        type=int,
        choices=(0, 1),
        default=1,
        help="Lowest face label (use 0 for a d10 labeled 0-9)",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Interface to bind (default: all network interfaces)")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (default: 8000)")
    parser.add_argument(
        "--camera",
        choices=("picamera", "usb"),
        default="picamera",
        help="Camera backend to use",
    )
    parser.add_argument("--device-index", type=int, default=0, help="USB camera device index (default: 0)")
    parser.add_argument("--warmup-frames", type=int, default=0, help="USB camera frames to discard before capture")
    parser.add_argument("--pulse-seconds", type=float, default=0.25, help="Duration of each GPIO pulse")
    parser.add_argument("--settle-seconds", type=float, default=0.0, help="Delay between pulse and capture")
    return parser


def main(args: Optional[Sequence[str]] = None) -> int:
    parsed_args = build_parser().parse_args(list(args) if args is not None else None)
    if not 1 <= parsed_args.port <= 65535:
        print("Error: port must be between 1 and 65535.", file=sys.stderr)
        return 2
    if parsed_args.camera == "picamera" and parsed_args.warmup_frames:
        print("Error: --warmup-frames is only supported by the USB camera.", file=sys.stderr)
        return 2

    service: Optional[TemplateCaptureService] = None
    server: Optional[ThreadingHTTPServer] = None
    try:
        camera = create_camera(
            parsed_args.camera,
            parsed_args.device_index,
            warmup_frames=parsed_args.warmup_frames,
        )
        service = TemplateCaptureService(
            templates_dir=parsed_args.templates_dir,
            evaluation_dir=parsed_args.evaluation_dir,
            die_name=parsed_args.die_name,
            sides=parsed_args.sides,
            first_face=parsed_args.first_face,
            camera=camera,
            pulse_seconds=parsed_args.pulse_seconds,
            settle_seconds=parsed_args.settle_seconds,
            warmup_frames=parsed_args.warmup_frames,
        )
        access_token = secrets.token_urlsafe(24)
        server = ThreadingHTTPServer(
            (parsed_args.host, parsed_args.port),
            _handler_for(service, access_token),
        )
        server.daemon_threads = True
        print(f"Serving template capture on {parsed_args.host}:{parsed_args.port}")
        print("Open http://<raspberry-pi-ip>:%d from a device on your trusted LAN." % parsed_args.port)
        print(f"Access token: {access_token}", file=sys.stderr)
        print("Warning: HTTP is unencrypted; do not expose this service outside a trusted local network.")
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping template capture server.")
    except (GPIOZeroError, OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if server is not None:
            server.server_close()
        if service is not None:
            service.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
