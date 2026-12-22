# endursaga
Application for testing the fairness of my dice using a roller.

# Components

  * [Rumble Plate Dice Roller](https://github.com/makersmakingchange/Rumble-Plate-Dice-Roller)
  * Raspberry Pi
  * Camera
  * mosfet

# What are we doing?

  * Using the mosfet, run the rumble plate for 0.25 seconds by default.
  * Optionally wait for the die to settle.
  * Capture an image of the die.
  * Record the result.
  * Repeat for a set number of trials
  * Once we have completed our number of trials, generate a histogram of die states, and perform a basic statistical analysis of fairness.

# MOSFET pulse command

Run the MOSFET pulse command. The optional positional argument is the number of pulses (default 1); each pulse defaults to 0.25 seconds. Use `--duration-seconds` to override it:

```sh
uv run endursaga-mosfet-pulse 1
```

All MOSFET control paths use GPIO17 by default. The Python module can also be run directly with `uv run python -m endursaga.mosfet_pulse`, but Python may display a `runpy` warning because the package imports the module during initialization.

# ORB face templates

The default evaluator uses OpenCV ORB feature matching. Put clear, tightly framed sample images into one subdirectory per face label. Include several samples for different rotations and lighting when available.

```text
templates/
  d4/
    1/sample-001.jpg
    1/sample-002.jpg
    2/sample-001.jpg
    ...
    4/sample-001.jpg
  d6/
    1/sample-001.jpg
    ...
    6/sample-001.jpg
  d20/
    1/sample-001.jpg
    1/sample-002.jpg
    2/sample-001.jpg
    ...
    20/sample-001.jpg
```

Every label for the selected die must have at least one usable template. The CLI supports d4, d6, d8, d10, d12, and d20; use `--sides 20` for a d20. A d10 labeled 0-9 also needs `--first-face 0`.

```sh
uv run endursaga 100 --sides 20 --templates-dir templates/d20
```

ORB compares grayscale visual features rather than reading text. It is intended as a starting point for consistently printed labels; validate it against the actual die images and treat ambiguous matches as unrecognized.

By default, the application uses the Raspberry Pi camera. To capture with a USB webcam such as the NexiGo N930AF, select the USB backend and, if needed, set its device index:

```sh
uv run endursaga-capture captures --camera usb --device-index 0 --warmup-frames 45
uv run endursaga 100 --camera usb --device-index 0 --warmup-frames 45
```

The USB backend requests 1920x1080 and reports an error if the camera returns a different resolution. `--warmup-frames` discards frames before each capture to allow automatic exposure to settle; it defaults to 0.

Capture labeled templates interactively by pressing Enter to pulse the MOSFET and take a photo. After the photo, enter the face that actually landed; the image is then saved under `templates/<die-name>/<face>/sample-NNN.jpg` without replacing existing files. The MOSFET pulses for 0.25 seconds by default, then the photo is captured immediately (no settling delay by default). Add a delay with `--settle-seconds` if needed. Enter `q` at the ready prompt to quit, or at the face prompt to discard the current unlabeled photo and quit:

```sh
uv run endursaga-template-capture --die-name d20 --sides 20 --camera usb --device-index 0 --warmup-frames 45 --pulse-seconds 0.25
```

Capture additional independently oriented examples for each face, then measure ORB recognition with leave-one-out validation:

```sh
uv run endursaga-template-capture --die-name d4 --sides 4 --camera usb --device-index 0 --warmup-frames 45
uv run endursaga-validate-templates --templates-dir templates/d4 --sides 4
uv run endursaga-template-capture --die-name d6 --sides 6 --camera usb --device-index 0 --warmup-frames 45
uv run endursaga-validate-templates --templates-dir templates/d6 --sides 6
```

Validation requires at least two images per face. Each image is tested against that face's other samples, so it is never scored against itself.

## Remote template capture

To roll, review each photo on another device, and label the face that actually landed, start the web capture app on the Raspberry Pi:

```sh
uv run endursaga-template-web --camera usb --device-index 0 --warmup-frames 45 --pulse-seconds 0.25
```

On the other device, open `http://<raspberry-pi-ip>:8000` on the same trusted local network and enter the access token printed by the server. To find the Pi's local IP, run `hostname -I` on it. In the app, choose **Training templates** or **Held-out evaluation images**, select an existing die profile or choose **Create a new die…**, then select its number of sides and click **Use this die**. Choose the number of rolls (1–100) and USB frames to discard before each photo (0–300), then press **Roll and capture batch**. Once the batch finishes, select each queued photo, review it, and choose the face that landed. Training images are saved under `templates/<die-name>/<face>/`; held-out evaluation images go under `evaluation/held-out/<die-name>/<face>/`. The roots can be changed with `--templates-dir` and `--evaluation-dir`. You can discard a photo instead of labeling it. Pending photos are stored separately in each selected dataset's `<die-name>/.pending/` folder, so they remain available after restarting the server. The face gallery shows images from the currently selected collection mode.

The frame-wait control applies to the USB camera only; it is disabled for the Pi camera backend. A failed batch stops at the failed capture and keeps already captured photos available for review. Batch size is capped at 100 rolls per request.

For unattended startup defaults, `--die-name` and `--sides` can optionally preselect a profile; otherwise choose both in the web app.

The server binds to all network interfaces by default and uses unencrypted HTTP. The random access token protects capture and labeling endpoints; use this only on a trusted LAN and do not expose or port-forward it to the internet. Stop the server with Ctrl+C.