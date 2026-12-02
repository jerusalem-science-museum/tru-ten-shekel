# X-Ray 10 NIS coin exhibit

Science-museum exhibit prototype. A visitor puts a 10 NIS coin palm-side up in the tray, slides
it into the scanner (a closed box with a top-down camera) and presses a button. The app captures one frame, locates the coin
(position, rotation, scale), and a scanline sweep reveals a photo of an in-house
"modified" coin (electronics/antennas inside) warped onto it, as if x-rayed.

## Run

Two camera profiles (`--profile`, default `pi` on a Raspberry Pi, `webcam` elsewhere):
- `pi`: the scanner. Raspberry Pi 4, Bookworm, Pi camera (OV5647, CSI) through Picamera2. Python
  packages from apt, venv with `--system-site-packages` (`setup_gui_rpi.sh`), started by `run.sh`.
- `webcam`: the Windows dev rig, Python 3.12, venv at `.venv`, USB webcam through DirectShow.

```
.venv\Scripts\python main.py --debug                     # exhibit, camera index from the profile
.venv\Scripts\python main.py --capture-template           # capture + crop templates: 1 front (xray.png), 2 back, 3 reference
.venv\Scripts\python main.py --align                     # once: straighten the 3 photos -> assets/<profile>/*_aligned.png
.venv\Scripts\python main.py --diagnose [frame.png]      # matching diagnostics -> debug/
.venv\Scripts\python main.py --photo                     # debug photo mode: no live view, Space = photo -> before | after
```

## Layout

- `main.py`: `App` state machine (`idle` → `sweep` → `xray`, or `message`) plus the key handling loop.
- `capture_template.py`: template capture tool (Hough circle → square crop, alpha outside the coin).
- `xray/setup.py`: config loading (`config.yaml` + `config/<profile>.yaml`), camera opening, `CameraControl` for the OpenCV/DirectShow backend (fixed exposure/gain/WB/focus, live keys + P to save).
- `xray/picam.py`: the Picamera2 backend (`camera.backend: picamera2`): `PiCapture` (VideoCapture look-alike) and `PiCameraControl` (same interface). Imported only for that backend.
- `xray/matcher.py`: `Matcher`, dispatching on `matching.method`: `polar` (`xray/polar.py`) or SIFT + FLANN + ratio test + `estimateAffinePartial2D` (RANSAC), against reference_aligned (front) and back.png templates. Loads the overlays (xray_aligned.png core, back_aligned.png) at full size.
- `xray/polar.py`: the polar method: gold core by Lab-b colour (position, scale) + FFT correlation of polar-unwrapped edge directions (rotation).
- `xray/rim.py`: the coin's real outer edge, for drawing the x-ray's outline.
- `xray/align.py`: `--align`, one-off stripe straightening of reference/xray/back.png, writes the `*_aligned.png` files.
- `xray/diagnose.py`: `--diagnose`: polar = rotation self-test per frame (no glare test: the exhibit will have diffuse lighting); sift = keypoint statistics and visualisations.
- `xray/render.py`: compositing, sweep, text panels, debug view, key legend.
- `xray/hardware.py`: `DummyHardware`, keyboard stand-in for the tray-in switch and capture button.
- `config.yaml`: shared tunables (timings, texts, tint, overlay). `config/webcam.yaml`, `config/pi.yaml`: per-camera (camera, matching thresholds, `scale_range`, `manual_deg`, crop), merged over it. `OPEN_QUESTIONS.md`: deferred decisions. `GLOSSARY.md`: domain terms (scanner, tray, tray in).

## Design decisions (agreed with the user, don't undo without asking)

- **Matching on the Pi is `polar`, not SIFT** (`matching.method`, 2026-12-02). SIFT matched only the reference's own coin variant (1 of the 4 Pi captures; "NEW SHEQALIM" coins got 0-5 inliers) and needed even lighting. Polar (the standard coin-recognition approach: segment, unwrap to polar, correlate along the angle): the gold core by colour (Lab b, Otsu; blown-out pixels join it, outline points next to glare dropped, RANSAC circle) gives centre + scale, the core/coin radius ratio is measured on the template; the rotation is the FFT circular cross-correlation of the edge-direction field (relative to the radius, doubled angle, magnitude-normalised, high-passed, zero in/around clipped pixels) over the band `polar.band` of the core. 4/4 Pi captures, both variants; self-test 47/48 within 2 deg (worst 2.5) with heavy synthetic glare. Rejected: the outer rim (its bevel reflects the dark box and vanishes on some coins), Hough-only centres (too coarse), saturation for the core (glare has zero saturation and punches holes), Fourier-Mellin / learned features (unneeded / too slow on a Pi 4). **The webcam profile stays on `sift`**: its warm white balance makes the ring yellow, so the core isn't separable there.

- **One profile per camera** (`config/<profile>.yaml` over the shared `config.yaml`, templates in `assets/<profile>/`), so the user can move between the Windows dev rig and the Pi exhibit. P saves camera values and the capture tool saves the crop into the profile file; the back weight stays in `config.yaml`.
- **Pi camera: Picamera2, one stream at the full sensor 2592x1944** (the 1080p mode is a centre crop that cuts off the tray). AE and AWB off; controls are `ExposureTime` (µs), `AnalogueGain`, `ColourGains` (red/blue, keys w/W e/E; libcamera has no manual Kelvin). No focus control (M12 lens focused by hand). Preview configuration, not video (video caps the frame time at 33 ms). If the idle preview stutters, the agreed fallback is a low-res preview with a full-res switch on capture.
- **Matching searches a crop, not the whole frame.** Capturing the reference template (key 3) records the coin's centre + radius in the profile's `crop` section; `Matcher.detect` runs SIFT on a square of `crop.size` coin radii around it and the transform is shifted back to full-frame coordinates. null = whole frame with a warning (the webcam profile has none). `--debug` outlines it.
- **Display is fit to the screen and letterboxed** (`render.fit` + `render.letterbox`, screen size from `cv2.getWindowImageRect`). Drawing happens on screen-sized images; the captured/x-ray stills are scaled once and cached (`App._fit`).
- **Tray in, not case closed** (see GLOSSARY.md). Capture only while the tray is in; pulling it out ends the x-ray. Still simulated with C.
- **Snapshot only, no live tracking.** One capture per button press. The idle screen is the live camera plus instructions.
- **`reference.png` (normal coin) is the match target, `xray.png` is only the overlay.** Matching the modified coin directly worked poorly. Alignment happens ONCE, offline, by `--align`: no alignment at startup (user's request). Without reference.png it falls back to matching xray.png directly; without reference_aligned.png it matches reference.png and the exhibit refuses to start until `--align` is run.
- **`--align` straightens all three photos by the coin's stripes.** The 10 NIS coin has parallel straight stripes on the left of the core on both faces. Each photo is rotated so they are exactly vertical and on the left (whole-degree search over 360 deg + 0.1 deg refinement, maximising column sharpness of horizontal edges in the left half of the core annulus, `xray_alignment.stripe_radius`; scoring only the left half resolves the 180 deg ambiguity). Per-image overrides in `xray_alignment.manual_deg`. Outputs, all reference-template size, coin centred, alpha = coin: `reference_aligned.png` (the match target), `xray_aligned.png` (the overlay), `back_aligned.png`. So the reference_aligned->frame transform applies to the other two directly, and the reported match angle is relative to the straightened reference. Core stripes, not ring: on the modified coin the ring's stripes are a few degrees off the core's.
- **Only the drilled channel is overlaid** (`overlay.core_radius_frac: channel`, 2026-12-02): the modified coin's core lettering ("NEW SHEKELS") differs from the visitor's ("NEW SHEQALIM"), so only the channel is pasted and the rest of the core is the visitor's own. `--align` finds it in xray_aligned's core (`align.channel_mask`: darkness + Lab a/b distance from the core's median gold, blurred, top `overlay.channel.percentile` (85; 80 takes lettering), opened to drop stripes/text, largest region, closed, widened by `margin_frac`) and writes `xray_channel.png`; `detect: false` keeps a hand-drawn one. `Matcher.channel_mask()` feathers it; missing file -> the gold core below.
- **The gold core** (the previous default, branch `inner-core-overlay`; still the channel's fallback). The silver ring's lettering differs between coin variants, so the visitor's real ring stays visible. `overlay.core_radius_frac: core` (default) cuts the overlay mask to the gold core measured by colour on reference_aligned.png (`Matcher.reference_core_mask()`, soft edge), and `--align` scales/moves xray_aligned so ITS gold core lands on that circle. Reason (2026-12-02): the xray.png crop circle came out ~4% inside the modified coin's rim on both Pi captures, so a fraction of the crop circle (the old 0.69) cut the drilled channel short of the ring. A number = fraction of the crop circle (`Matcher.core_mask()`, still used for the SIFT back template); null = whole coin.
- **The drawn outline is the real outer edge** (`overlay.rim`, `xray/rim.py`, 2026-12-02): whole circles scored by the bright-to-dark step around them, near the core's centre and the reference radius; falls back to the match's outline. Drawing only (user agreed): matching stays off the rim. Reason: the reference's crop circle was ~11 px off its core (cores themselves sit only 3-5 px off-centre in the ring). 5/5 Pi captures.
- **`back.png` (as captured) is the back match template, only for detecting a flipped coin.** Front vs. back is decided by RANSAC inlier count. back.png is the modified coin's back (hole near the top).
- **`back_aligned.png` is mirrored left-right** after straightening (as seen through the coin from the front; the user confirmed horizontal mirror is the physical flip), so its stripes are on the right (the user: on the back face itself they're on the left). The back's stripes are scored in the ring (`xray_alignment.back_stripe_radius`), not the core: the palm tree's vertical edges beat the few core stripes and put back_aligned 12.5 deg off with the palm upside down (fixed 2026-12-02; the old note that its hole lands at the top of the rod was made on that wrong orientation). Don't rotate the back to line up the hole. Like xray_aligned, back_aligned is fitted by its gold core onto the reference's (`align.fit_core`, mirror-aware): sized by its crop circle it sat 12 px off and 3% small, so its dotted arc didn't follow the front's core (2026-12-02).
- **The back is blended into the x-ray as a mirrored weighted layer over the whole coin** (`render.composite_xray`). Front layer = the real coin from the frame (ring, inside the warped reference mask) + the xray_aligned core; then `coin = (1 - w) * front + w * back_aligned` (whole back incl. ring, inside its alpha), `w = overlay.back_weight` (0.4; 0/null = off, back_aligned.png then not needed). Mixed in grayscale when `tint.grayscale`. **`tint.invert` inverts the whole coin** (ring + core + back), background untouched (user approved a preview). The colour tint uses the same mixed coin gray. Tuned live with o/O in `--debug` (re-renders the x-ray on screen; P saves it with the camera values).
- **xray.png is not mirrored** (user confirmed). The modified coin is a different variant ("NEW SHEKELS", different ring lettering) from the user's reference coin ("NEW SHEQALIM", "ISRAEL" on the ring), plus the hole and wear: 0 SIFT features correspond, which is why --align uses the stripes instead of SIFT.
- **Similarity transform, not homography** (both methods return the same `M`: front matching template -> frame). The coin lies flat under a top-down camera. `scale_range` rejects degenerate fits. The scale is relative to the template **as captured** (`Template.px_scale` undoes the matching shrink), so the same coin in the same spot is 1 (without this, Pi templates were all rejected).
- **Matching runs at a fixed coin size, `matching.coin_px` (450), for speed** (the Pi took 38 s at full res). Templates and the crop are shrunk so the coin is that many pixels across; the overlays (`Matcher.coin`, `overlay`, `back_overlay`) stay at the aligned files' size and carry `warp_scale` so the x-ray stays sharp. `template_max_dim` now only caps the aligned images. FLANN (KD-trees built once per template) instead of brute force; `sift_features` caps at 2000; the back is skipped once the front matched (it only decides "flip it" vs "not found"). `composite_xray` works only in the coin's bounding box, and on one channel when grayscale.
- **The trigger is separate from the action.** `on_capture_button()` checks the tray and calls `capture_and_show_xray()` → `show_xray()`, so a future real button, tray switch, etc. can call these directly.
- **No auto-trigger.** Capture happens only on the button press, and only while the tray is in. Pulling the tray out ends the x-ray.
- **Radiograph look** (`tint.radiograph`, on by default, 2026-12-02; user: "realistic but still with the detail"): more metal = brighter. Black background (air) except the tray's printed antenna lines, faint (`traces`, user: not complete black around the coin; `render._draw_traces`, top-hat so plastic and glare drop out), the coin an even bright `base` plus the high-pass relief of both faces (inverted photo + back at back_weight; lighting/glare drop out), a brighter raised `rim`. The electronics are shown as if sealed INSIDE the coin (user: antennas inside, not drilled out): the surface relief carries on over them, a slightly darker soft `pocket`, and only the drilled photo's fine structure NOT inverted (`components`, shiny metal bright), kept `components_inset_frac` inside the pocket edge so the cut's torn wall drops out. An all-black channel was rejected (reads as a hole through the coin). Replaces invert/background_dim; grayscale only; the channel part only when `Matcher.overlay_is_channel`. `render._radiograph`.
- **The x-ray result is grayscale by default** (`tint.grayscale`, coin + background). Colour tint is off by default; enable it in config.
- **No camera auto modes.** Exposure, gain, white balance (and focus on the webcam) are fixed values from the profile, applied at open (no warm-up, no auto option). Tuned live only in `--debug`/capture tool, P saves to the profile file.
- **Brightness is fixed with camera exposure** (`CameraControl`), not software contrast. The user explicitly rejected software contrast because it can't recover clipped highlights.
- Templates are captured on the rig itself with the same lighting and exposure as runtime.

## Conventions

- New tunables go in `config.yaml` (shared) or `config/<profile>.yaml` (if they depend on the camera), not as constants in code.
- New keys: update the handling in `main()`, `key_legend()` in `main.py` (shown in `--debug`; camera keys come from the control's `legend()`), and the README keys table.
- The webcam opens with DirectShow (`cv2.CAP_DSHOW`). On DirectShow, exposure is roughly log2(seconds), and setting it switches to manual.
- Picamera2's `RGB888` format is B, G, R in memory: OpenCV's BGR, no conversion. Its packages come from apt: never pip-install opencv-python or numpy on the Pi.
- On the rig's camera, FOURCC must be set AFTER width/height, otherwise it stays YUY2 at 5.6 fps (MJPG: 25 fps). Measured on the rig.
- `cap.get()` costs ~20 ms on DirectShow: never call it per frame. `CameraControl.status()` uses cached values.
- `cv2.putText` can't render Hebrew. Instruction language is an open question.
- Keep it simple: this is a prototype to demo to the user's boss.

## Testing

No camera (and no Pi) is available to Claude; picamera2 can't be imported on Windows. Verify matching
and rendering with synthetic images: warp a template by a known rotation/scale into a 2592x1944 (pi) or
1920x1080 (webcam) frame, run `Matcher.match` with and without a crop, check the angle/scale, and
render through `App.render` with `app.screen = (1920, 1080)` to a PNG in the scratchpad. Real-camera
behaviour (Picamera2 controls, exposure support, Hough detection, SIFT on the shiny coin, Pi timing)
must be confirmed by the user on the rig.
