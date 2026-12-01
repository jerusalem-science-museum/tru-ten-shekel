"""Raspberry Pi camera (CSI, libcamera) through Picamera2: camera.backend = picamera2.

Imported only for that backend: picamera2 comes from apt (python3-picamera2), not pip.

No auto modes, as with the webcam: auto exposure and auto white balance are off from the
first frame. Exposure is in microseconds, gain is libcamera's AnalogueGain, and white balance
is the red/blue colour gains (libcamera has no manual Kelvin setting). The OV5647's M12 lens
is focused by hand, so there is no focus control.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from picamera2 import Picamera2

from .setup import save_config_values

# config key -> (lower/raise keys, legend label, minimum)
PARAMS = {
    "exposure_us": ("bB", "exposure (us)", 100),
    "analogue_gain": ("gG", "gain", 1.0),
    "red_gain": ("wW", "red gain", 0.1),
    "blue_gain": ("eE", "blue gain", 0.1),
}


def controls_from(cam_cfg: dict) -> dict:
    return {
        "AeEnable": False,
        "AwbEnable": False,
        "ExposureTime": int(cam_cfg["exposure_us"]),
        "AnalogueGain": float(cam_cfg["analogue_gain"]),
        "ColourGains": (float(cam_cfg["red_gain"]), float(cam_cfg["blue_gain"])),
    }


class PiCapture:
    """cv2.VideoCapture look-alike: read() -> (ok, BGR frame), release()."""

    def __init__(self, index: int, cam_cfg: dict):
        self.picam = Picamera2(index)
        size = (int(cam_cfg["width"]), int(cam_cfg["height"]))
        # "RGB888" is stored B, G, R in memory: exactly OpenCV's BGR. Preview configuration,
        # not video: the video one caps the frame time at 33 ms, which limits the exposure.
        config = self.picam.create_preview_configuration(
            main={"size": size, "format": "RGB888"}, buffer_count=3, controls=controls_from(cam_cfg))
        self.picam.configure(config)
        self.picam.start()
        self.metadata: dict = {}  # of the last frame: the values the sensor actually used
        sensor = self.picam.camera_configuration().get("sensor", {})
        print(f"[camera] picamera2 {index} ({self.picam.camera_properties.get('Model')}) opened at "
              f"{size[0]}x{size[1]}, sensor mode {sensor.get('output_size')}")

    def read(self) -> tuple[bool, np.ndarray | None]:
        try:
            request = self.picam.capture_request()
        except Exception as e:  # noqa: BLE001 - keep the exhibit loop alive
            print(f"[camera] capture failed: {e}")
            return False, None
        try:
            frame = request.make_array("main")  # a copy, safe after release()
            self.metadata = request.get_metadata()
        finally:
            request.release()
        return True, frame

    def release(self) -> None:
        self.picam.stop()
        self.picam.close()


class PiCameraControl:
    """Same interface as setup.CameraControl. b/B exposure, g/G gain, w/W red gain,
    e/E blue gain (lowercase lowers, shift raises), P saves to the profile file.

    New values take effect a few frames later, and the sensor may clamp them (e.g. exposure
    to the frame time), so status() shows what it actually used on the last frame (from the
    frame metadata, no extra cost)."""

    def __init__(self, cap: PiCapture, cfg: dict):
        self.cap = cap
        self.cam_cfg = cfg["camera"]
        self.config_path = Path(cfg["profile_path"])
        self.steps = self.cam_cfg.get("adjust_steps", {})

    def apply_config(self) -> None:
        self.cap.picam.set_controls(controls_from(self.cam_cfg))
        print("[camera] " + ", ".join(f"{k}={float(self.cam_cfg[k]):g}" for k in PARAMS))

    def legend(self) -> list[tuple[str, str]]:
        return [(f"{k[0]} / {k[1]}", f"{label} - / +") for k, label, _ in PARAMS.values()]

    def status(self) -> str:
        md = self.cap.metadata
        gains = md.get("ColourGains") or (float("nan"), float("nan"))
        return (f"exposure {md.get('ExposureTime', float('nan')):g}us  "
                f"gain {md.get('AnalogueGain', float('nan')):.2f}  "
                f"red {gains[0]:.2f}  blue {gains[1]:.2f}")

    def handle_key(self, key: int) -> bool:
        if key == ord("p"):
            self.save()
            return True
        for name, (keys, _, minimum) in PARAMS.items():
            if key in (ord(keys[0]), ord(keys[1])):
                break
        else:
            return False

        step = float(self.steps.get(name, 1))
        before = float(self.cam_cfg[name])
        after = round(max(minimum, before + (step if key == ord(keys[1]) else -step)), 4)
        self.cam_cfg[name] = after
        self.cap.picam.set_controls(controls_from(self.cam_cfg))
        print(f"[camera] {name} {before:g} -> {after:g}  (P saves to {self.config_path.name}; "
              f"the status line shows what the sensor really uses)")
        return True

    def save(self) -> None:
        if save_config_values(self.config_path, "camera", {k: float(self.cam_cfg[k]) for k in PARAMS}):
            print(f"[camera] saved to {self.config_path}: {self.status()}")


def open_picamera(index: int, cfg: dict) -> tuple[PiCapture, PiCameraControl]:
    cap = PiCapture(index, cfg["camera"])
    control = PiCameraControl(cap, cfg)
    control.apply_config()
    return cap, control
