"""Shared helpers: config loading (base + camera profile), camera opening and live camera tuning.

Config = config.yaml (shared: texts, timings, look) with the active camera profile's file
config/<profile>.yaml merged over it (camera, matching thresholds, crop, alignment
overrides). Each profile has its own templates in assets/<profile>/.
"""

from __future__ import annotations

import platform
import re
import sys
from pathlib import Path

import cv2
import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"
PROFILES = ("webcam", "pi")
ASSET_KEYS = ("reference", "front", "back", "reference_aligned", "xray_aligned", "back_aligned", "xray_channel")


def default_profile() -> str:
    """pi on a Raspberry Pi (Linux on ARM), webcam everywhere else."""
    arm = platform.machine().lower() in ("aarch64", "arm64", "armv7l", "armv6l")
    return "pi" if sys.platform.startswith("linux") and arm else "webcam"


def _merge(base: dict, over: dict) -> None:
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value


def load_config(path: str | Path = DEFAULT_CONFIG, profile: str | None = None) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    profile = profile or default_profile()
    profile_path = path.parent / "config" / f"{profile}.yaml"
    if not profile_path.exists():
        raise SystemExit(f"Camera profile file {profile_path} not found")
    _merge(cfg, yaml.safe_load(profile_path.read_text(encoding="utf-8")) or {})
    print(f"[config] profile '{profile}' ({profile_path.name} over {path.name})")

    cfg["profile"] = profile
    cfg["config_path"] = str(path)            # shared values (back weight) are saved here
    cfg["profile_path"] = str(profile_path)   # camera values and the crop are saved here
    # Each camera has its own templates: assets/<profile>/<file name>.
    assets_dir = path.parent / "assets" / profile
    for key in ASSET_KEYS:
        cfg["assets"][key] = str(assets_dir / cfg["assets"][key])
    cfg["debug_dir"] = str(path.parent / cfg.get("debug_dir", "debug"))
    return cfg


def save_config_values(path: Path, section_name: str, values: dict[str, float]) -> bool:
    """Replace `key: value` lines inside a top-level section of a YAML file, keeping comments."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    m = re.search(rf"^{section_name}:\n(?:[ \t].*\n|\n)*", text, re.M)
    if not m:
        print(f"[config] no {section_name} section in {path}, nothing saved")
        return False
    section = m.group(0)
    for key, v in values.items():
        section = re.sub(rf"^([ \t]+{key}:[ \t]*)[^#\n]*?([ \t]*(#.*)?)$",
                         lambda mm, v=v: f"{mm.group(1)}{v:g}{mm.group(2)}",
                         section, count=1, flags=re.M)
    path.write_text(text[:m.start()] + section + text[m.end():], encoding="utf-8")
    return True


# --- OpenCV backend (USB webcam via DirectShow on Windows) -------------------------

# Fixed camera parameters: config key -> (property, lower/raise keys, legend label).
# No auto modes: on DirectShow, setting a value puts that control in manual mode.
PARAMS = {
    "exposure": (cv2.CAP_PROP_EXPOSURE, "bB", "exposure"),
    "gain": (cv2.CAP_PROP_GAIN, "gG", "gain"),
    "wb_temperature": (cv2.CAP_PROP_WB_TEMPERATURE, "wW", "white balance"),
    "focus": (cv2.CAP_PROP_FOCUS, "fF", "focus"),
}


class CameraControl:
    """Applies the fixed camera parameters from config and lets you tune them live.

    Lowercase key lowers, uppercase (shift) raises: b/B exposure, g/G gain,
    w/W white balance, f/F focus. P writes the current values to the profile file.
    After each change the value is read back, so you can see whether the camera
    actually accepted it."""

    def __init__(self, cap: cv2.VideoCapture, cfg: dict):
        self.cap = cap
        self.cam_cfg = cfg["camera"]
        self.config_path = Path(cfg["profile_path"])
        self.steps = self.cam_cfg.get("adjust_steps", {})
        # Last read-back values, for status(). cap.get() is slow on DirectShow
        # (~20 ms each), so it must not be called every frame.
        self.current: dict[str, float] = {}

    def apply_config(self) -> None:
        """Set every parameter to its fixed value from config."""
        report = []
        for key, (prop, _, _) in PARAMS.items():
            value = self.cam_cfg[key]
            ok = self.cap.set(prop, value)
            actual = self.current[key] = self.cap.get(prop)
            report.append(f"{key}={actual:g}" + ("" if ok and actual == value else f" (asked {value:g}!)"))
        print("[camera] " + ", ".join(report))

    def legend(self) -> list[tuple[str, str]]:
        return [(f"{k[0]} / {k[1]}", f"{label} - / +") for _, k, label in PARAMS.values()]

    def value(self, key: str) -> float:
        return self.cap.get(PARAMS[key][0])

    def status(self) -> str:
        return "  ".join(f"{k} {self.current.get(k, float('nan')):g}" for k in PARAMS)

    def handle_key(self, key: int) -> bool:
        if key == ord("p"):
            self.save()
            return True
        for name, (prop, keys, _) in PARAMS.items():
            if key in (ord(keys[0]), ord(keys[1])):
                break
        else:
            return False

        step = float(self.steps.get(name, 1))
        before = self.value(name)
        target = before + (step if key == ord(keys[1]) else -step)
        ok = self.cap.set(prop, target)
        after = self.current[name] = self.value(name)
        if ok and after != before:
            self.cam_cfg[name] = after
            print(f"[camera] {name} {before:g} -> {after:g}  (P saves to {self.config_path.name})")
        else:
            print(f"[camera] {name} NOT changed: requested {target:g}, camera reports {after:g} "
                  f"(set() returned {ok}). The camera may be at its limit or not support this.")
        return True

    def save(self) -> None:
        """Write the current values into the profile's camera section, keeping comments."""
        if save_config_values(self.config_path, "camera", {k: self.value(k) for k in PARAMS}):
            print(f"[camera] saved to {self.config_path}: {self.status()}")


def open_camera(index: int, cfg: dict):
    """Open the profile's camera. Returns (capture, control): capture has read() -> (ok, BGR
    frame) and release(); control has apply_config(), status(), legend(), handle_key(), save()."""
    if cfg["camera"].get("backend", "opencv") == "picamera2":
        from .picam import open_picamera  # needs the apt package python3-picamera2
        return open_picamera(index, cfg)

    cam_cfg = cfg["camera"]
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # DirectShow: fast open + settings work on Windows
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera {index}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_cfg["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_cfg["height"])
    if cam_cfg.get("fourcc"):  # must come AFTER the resolution: set before it, DirectShow
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cam_cfg["fourcc"]))  # stays YUY2 (5.6 fps)

    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    # Some drivers report the FOURCC as a negative (signed) int, or -1 when unknown.
    raw = int(cap.get(cv2.CAP_PROP_FOURCC))
    fcc = "unknown" if raw in (0, -1) else "".join(
        chr(b) if 32 <= b < 127 else "?" for b in (raw & 0xFFFFFFFF).to_bytes(4, "little"))
    print(f"[camera] {index} opened at {int(w)}x{int(h)}, format {fcc!r}, "
          f"driver fps {cap.get(cv2.CAP_PROP_FPS):g}")

    control = CameraControl(cap, cfg)
    control.apply_config()  # fixed from the first frame, no auto warm-up
    return cap, control
