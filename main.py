"""X-ray 10 NIS coin exhibit.

Usage:
    python main.py [--source 0] [--debug] [--profile webcam|pi] [--config config.yaml]
    python main.py --capture-template               # capture + crop coin templates (1/2/3 = front/back/reference)
    python main.py --align                          # once: straighten the coin photos by their stripes
    python main.py --diagnose [frame.png ...]       # write matching diagnostics to debug/
    python main.py --photo                          # debug photo mode: Space = one photo, shown before | after

--profile picks the camera: config/<profile>.yaml over config.yaml, templates in
assets/<profile>/. Default: pi on a Raspberry Pi, webcam elsewhere.

Keys:
    Space  capture button (only works while the tray is in).
           In --debug: toggles the x-ray, no tray needed (C is not used).
    C      toggle the simulated tray-in switch (in/out, not in --debug)
    D      toggle the diagnostic view (--debug only)
    S      save the last captured frame to debug/ (--debug only, for --diagnose)
    Camera (--debug only; lowercase lowers, shift raises):
      webcam: b/B exposure, g/G gain, w/W white balance, f/F focus
      pi:     b/B exposure, g/G gain, w/W red gain, e/E blue gain
    o / O  lower / raise the back blend weight, overlay.back_weight (--debug only)
    P      save the camera values (profile file) and the back weight (config.yaml) (--debug only)
    Q/Esc  quit
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from xray import render
from xray.hardware import DummyHardware
from xray.matcher import Matcher, MatchResult
from xray.setup import DEFAULT_CONFIG, PROFILES, default_profile, load_config, open_camera, save_config_values

IDLE, SWEEP, XRAY, MESSAGE = "idle", "sweep", "xray", "message"


def key_legend(camera) -> list[tuple[str, str]]:
    """Shown in --debug mode. Keep in sync with the key handling in main(). The camera keys
    depend on the backend (camera.legend())."""
    return [
        ("Space", "x-ray on / off"),
        ("D", "debug view"),
        ("S", "save captured frame"),
        *camera.legend(),
        ("o / O", "back weight - / +"),
        ("P", "save camera values + back weight"),
        ("Q / Esc", "quit"),
    ]


class App:
    def __init__(self, cfg: dict, matcher: Matcher, hw: DummyHardware, debug: bool):
        self.cfg = cfg
        self.matcher = matcher
        self.hw = hw
        self.debug = debug
        self.debug_view = False
        self.camera = None  # camera control (setup.CameraControl / picam.PiCameraControl), set by main()
        self.screen: tuple[int, int] | None = None  # display (w, h); None = show frames as they are
        self._scaled: dict[str, tuple] = {}  # captured / x-ray images scaled to the screen, see _fit()

        self.state = IDLE
        self.state_since = time.monotonic()
        self.captured: np.ndarray | None = None
        self.xray_img: np.ndarray | None = None
        self.result: MatchResult | None = None
        self.message: list[str] = []
        self.fps = 0.0  # measured display rate, shown in --debug

    def _set_state(self, state: str) -> None:
        self.state = state
        self.state_since = time.monotonic()

    def tray_in(self) -> bool:
        """--debug ignores the tray: Space alone toggles the x-ray."""
        return self.debug or self.hw.is_tray_in()

    # --- triggers ----------------------------------------------------------
    def on_capture_button(self, frame: np.ndarray) -> None:
        """Physical button handler. Kept separate so any other trigger can call
        capture_and_show_xray() directly."""
        if not self.tray_in():
            print("[app] button ignored: the tray is out")
            return
        self.capture_and_show_xray(frame)

    def capture_and_show_xray(self, frame: np.ndarray) -> None:
        self.captured = frame.copy()
        self._scaled.clear()
        t0 = time.perf_counter()
        self.result = self.matcher.match(self.captured)
        print(f"[match] {self.result.summary()} ({(time.perf_counter() - t0) * 1000:.0f} ms)")

        if self.result.side == "front":
            self.show_xray()
        elif self.result.side == "back":
            self._show_message(self.cfg["text"]["flipped"])
        else:
            self._show_message(self.cfg["text"]["no_match"])

    def show_xray(self) -> None:
        self.xray_img = render.composite_xray(
            self.captured, self.matcher, self.result.M, self.cfg["tint"]
        )
        self._scaled.pop("xray", None)
        self._set_state(SWEEP)

    def adjust_back_weight(self, sign: int) -> None:
        """Debug: change overlay.back_weight live, re-rendering an x-ray on screen."""
        step = float(self.cfg["overlay"].get("back_weight_step", 0.05))
        w = round(min(1.0, max(0.0, self.matcher.back_weight + sign * step)), 4)
        if self.matcher.back_overlay is None:
            print("[app] no back_aligned.png loaded, back weight has no effect. Run: python main.py --align")
        self.matcher.back_weight = self.cfg["overlay"]["back_weight"] = w
        print(f"[app] back weight {w:g}  (P saves to config.yaml)")
        if self.state in (SWEEP, XRAY) and self.result is not None and self.result.M is not None:
            self.xray_img = render.composite_xray(self.captured, self.matcher, self.result.M, self.cfg["tint"])
            self._scaled.pop("xray", None)

    def save_back_weight(self) -> None:
        path = Path(self.cfg["config_path"])
        if save_config_values(path, "overlay", {"back_weight": self.matcher.back_weight}):
            print(f"[app] saved overlay.back_weight {self.matcher.back_weight:g} to {path}")

    def save_captured(self) -> None:
        if self.captured is None:
            print("[app] nothing captured yet")
            return
        out = Path(self.cfg["debug_dir"])
        out.mkdir(parents=True, exist_ok=True)
        path = out / time.strftime("capture_%Y%m%d_%H%M%S.png")
        cv2.imwrite(str(path), self.captured)
        print(f"[app] saved {path}  (analyse with: python main.py --diagnose {path})")

    def _show_message(self, lines: list[str]) -> None:
        self.message = lines
        self._set_state(MESSAGE)

    # --- per-frame update ----------------------------------------------------
    def update(self, frame: np.ndarray) -> None:
        elapsed = time.monotonic() - self.state_since
        timing = self.cfg["timing"]
        pressed = self.hw.consume_button_press()

        if self.state == IDLE:
            if pressed:
                self.on_capture_button(frame)
        elif pressed and self.debug:
            self._set_state(IDLE)  # --debug: Space toggles the x-ray (or dismisses a message) off
        elif self.state in (SWEEP, XRAY):
            if not self.tray_in():
                self._set_state(IDLE)
            elif self.state == SWEEP and elapsed >= timing["sweep_seconds"]:
                self._set_state(XRAY)
            elif (self.state == XRAY and not self.debug  # --debug: x-ray stays until Space
                  and elapsed >= timing["xray_hold_seconds"]):
                self._set_state(IDLE)
        elif self.state == MESSAGE:
            if elapsed >= timing["message_seconds"]:
                self._set_state(IDLE)

    def _fit(self, name: str, img: np.ndarray) -> np.ndarray:
        """A still image (captured / xray) scaled to the screen, cached: rescaling a 5 MP
        Pi frame every display frame would cost more than the drawing itself."""
        cached = self._scaled.get(name)
        if cached is None or cached[0] != self.screen:
            cached = self._scaled[name] = (self.screen, render.fit(img, self.screen))
        return cached[1]

    def render(self, frame: np.ndarray) -> np.ndarray:
        """The picture to show, scaled to fit the screen and letterboxed to its aspect ratio."""
        elapsed = time.monotonic() - self.state_since
        show_debug = self.debug and self.debug_view and self.result is not None

        def debug_img() -> np.ndarray:
            return render.fit(render.debug_view(self.captured, self.result, self.matcher.templates), self.screen)

        if self.state == IDLE:
            if self.debug:  # where the matcher will look; drawn before scaling, in frame pixels
                frame = render.draw_crop(frame.copy(), self.matcher.crop_rect(frame.shape))
            out = render.text_panel(render.fit(frame, self.screen), self.cfg["text"]["instructions"])
        elif self.state == SWEEP:
            progress = elapsed / self.cfg["timing"]["sweep_seconds"]
            out = render.sweep(self._fit("captured", self.captured), self._fit("xray", self.xray_img),
                               progress, self.cfg["sweep"])
        elif self.state == XRAY:
            out = debug_img() if show_debug else self._fit("xray", self.xray_img)
        else:  # MESSAGE
            base = debug_img() if show_debug else render.fit(frame, self.screen)
            out = render.text_panel(base, self.message)

        if self.debug:
            label = (f"{self.fps:.0f} fps  state: {self.state}  {self.camera.status()}  "
                     f"back {self.matcher.back_weight:g}  [D] debug view: {'on' if self.debug_view else 'off'}")
            out = render.corner_label(out, label) if not show_debug else out
            out = render.legend(out, key_legend(self.camera))
        return render.letterbox(out, self.screen)


def screen_size(win: str) -> tuple[int, int] | None:
    """The fullscreen window's size in pixels, or None while it is not known yet."""
    try:
        _, _, w, h = cv2.getWindowImageRect(win)
    except cv2.error:
        return None
    return (w, h) if w > 0 and h > 0 else None


def photo_keys(camera) -> str:
    """--photo key line, shown at the bottom. Keep in sync with run_photo_mode()."""
    cam = " ".join(k.replace(" ", "") for k, _ in camera.legend())
    return (f"[Space] photo  [Z] zoom  [D] debug view  [S] save photo  [{cam}] camera  "
            f"[o/O] back weight  [P] save settings  [Q] quit")


def photo_view(cfg: dict, app: App, screen: tuple[int, int], status: list[str], zoom: bool) -> np.ndarray:
    """before | after, each scaled to half the screen. Before = the photo (or the debug view
    with D); after = the x-ray, or the message a visitor would get. Zoomed to the matching
    crop when there is one, else the whole frame."""
    before = (render.debug_view(app.captured, app.result, app.matcher.templates) if app.debug_view
              else app.captured.copy())
    after = app.xray_img if app.result.side == "front" else app.captured
    crop = app.result.crop
    if zoom and crop is not None:
        x0, y0, x1, y1 = crop
        before, after = before[y0:y1, x0:x1], after[y0:y1, x0:x1]
    else:
        render.draw_crop(before, crop)
    half = (screen[0] // 2, screen[1])
    before, after = render.fit(before, half, upscale=True), render.fit(after, half, upscale=True)
    if app.result.side != "front":  # the message a visitor would get (top: the bottom has the status)
        after = render.text_panel(after, cfg["text"]["flipped" if app.result.side == "back" else "no_match"],
                                  where="top")
    out = np.hstack([render.corner_label(before, "before"), render.corner_label(after, "after")])
    return render.text_panel(out, status, scale=0.6)


def run_photo_mode(cfg: dict, app: App, cap, camera, win: str) -> None:
    """--photo: no live view, so the Pi spends nothing on drawing 5 MP frames. Space grabs one
    frame, matches it and shows before | after until the next Space. No tray needed."""
    screen = (1920, 1080)
    view = None
    timing = ""
    zoom = True
    while True:
        if cfg["display"]["fullscreen"]:
            new = screen_size(win) or screen
            if new != screen:
                screen, view = new, None
        if view is None:
            if app.captured is not None:
                view = photo_view(cfg, app, screen, [app.result.summary(), timing, photo_keys(camera)], zoom)
            else:
                view = render.text_panel(np.zeros((screen[1], screen[0], 3), np.uint8),
                                         ["Photo mode: press Space to take a photo", photo_keys(camera)],
                                         scale=0.6)
            view = render.letterbox(view, screen)
        cv2.imshow(win, view)

        key = cv2.waitKey(50) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            # Webcam: two reads, the first can be a frame queued before the key press.
            # Picamera2 already returns a frame started after the request.
            frame = None
            for _ in range(1 if cfg["camera"].get("backend") == "picamera2" else 2):
                ok, f = cap.read()
                frame = f if ok else frame
            if frame is None:
                print("[camera] frame grab failed")
                continue
            t0 = time.perf_counter()
            app.captured = frame.copy()
            app.result = app.matcher.match(app.captured)
            t1 = time.perf_counter()
            app.xray_img = (render.composite_xray(app.captured, app.matcher, app.result.M, cfg["tint"])
                            if app.result.side == "front" else None)
            t2 = time.perf_counter()
            timing = (f"{frame.shape[1]}x{frame.shape[0]}   match {(t1 - t0) * 1000:.0f} ms   "
                      f"x-ray {(t2 - t1) * 1000:.0f} ms   {camera.status()}")
            print(f"[photo] {app.result.summary()} | {timing}")
            view = None
        elif key == ord("d"):
            app.debug_view = not app.debug_view
            view = None
        elif key == ord("z"):
            zoom = not zoom
            view = None
        elif key == ord("s"):
            app.save_captured()
        elif key == ord("p"):
            camera.save()
            app.save_back_weight()
        elif camera.handle_key(key):
            pass  # applies to the next photo
        elif key in (ord("o"), ord("O")):
            app.adjust_back_weight(1 if key == ord("O") else -1)
            if app.result is not None and app.result.side == "front":
                app.xray_img = render.composite_xray(app.captured, app.matcher, app.result.M, cfg["tint"])
            view = None


def main() -> None:
    parser = argparse.ArgumentParser(description="X-ray coin exhibit")
    parser.add_argument("--source", type=int, default=None, help="webcam index (default: config)")
    parser.add_argument("--debug", action="store_true", help="enable the diagnostic view (D key)")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--profile", choices=PROFILES, default=None,
                        help="camera profile: config/<profile>.yaml + assets/<profile>/ "
                             f"(default here: {default_profile()})")
    parser.add_argument("--photo", action="store_true",
                        help="debug photo mode: no live view; Space takes one photo and shows it "
                             "next to its x-ray (before | after)")
    parser.add_argument("--capture-template", action="store_true",
                        help="capture and crop coin templates (1/2/3 = front/back/reference) "
                             "instead of running the exhibit")
    parser.add_argument("--align", action="store_true",
                        help="straighten reference/xray/back.png by their stripes once -> assets/<profile>/*_aligned.png")
    parser.add_argument("--diagnose", nargs="*", metavar="FRAME",
                        help="write matching diagnostics to debug/ (optionally for saved frames)")
    args = parser.parse_args()

    cfg = load_config(args.config, args.profile)
    index = args.source if args.source is not None else cfg["camera"]["index"]

    if args.capture_template:
        import capture_template
        capture_template.run(cfg, index)
        return
    if args.align:
        from xray import align
        align.run(cfg)
        return
    if args.diagnose is not None:
        from xray import diagnose
        diagnose.run(cfg, args.diagnose)
        return

    matcher = Matcher(cfg)
    hw = DummyHardware()
    app = App(cfg, matcher, hw, debug=args.debug or args.photo)

    cap, camera = open_camera(index, cfg)
    app.camera = camera

    win = cfg["display"]["window_name"]
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    if cfg["display"]["fullscreen"]:
        cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    if args.photo:
        try:
            run_photo_mode(cfg, app, cap, camera, win)
        finally:
            cap.release()
            cv2.destroyAllWindows()
        return

    last = time.perf_counter()
    frames = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[camera] frame grab failed")
                time.sleep(0.05)
                continue

            now = time.perf_counter()
            app.fps = 0.9 * app.fps + 0.1 / max(now - last, 1e-6)
            last = now

            if cfg["display"]["fullscreen"] and frames % 30 == 0:
                app.screen = screen_size(win)  # cheap; re-read now and then in case it changes
            frames += 1

            app.update(frame)
            cv2.imshow(win, app.render(frame))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif args.debug and key == ord("p"):
                camera.save()
                app.save_back_weight()
            elif args.debug and camera.handle_key(key):
                pass
            elif args.debug and key in (ord("o"), ord("O")):
                app.adjust_back_weight(1 if key == ord("O") else -1)
            elif key == ord(" "):
                hw.sim_press_button()
            elif key == ord("c") and not args.debug:
                hw.sim_toggle_tray()
            elif key == ord("d") and args.debug:
                app.debug_view = not app.debug_view
            elif key == ord("s") and args.debug:
                app.save_captured()
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
