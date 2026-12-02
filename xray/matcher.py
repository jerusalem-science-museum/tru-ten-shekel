"""Matching a captured frame against the coin templates: finds the coin's position,
rotation and scale, and whether it lies front or back up.

Two methods (`matching.method`):
  polar  the gold core by colour + a polar edge-direction correlation for the rotation
         (xray/polar.py). Works on every coin variant and tolerates glare. The default.
  sift   SIFT + FLANN + RANSAC (below). Only reliable on the reference's own coin variant
         under even lighting.

Matching targets (in assets/<profile>/):
  front = reference_aligned.png (a normal coin, palm side, straightened by
          `python main.py --align`). Falls back to reference.png, then xray.png, if missing.
  back  = back.png as captured (only used to detect a flipped coin).

The overlay is xray_aligned.png: xray.png (the modified coin) straightened into
the same frame as reference_aligned.png by --align (see align.py). So the reference ->
frame transform applies to the overlay (and to back_aligned.png, blended over the whole
coin at overlay.back_weight) as-is.

All transforms are 2x3 similarity transforms (rotation + uniform scale + translation).
The coin lies flat under a top-down camera, so this is enough and more robust than a
full homography.

Only a square around where the coin lies (the profile's `crop`, recorded with the reference
template) is searched; transforms are returned in full-frame coordinates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .rim import find_rim


@dataclass
class Template:
    name: str
    image: np.ndarray        # BGR
    mask: np.ndarray         # uint8, 255 inside the coin
    keypoints: list
    descriptors: np.ndarray | None
    # This image's size / its size as captured (matching templates are shrunk so the coin is
    # matching.coin_px across). Multiplying a match's scale by this makes it relative to the
    # camera's own pixels, so the same coin in the same spot measures 1.
    px_scale: float = 1.0
    # Overlays only: image pixels -> front matching template pixels. The overlays stay at the
    # aligned files' full size (sharp x-ray) while matching uses a smaller reference.
    warp_scale: float = 1.0
    index: object | None = None              # FLANN index of the descriptors (matching templates)


@dataclass
class FeatureMatch:
    """Result of matching template features to another image's features."""
    good: list = field(default_factory=list)      # cv2.DMatch passing the ratio test
    M: np.ndarray | None = None                   # 2x3, template -> other image
    inlier_mask: np.ndarray | None = None         # bool per entry of `good`

    @property
    def inliers(self) -> int:
        return 0 if self.inlier_mask is None else int(self.inlier_mask.sum())


@dataclass
class SideScore:
    good_matches: int = 0
    inliers: int = 0
    M: np.ndarray | None = None              # 2x3, template -> full-res frame
    inlier_pts: np.ndarray | None = None     # Nx2, full-res frame coords
    scale: float | None = None               # coin size vs. the template as captured (1 = same)
    skipped: bool = False                    # not tried (the back, once the front matched)
    score: float | None = None               # polar: normalised correlation at the best rotation
    second: float | None = None              # polar: the runner-up rotation's score

    def describe(self) -> str:
        if self.skipped:
            return "skipped"
        if self.score is not None:
            return f"score {self.score:.3f} (next angle {self.second:.3f})"
        return f"{self.inliers} inliers / {self.good_matches} good"


@dataclass
class Features:
    """SIFT features of the matched region of a frame (the crop, downscaled)."""
    kp: list
    des: np.ndarray | None
    scale: float                             # region pixels -> `image` pixels
    offset: tuple[int, int]                  # the region's top-left corner in the frame
    image: np.ndarray                        # the downscaled region the features come from

    def to_frame(self, M: np.ndarray) -> np.ndarray:
        """2x3 transform into `image` coords -> into full-res frame coords."""
        out = M / self.scale
        out[:, 2] += self.offset
        return out

    def from_frame(self, M: np.ndarray) -> np.ndarray:
        out = M.copy()
        out[:, 2] -= self.offset
        return out * self.scale


@dataclass
class MatchResult:
    side: str | None                          # "front", "back" or None
    scores: dict[str, SideScore] = field(default_factory=dict)
    crop: tuple[int, int, int, int] | None = None  # the matched region (x0, y0, x1, y1), None = whole frame
    core: tuple[float, float, float] | None = None  # polar: the gold core found (x, y, r), full-frame px
    note: str = ""                                 # why nothing matched, when known

    @property
    def M(self) -> np.ndarray | None:
        return self.scores[self.side].M if self.side else None

    @property
    def angle_deg(self) -> float | None:
        M = self.M
        return None if M is None else math.degrees(math.atan2(M[1, 0], M[0, 0]))

    @property
    def scale(self) -> float | None:
        """Coin size relative to the template as captured (1 = same size), see Template.px_scale."""
        return self.scores[self.side].scale if self.side else None

    def summary(self) -> str:
        parts = [f"{n}: {s.describe()}" for n, s in self.scores.items()]
        head = f"side={self.side}" + (f" ({self.note})" if self.note else "")
        if self.side:
            head += f" angle={self.angle_deg:.1f}deg scale={self.scale:.3f}"
        return head + " | " + ", ".join(parts)


def coin_diameter(mask: np.ndarray) -> float:
    """Diameter in pixels of the coin in a coin mask (from its area)."""
    return 2 * math.sqrt(max(1, np.count_nonzero(mask > 127)) / math.pi)


def resize_by(img: np.ndarray, mask: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray]:
    if s == 1:
        return img, mask
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return img, cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)


def load_image(path: str, max_dim: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return (BGR image, coin mask). Uses the PNG alpha channel as mask if present,
    otherwise assumes the coin fills the image and uses the inscribed circle."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read template image: {path}")

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        mask = np.where(img[:, :, 3] > 127, 255, 0).astype(np.uint8)
        img = img[:, :, :3].copy()
    else:
        h, w = img.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        cv2.circle(mask, (w // 2, h // 2), min(w, h) // 2, 255, -1)

    s = max_dim / max(img.shape[:2]) if max_dim else 1.0
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    return img, mask


class Matcher:
    def __init__(self, cfg: dict, require_overlay: bool = True):
        self.cfg = cfg["matching"]
        self.full_cfg = cfg
        self.rim_cfg = (cfg.get("overlay") or {}).get("rim") or {}
        assets = cfg["assets"]
        self.coin_px = float(self.cfg.get("coin_px") or 0)  # 0/null = match at full resolution
        self.sift = cv2.SIFT_create(nfeatures=self.cfg["sift_features"])
        self.bf = cv2.BFMatcher(cv2.NORM_L2)  # exact, for --diagnose; runtime matching uses FLANN
        self.crop_cfg = cfg.get("crop") or {}
        if self.crop_cfg.get("x") is None or not self.crop_cfg.get("radius"):
            print(f"[matcher] WARNING: no crop recorded for profile '{cfg.get('profile')}', matching the "
                  f"whole frame. Capture the reference (key 3 in --capture-template) to record it.")

        missing = [Path(assets[k]).name for k in ("front", "back") if not Path(assets[k]).exists()]
        if missing:
            raise SystemExit(
                f"No {' / '.join(missing)} in {Path(assets['front']).parent} (profile "
                f"'{cfg.get('profile')}'): each camera needs its own templates. Capture them with\n"
                f"  python main.py --capture-template   (3 = reference first: it records the crop, "
                f"then 1 = front, 2 = back)\n  python main.py --align")

        self.has_reference = Path(assets["reference"]).exists()
        # The straightened reference made by --align, in the same frame as xray_aligned.
        self.aligned = self.has_reference and Path(assets["reference_aligned"]).exists()
        if self.aligned:
            ref_path = assets["reference_aligned"]
        elif self.has_reference:
            print(f"[matcher] WARNING: {assets['reference_aligned']} missing, matching against "
                  f"reference.png as captured. Run once: python main.py --align")
            ref_path = assets["reference"]
        else:
            print(f"[matcher] WARNING: {assets['reference']} missing, matching against xray.png directly. "
                  f"Capture one with: python main.py --capture-template (key 3)")
            ref_path = assets["front"]

        # reference_aligned.png has the size reference.png had when --align loaded it, so its
        # size as captured is reference.png's.
        front_captured = assets["reference"] if self.aligned else None
        # The front at its file size: the coin's outline in the x-ray (and the overlays' frame).
        img, mask = load_image(ref_path)
        native = self._native_scale(img, front_captured or ref_path)
        # The frame is shrunk by the same factor as the front template, so the coin is
        # matching.coin_px across in both (the templates come from this camera).
        self.frame_scale = self._match_scale(mask, native) * native if self.coin_px else 1.0
        front = self.make_template("front", ref_path, captured=front_captured)
        self.coin = Template("coin", img, mask, [], None, warp_scale=max(front.image.shape[:2]) / max(img.shape[:2]))
        self.templates: dict[str, Template] = {
            "front": front,
            # As captured, only detects a flip. Core only (matching.back_core_only): the ring
            # lettering differs between mint years, so it would not match the visitor's coin.
            "back": self.make_template("back", assets["back"],
                                       core_only=self.cfg.get("back_core_only", True)),
        }
        self.overlay = self._load_overlay(assets, require_overlay)
        # Mirrored back, blended over the whole coin at this weight. 0/null = off.
        self.back_weight = float(cfg.get("overlay", {}).get("back_weight") or 0.0)
        self.back_overlay = self._load_back_overlay(assets, require_overlay)

        self.method = self.cfg.get("method", "sift")
        if self.method not in ("polar", "sift"):
            raise SystemExit(f"matching.method must be polar or sift, not {self.method!r}")
        self.polar = None
        if self.method == "polar":
            from .polar import PolarMatcher
            back_img, back_mask = load_image(assets["back"])
            # polar works on the templates at file size; this maps file px -> matching template px
            self._file_to_match = {"front": self.coin.warp_scale,
                                   "back": self.templates["back"].image.shape[1] / back_img.shape[1]}
            self.polar = PolarMatcher(self.cfg["polar"], {"front": (self.coin.image, self.coin.mask),
                                                         "back": (back_img, back_mask)})

    def _load_back_overlay(self, assets: dict, required: bool) -> Template | None:
        """back_aligned.png (made by --align, mirrored, same frame as the overlay), or
        None if there is no aligned reference to place it with. Loaded even at weight 0 so
        the weight can be raised live (o/O in --debug); only required when the weight > 0."""
        if self.overlay is None or not self.aligned:
            return None
        path = assets["back_aligned"]
        if not Path(path).exists():
            if not self.back_weight:
                return None
            if required:
                raise SystemExit(f"{path} missing. Run once: python main.py --align "
                                 f"(or set overlay.back_weight: 0)")
            print(f"[matcher] WARNING: {path} missing, x-ray without the back. Run: python main.py --align")
            return None
        img, mask = load_image(path)
        if img.shape[:2] != self.coin.image.shape[:2]:
            print(f"[matcher] WARNING: back overlay size {img.shape[1]}x{img.shape[0]} != reference size. "
                  f"Re-run: python main.py --align")
        return Template("back_xray", img, mask, [], None, warp_scale=self.coin.warp_scale)

    def _load_overlay(self, assets: dict, required: bool) -> Template | None:
        """The x-ray image in the front template's pixel coordinates, so the frame
        transform applies to it directly. With a reference that is xray_aligned.png,
        produced once by `python main.py --align` together with reference_aligned.png."""
        if not self.has_reference:
            path = assets["front"]
        else:
            path = assets["xray_aligned"]
            if not self.aligned or not Path(path).exists():
                if required:
                    raise SystemExit(f"{path} or reference_aligned.png missing. Run once: python main.py --align")
                return None
            made = [Path(assets[k]).stat().st_mtime for k in ("reference_aligned", "xray_aligned", "back_aligned")
                    if Path(assets[k]).exists()]
            newest_src = max(Path(assets[k]).stat().st_mtime for k in ("reference", "front", "back"))
            if min(made) < newest_src:
                print("[matcher] WARNING: reference.png, xray.png or back.png changed after the aligned "
                      "images were made. Re-run: python main.py --align")
        img, mask = load_image(path)
        if img.shape[:2] != self.coin.image.shape[:2]:
            print(f"[matcher] WARNING: overlay size {img.shape[1]}x{img.shape[0]} != reference size. "
                  f"Re-run: python main.py --align")
        core = None
        self.overlay_is_channel = False   # True: the overlay mask is the drilled channel only
        if self.has_reference and self.aligned:
            core = self.channel_mask(mask, assets)
            self.overlay_is_channel = core is not None
            if core is None:
                core = self.reference_core_mask(mask)
        return Template("xray", img, core if core is not None else self.core_mask(mask),
                        [], None, warp_scale=self.coin.warp_scale)

    def channel_mask(self, coin_mask: np.ndarray, assets: dict) -> np.ndarray | None:
        """The overlay mask with overlay.core_radius_frac: channel: xray_channel.png (the
        drilled channel, found by --align or drawn by hand), soft-edged. None = not set to
        `channel`, or the file is missing (then the gold core is used)."""
        ocfg = self.full_cfg.get("overlay", {})
        if ocfg.get("core_radius_frac") != "channel":
            return None
        path = assets["xray_channel"]
        if not Path(path).exists():   # e.g. the webcam: no gold core by colour, so --align made none
            print(f"[matcher] WARNING: {path} missing, overlaying the whole gold core. Run: python main.py --align")
            return None
        ch = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if ch.shape != coin_mask.shape:
            ch = cv2.resize(ch, (coin_mask.shape[1], coin_mask.shape[0]), interpolation=cv2.INTER_LINEAR)
        coin_r = math.sqrt(np.count_nonzero(coin_mask > 127) / math.pi)
        feather = max(float(ocfg.get("feather_frac", 0.0)), 1e-6) * coin_r
        ch = cv2.GaussianBlur(ch, (0, 0), feather / 2)
        print(f"[matcher] overlay: the drilled channel ({Path(path).name}, "
              f"{np.count_nonzero(ch > 127) / max(np.count_nonzero(coin_mask > 127), 1):.0%} of the coin)")
        return np.minimum(coin_mask, ch)

    def reference_core_mask(self, coin_mask: np.ndarray) -> np.ndarray | None:
        """The overlay mask with overlay.core_radius_frac: core: the gold core measured
        on reference_aligned.png (by colour, as the polar matcher does), soft-edged. This is
        exactly the circle that matching puts on the visitor's core, and --align fits
        xray_aligned's core onto it, so the drilled channel runs right up to the ring.
        None = not set to `core`, or the core wasn't found (then core_mask is used)."""
        ocfg = self.full_cfg.get("overlay", {})
        if ocfg.get("core_radius_frac") not in ("core", "channel"):   # channel: its fallback
            return None
        from .align import gold_core
        clip = self.cfg.get("polar", {}).get("clip_level", 245)
        core = gold_core(self.coin.image, self.coin.mask, clip)
        if core is None:
            print("[matcher] WARNING: gold core not found on reference_aligned.png, overlay cut at "
                  f"overlay.core_fallback_frac {ocfg.get('core_fallback_frac')}")
            return None
        coin_r = math.sqrt(np.count_nonzero(self.coin.mask > 127) / math.pi)
        feather = max(float(ocfg.get("feather_frac", 0.0)), 1e-6) * coin_r
        yy, xx = np.mgrid[:coin_mask.shape[0], :coin_mask.shape[1]]
        r = np.hypot(xx - core.cx, yy - core.cy)
        alpha = np.clip((core.r - r) / feather + 0.5, 0, 1)      # half-transparent on the core's edge
        print(f"[matcher] overlay: the reference's gold core, r={core.r:.1f} px "
              f"({core.r / coin_r:.3f} of the coin radius)")
        return np.minimum(coin_mask, (alpha * 255).astype(np.uint8))

    def core_mask(self, coin_mask: np.ndarray) -> np.ndarray:
        """Restrict the overlay to the inner core, so the real coin's silver ring (whose
        lettering differs between coin variants) stays visible. Soft-edged circle around
        the coin mask's centre, `overlay.core_radius_frac` of the coin radius."""
        ocfg = self.full_cfg.get("overlay", {})
        frac = ocfg.get("core_radius_frac")
        if frac in ("core", "channel"):
            frac = ocfg.get("core_fallback_frac", 0.71)
        if not frac:
            return coin_mask                                     # null/0 = whole coin
        ys, xs = np.nonzero(coin_mask)
        cx, cy = xs.mean(), ys.mean()
        coin_r = math.sqrt(len(xs) / math.pi)
        yy, xx = np.mgrid[:coin_mask.shape[0], :coin_mask.shape[1]]
        r = np.hypot(xx - cx, yy - cy) / coin_r
        feather = max(float(ocfg.get("feather_frac", 0.0)), 1e-6)
        alpha = np.clip((frac - r) / feather + 0.5, 0, 1)        # 1 inside, ramps to 0 across the edge
        return np.minimum(coin_mask, (alpha * 255).astype(np.uint8))

    @staticmethod
    def _native_scale(img: np.ndarray, captured: str) -> float:
        """Size of img / size of the image as captured (the file `captured`)."""
        orig = cv2.imread(captured, cv2.IMREAD_UNCHANGED)
        return max(img.shape[:2]) / max(orig.shape[:2]) if orig is not None else 1.0

    def _match_scale(self, mask: np.ndarray, native: float) -> float:
        """Resize factor that makes the coin matching.coin_px across (never enlarges past
        the size as captured)."""
        if not self.coin_px:
            return 1.0
        return min(1.0 / native, self.coin_px / coin_diameter(mask))

    def make_template(self, name: str, path: str, core_only: bool = False,
                      captured: str | None = None) -> Template:
        """A matching template, shrunk so the coin is matching.coin_px across.
        captured: the file with the template's size as captured, if not `path` itself."""
        img, mask = load_image(path)
        native = self._native_scale(img, captured or path)
        s = self._match_scale(mask, native)
        img, mask = resize_by(img, mask, s)
        mask = np.where(mask > 127, 255, 0).astype(np.uint8)
        coin_d = coin_diameter(mask)
        if core_only:
            mask = self.core_mask(mask)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp, des = self.sift.detectAndCompute(gray, mask)
        index = None
        if des is not None and len(des) >= 2:
            index = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 32})  # KD-trees
            index.add([des])
            index.train()
        print(f"[matcher] {name}: {len(kp)} keypoints from {path} "
              f"({img.shape[1]}x{img.shape[0]}, coin {coin_d:.0f} px, "
              f"{native * s:.3g}x the size as captured)")
        return Template(name, img, mask, kp, des, native * s, index=index)

    @property
    def front(self) -> Template:
        return self.templates["front"]

    # --- core feature matching ------------------------------------------------
    def match_features(self, t: Template, kp, des, ransac_threshold: float) -> FeatureMatch:
        fm = FeatureMatch()
        if t.index is None or des is None or len(des) < 2:
            return fm
        # Approximate nearest neighbours (FLANN, KD-trees built once per template): each frame
        # feature against the template's. Stored template -> frame like cv2.DMatch elsewhere.
        ratio = self.cfg["ratio_test"]
        for pair in t.index.knnMatch(des, k=2):
            if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
                fm.good.append(cv2.DMatch(pair[0].trainIdx, pair[0].queryIdx, pair[0].distance))
        if fm.good:  # one frame feature per template feature: keep the closest
            best: dict[int, cv2.DMatch] = {}
            for g in fm.good:
                if g.queryIdx not in best or g.distance < best[g.queryIdx].distance:
                    best[g.queryIdx] = g
            fm.good = list(best.values())
        if len(fm.good) < 3:
            return fm
        src = np.float32([t.keypoints[m.queryIdx].pt for m in fm.good])
        dst = np.float32([kp[m.trainIdx].pt for m in fm.good])
        M, inl = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac_threshold)
        if M is not None:
            fm.M, fm.inlier_mask = M, inl.ravel().astype(bool)
        return fm

    # --- runtime: frame -> templates ------------------------------------------
    def crop_rect(self, shape: tuple[int, ...]) -> tuple[int, int, int, int] | None:
        """(x0, y0, x1, y1) of the region matched in a frame of this shape: a square of
        crop.size coin radii around the coin position recorded with the reference template,
        clipped to the frame. None = the whole frame."""
        c = self.crop_cfg
        if c.get("x") is None or c.get("y") is None or not c.get("radius"):
            return None
        half = float(c.get("size") or 3.0) * float(c["radius"]) / 2
        h, w = shape[:2]
        x0, y0 = max(0, int(round(c["x"] - half))), max(0, int(round(c["y"] - half)))
        x1, y1 = min(w, int(round(c["x"] + half))), min(h, int(round(c["y"] + half)))
        if x1 - x0 < 32 or y1 - y0 < 32:
            return None
        return x0, y0, x1, y1

    def detect(self, frame: np.ndarray) -> Features:
        """SIFT features of the matched region (the crop, else the whole frame), shrunk like
        the templates so the coin is about matching.coin_px across."""
        rect = self.crop_rect(frame.shape)
        region = frame if rect is None else frame[rect[1]:rect[3], rect[0]:rect[2]]
        s = min(1.0, self.frame_scale)
        small = cv2.resize(region, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else region
        kp, des = self.sift.detectAndCompute(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), None)
        return Features(kp, des, s, (0, 0) if rect is None else (rect[0], rect[1]), small)

    def match(self, frame: np.ndarray) -> MatchResult:
        if self.polar is not None:
            return self.match_polar(frame)
        f = self.detect(frame)
        result = MatchResult(side=None, crop=self.crop_rect(frame.shape))
        result.scores["front"] = self._score(self.front, f)
        if result.scores["front"].inliers >= self.cfg["min_inliers"]:
            result.scores["back"] = SideScore(skipped=True)  # only needed to tell "flip it" from "not found"
        else:
            result.scores["back"] = self._score(self.templates["back"], f)

        # The back has its own (lower) threshold: it only decides "flip it" vs. "not found",
        # so a false positive there is cheap, and its core-only template has fewer features.
        best = max(result.scores, key=lambda n: result.scores[n].inliers)
        need = self.cfg["min_inliers"]
        if best == "back":
            need = self.cfg.get("min_inliers_back") or need
        if result.scores[best].inliers >= need:
            result.side = best
        return result

    def expected_core_radius(self) -> float:
        """Polar: the front template's core radius in camera pixels (scale 1)."""
        t = self.templates["front"]
        return self.polar.templates["front"].core.r * self._file_to_match["front"] / t.px_scale

    def outline(self, M: np.ndarray, frame: np.ndarray | None = None) -> tuple[float, float, float]:
        """The coin's outline in the frame (cx, cy, r) for drawing, M = front matching template ->
        frame. From the template's crop circle and (polar) the core's centre; with a frame, its
        real edge (overlay.rim) when that is clear."""
        A = M.copy()
        A[:, :2] *= self.coin.warp_scale
        h, w = self.coin.image.shape[:2]
        r = coin_diameter(self.coin.mask) / 2 * float(np.hypot(A[0, 0], A[1, 0]))
        cx, cy = A @ np.array([w / 2, h / 2, 1.0])
        rc = self.rim_cfg
        if frame is not None and rc.get("enabled"):
            x, y = cx, cy
            if self.polar is not None:      # a better start: the core's centre
                core = self.polar.templates["front"].core
                s = self._file_to_match["front"]
                x, y = M @ np.array([core.cx * s, core.cy * s, 1.0])
            found = find_rim(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), x, y, r, rc)
            if found is not None:
                return found
            print("[rim] no clear coin edge, outline placed by the match")
        return float(cx), float(cy), r

    def match_polar(self, frame: np.ndarray) -> MatchResult:
        """matching.method polar: see xray/polar.py. Same result as SIFT's (M = front matching
        template -> frame), with correlation scores instead of inlier counts."""
        pcfg = self.cfg["polar"]
        rect = self.crop_rect(frame.shape)
        region = frame if rect is None else frame[rect[1]:rect[3], rect[0]:rect[2]]
        off = np.float64([0, 0] if rect is None else rect[:2])
        result = MatchResult(side=None, crop=rect)
        lo, hi = self.cfg["scale_range"]
        r0 = self.expected_core_radius()
        core = self.polar.find(region, (lo * r0, hi * r0))
        if core is None:
            result.note = (f"no gold core of radius {lo * r0:.0f}..{hi * r0:.0f} px found "
                           f"(matching.scale_range)")
            return result
        result.core = (core.cx + off[0], core.cy + off[1], core.r)
        if core.contrast < pcfg["min_core_contrast"]:
            result.note = (f"core not yellow enough vs. its ring: {core.contrast:.0f} < "
                           f"matching.polar.min_core_contrast {pcfg['min_core_contrast']}")
            return result
        for name, side in self.polar.match(region, core).items():
            M = side.M.copy()
            M[:, :2] /= self._file_to_match[name]
            M[:, 2] += off
            result.scores[name] = SideScore(M=M, score=side.peak.score, second=side.peak.second,
                                            scale=math.hypot(M[0, 0], M[1, 0]) * self.templates[name].px_scale)
        best = max(result.scores, key=lambda n: result.scores[n].score)
        s = result.scores[best]
        ratio = s.score / max(s.second, 1e-9)
        if s.score < pcfg["min_score"]:
            result.note = f"best score {s.score:.3f} < matching.polar.min_score {pcfg['min_score']}"
        elif ratio < pcfg["min_peak_ratio"]:
            result.note = (f"no clear rotation: best/next angle {ratio:.2f} < "
                           f"matching.polar.min_peak_ratio {pcfg['min_peak_ratio']}")
        else:
            result.side = best
        return result

    def _score(self, t: Template, f: Features) -> SideScore:
        fm = self.match_features(t, f.kp, f.des, self.cfg["ransac_threshold"])
        score = SideScore(good_matches=len(fm.good))
        if fm.M is None:
            return score
        # Reject degenerate fits (e.g. RANSAC collapsing scattered matches to a point). The scale
        # is relative to the template as captured, so the same coin in the same spot is 1.
        lo, hi = self.cfg["scale_range"]
        scale = math.hypot(fm.M[0, 0], fm.M[1, 0]) / f.scale * t.px_scale
        if not lo <= scale <= hi:
            if fm.inliers >= self.cfg["min_inliers"]:  # a real match thrown away: say why
                print(f"[matcher] {t.name}: rejected {fm.inliers} RANSAC inliers: scale {scale:.3f} "
                      f"outside matching.scale_range [{lo:g}, {hi:g}]")
            return score
        score.scale = scale
        dst = np.float32([f.kp[m.trainIdx].pt for m in fm.good])
        score.inliers = fm.inliers
        score.M = f.to_frame(fm.M)
        score.inlier_pts = dst[fm.inlier_mask] / f.scale + np.float32(f.offset)
        return score
