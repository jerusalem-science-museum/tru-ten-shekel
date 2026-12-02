"""Coin pose from the gold core and a polar edge-direction correlation (`matching.method: polar`).

The standard approach of coin-recognition systems (segment the coin, unwrap it to polar
coordinates, find the rotation by correlating along the angle), made robust to glare:

1. Position and size: the gold core of the bimetal coin, found by COLOUR (the Lab b channel,
   yellow), not brightness. Glare changes brightness a lot and the yellow little; blown-out
   pixels count as "maybe core" so a streak can't cut the core apart, and the core's outline
   is fitted (RANSAC + least squares) only where it doesn't touch glare. The outer rim is not
   used: its bevel reflects the dark box and disappears on some coins. Needs a white balance
   under which the silver ring isn't yellow (the Pi's; not the webcam rig's, see find_core).
2. Rotation: for every pixel, the direction of the edge through it, measured relative to the
   radius (so it doesn't change when the coin turns) and in doubled-angle form (an edge that
   flips from dark->bright to bright->dark under glare counts the same). Only edge DIRECTION
   counts, not strength, and edges in and right around blown-out pixels are ignored. Both the
   frame's coin and the template are unwrapped to polar coordinates (rows = angle); a
   rotation is then a shift along the rows, scored for every angle at once by an FFT
   circular cross-correlation over the radius band `polar.band` (inside the core: the
   stripes and the "10", the same on every coin variant; the ring's lettering is not).
3. Front or back: the same correlation against back.png; the higher normalised peak wins.

Tested on the Pi captures: both coin variants ("NEW SHEKELS", "NEW SHEQALIM"; SIFT matched
only the reference's own variant), within 1 deg under rotation and 2.5 deg with heavy synthetic
glare. `--diagnose` repeats that test on any saved frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


def _disk(d: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d, d))


def fit_circle(pts: np.ndarray) -> tuple[float, float, float]:
    """Algebraic least-squares circle through Nx2 points (Kasa fit)."""
    x, y = pts[:, 0], pts[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    (cx, cy, c), *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    return float(cx), float(cy), math.sqrt(max(c + cx * cx + cy * cy, 0.0))


def ransac_circle(pts: np.ndarray, min_r: float, max_r: float, tol: float,
                  iters: int = 300, seed: int = 0) -> np.ndarray | None:
    """Inlier mask of the circle (radius in [min_r, max_r]) through the most points."""
    rng = np.random.default_rng(seed)
    best, best_n = None, 0
    for _ in range(iters):
        cx, cy, r = fit_circle(pts[rng.choice(len(pts), 3, replace=False)])
        if not min_r <= r <= max_r:
            continue
        inl = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r) < tol
        if inl.sum() > best_n:
            best, best_n = inl, int(inl.sum())
    return best


def clipped_mask(bgr: np.ndarray, level: int) -> np.ndarray:
    """Blown-out highlights (glare): any channel at or above `level`. uint8 0/255."""
    return (bgr.max(axis=2) >= level).astype(np.uint8) * 255


@dataclass
class Core:
    cx: float
    cy: float
    r: float
    support: float      # fraction of the core's outline the fit used (low = mostly glare/occluded)
    contrast: float = 0.0  # core yellowness minus the ring's around it, see core_contrast()


def yellowness(bgr: np.ndarray) -> np.ndarray:
    """Lab b channel (blue..yellow), smoothed. On the Pi's frames the gold core is a clean
    bright disk in it even under glare: glare changes brightness a lot and the colour little."""
    return cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 2], (0, 0), 2)


def _disk_mask(shape, cx, cy, r) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    cv2.circle(m, (round(cx), round(cy)), max(1, round(r)), 255, -1)
    return m


def core_contrast(yellow: np.ndarray, cx: float, cy: float, r: float) -> float:
    """Median yellowness inside the core minus in the band just outside it (the silver ring).
    ~30 on the Pi's coins, ~0 on an empty tray."""
    h, w = yellow.shape
    yy, xx = np.ogrid[:h, :w]
    d = np.hypot(xx - cx, yy - cy) / r
    inside, ring = yellow[d < 0.9], yellow[(d > 1.1) & (d < 1.3)]
    if inside.size < 50 or ring.size < 50:
        return 0.0
    return float(np.median(inside)) - float(np.median(ring))


def find_core(bgr: np.ndarray, clip_level: int, work: float = 0.5, min_r: float | None = None,
              max_r: float | None = None) -> Core | None:
    """The gold core: yellowness() thresholded with Otsu. Blown-out pixels join the yellow so
    a glare streak can't cut the core apart, but outline points next to glare are dropped;
    RANSAC circle on the rest of the outline, then least squares. Radii in input pixels;
    min_r/max_r limit the core.

    Needs a white balance under which the silver ring is NOT yellow (the Pi's): on the webcam
    rig the ring is warm too and this finds the whole coin."""
    small = cv2.resize(bgr, None, fx=work, fy=work, interpolation=cv2.INTER_AREA) if work != 1 else bgr
    yel = yellowness(small)
    _, yellow = cv2.threshold(yel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yellow = cv2.morphologyEx(yellow, cv2.MORPH_OPEN, _disk(7))
    clip = cv2.dilate(clipped_mask(small, clip_level), _disk(9))
    n, lab = cv2.connectedComponents(cv2.bitwise_or(yellow, clip))
    count = np.bincount(lab[yellow > 0], minlength=n)   # the component holding the most yellow
    count[0] = 0
    i = int(np.argmax(count))
    if count[i] < 100:
        return None
    cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=cv2.contourArea)[:, 0, :]
    near_glare = cv2.dilate(clip, _disk(9))
    pts = c[near_glare[c[:, 1], c[:, 0]] == 0].astype(np.float64) / work
    if len(pts) < 30:
        return None
    lo, hi = min_r or 10.0, max_r or 1e9
    keep = ransac_circle(pts, lo, hi, tol=max(2.0, 1.5 / work))
    if keep is None or keep.sum() < 30:
        return None
    for _ in range(3):  # engraving touching the edge bites into the blob: drop what sits off the circle
        cx, cy, r = fit_circle(pts[keep])
        res = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        keep = res < max(1.5, 2.5 * float(np.median(res[keep])))
    if not lo <= r <= hi:
        return None
    return Core(cx, cy, r, float(keep.sum()) / len(c), core_contrast(yel, cx * work, cy * work, r * work))


def orientation_field(gray: np.ndarray, cx: float, cy: float, valid: np.ndarray,
                      blur: float = 1.5, hp_sigma: float = 4.0, mag_floor: float = 8.0):
    """(re, im) of w * exp(2i (theta - phi)): theta = edge (gradient) direction, phi = the
    pixel's polar angle around (cx, cy). w ~ 1 on any real edge, ~ 0 in flat areas (direction,
    not strength, counts), 0 where `valid` is 0. The high-pass drops soft edges (glare halos,
    uneven lighting) and keeps the sharp ones (engraving, stripes)."""
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), blur)
    g = g - cv2.GaussianBlur(g, (0, 0), hp_sigma)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    h, w = gray.shape
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    rel = 2 * (np.arctan2(gy, gx) - np.arctan2(yy - cy, xx - cx))
    wgt = mag / (mag + mag_floor) * valid
    return (wgt * np.cos(rel)).astype(np.float32), (wgt * np.sin(rel)).astype(np.float32)


class Signature:
    """A coin's polar edge-direction field: rows = angle_bins angles, columns = the radius band,
    the coin scaled to radius_px. The ring average is removed (circles look the same at every
    angle and would only raise the floor), and its FFT along the angle is kept."""

    def __init__(self, bgr: np.ndarray, cx: float, cy: float, coin_r: float, pcfg: dict):
        R, n_a = int(pcfg["radius_px"]), int(pcfg["angle_bins"])
        s = R / coin_r
        size, c = 2 * R + 8, R + 4
        M = np.float32([[s, 0, c - s * cx], [0, s, c - s * cy]])
        g = cv2.warpAffine(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), M, (size, size),
                           flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        clip = cv2.warpAffine(clipped_mask(bgr, int(pcfg["clip_level"])), M, (size, size))
        # no edges in or right around glare: its outline is a long straight edge, like a stripe
        valid = 1.0 - cv2.dilate(clip, _disk(15)).astype(np.float32) / 255.0
        re, im = orientation_field(g, c, c, valid)
        flags = cv2.INTER_LINEAR | cv2.WARP_POLAR_LINEAR
        z = (cv2.warpPolar(re, (R, n_a), (c, c), R, flags)
             + 1j * cv2.warpPolar(im, (R, n_a), (c, c), R, flags))
        lo, hi = pcfg["band"]
        z = z[:, int(lo * R):int(hi * R)]
        z = z - z.mean(axis=0, keepdims=True)
        self.norm = float(np.sqrt((np.abs(z) ** 2).sum()))
        self.F = np.fft.fft(z, axis=0)
        self.n_a = n_a


@dataclass
class Peak:
    angle: float        # degrees, image coordinates (y down: clockwise on screen), -180..180
    score: float        # normalised correlation at the best angle (1 = identical edges)
    second: float       # best score at least `exclude_deg` away (the runner-up rotation)


def best_rotation(frame: Signature, tmpl: Signature, exclude_deg: float = 15.0) -> Peak:
    """Correlation for every rotation at once; the best one, refined between bins."""
    n = frame.n_a
    c = np.fft.ifft((frame.F * np.conj(tmpl.F)).sum(axis=1)).real / (frame.norm * tmpl.norm + 1e-9)
    k = int(np.argmax(c))
    y0, y1, y2 = c[k - 1], c[k], c[(k + 1) % n]
    d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-12)          # parabola through the peak
    e = int(exclude_deg * n / 360)
    idx = (np.arange(n) - k) % n
    second = float(c[(idx > e) & (idx < n - e)].max())
    angle = ((k + d) * 360.0 / n + 180) % 360 - 180
    return Peak(float(angle), float(y1), second)


def similarity(cx: float, cy: float, angle_deg: float, scale: float, to: tuple[float, float]) -> np.ndarray:
    """2x3: rotate by angle_deg (image coordinates) and scale about (cx, cy), moved to `to`."""
    a = math.radians(angle_deg)
    M = np.array([[scale * math.cos(a), -scale * math.sin(a), 0.0],
                  [scale * math.sin(a), scale * math.cos(a), 0.0]])
    M[:, 2] = np.array(to) - M[:, :2] @ np.array([cx, cy])
    return M


@dataclass
class PolarTemplate:
    name: str
    core: Core
    coin_r: float        # coin radius in the template image, from the core (core_frac)
    sig: Signature


@dataclass
class PolarSide:
    peak: Peak
    M: np.ndarray        # 2x3, template image (as passed in) -> frame region


class PolarMatcher:
    """Pose of the coin in a frame from the gold core + polar correlation (see module doc).
    Templates are BGR + coin mask (255 inside), any size."""

    def __init__(self, pcfg: dict, templates: dict[str, tuple[np.ndarray, np.ndarray]]):
        self.cfg = pcfg
        self.clip = int(pcfg["clip_level"])
        self.templates: dict[str, PolarTemplate] = {}
        self.core_frac: float | None = None      # core radius / coin radius, from the first template
        for name, (img, mask) in templates.items():
            bg = img.copy()
            bg[mask < 128] = (60, 50, 60)          # neutral grey, like the tray (not yellow)
            core = find_core(bg, self.clip, work=1)
            if core is None:
                raise SystemExit(f"[polar] no gold core found in the {name} template")
            if self.core_frac is None:
                self.core_frac = core.r / math.sqrt(np.count_nonzero(mask > 127) / math.pi)
            coin_r = core.r / self.core_frac
            self.templates[name] = PolarTemplate(name, core, coin_r, Signature(bg, core.cx, core.cy, coin_r, pcfg))
            print(f"[polar] {name}: core r={core.r:.1f} px at ({core.cx:.1f}, {core.cy:.1f}), "
                  f"core/coin {core.r / coin_r:.3f}")

    def find(self, region: np.ndarray, core_r_range: tuple[float, float]) -> Core | None:
        return find_core(region, self.clip, float(self.cfg.get("detect_scale", 0.5)), *core_r_range)

    def match(self, region: np.ndarray, core: Core) -> dict[str, PolarSide]:
        """Rotation against every template, given the core found in `region`."""
        coin_r = core.r / self.core_frac
        sig = Signature(region, core.cx, core.cy, coin_r, self.cfg)
        out = {}
        for name, t in self.templates.items():
            p = best_rotation(sig, t.sig)
            out[name] = PolarSide(p, similarity(t.core.cx, t.core.cy, p.angle, core.r / t.core.r,
                                                (core.cx, core.cy)))
        return out
