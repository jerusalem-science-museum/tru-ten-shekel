"""One-off straightening of the coin photos: `python main.py --align`.

The 10 NIS coin has parallel straight stripes on the left of the core, on both faces.
Each template photo is rotated so its stripes are exactly vertical and on the left,
which puts all three into one shared "straight" frame, the size of the reference
template and centred on the coin:

  reference.png -> reference_aligned.png   the match target
  xray.png      -> xray_aligned.png        the overlay, scaled and moved so its gold core (found
                                           by colour) lands on the reference's: only the core is
                                           overlaid, and the crop circle can be a few % off
  back.png      -> back_aligned.png        straightened, then mirrored left-right (as seen
                                           through the coin from the front): stripes on the right
  (xray_aligned) -> xray_channel.png       white = the drilled channel: the part of the core that
                                           isn't gold (overlay.channel; the overlay shows only it)

So the reference_aligned -> frame transform applies to the other two as-is, and nothing
is aligned at runtime. Re-run after recapturing any of the three photos.

Stripe angle: every whole-degree rotation is tried, scoring how sharply the columns of
the left half of the core show vertical edges (the stripes line up with the columns only
when they are vertical); then the best one is refined in 0.1 degree steps. Only the left
half is scored, so the 180-degree flip (stripes on the right) loses. The back is scored
in the ring (`back_stripe_radius`): its core has a palm tree whose trunk and baskets beat
the few core stripes (that put back_aligned 12.5 deg off). Per-image manual angles in
`xray_alignment.manual_deg` override the detection (for the back: before mirroring).
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from .matcher import load_image


def coin_circle(mask: np.ndarray) -> tuple[float, float, float]:
    """Centre and radius of the coin from its mask (centroid, radius from the area)."""
    ys, xs = np.nonzero(mask)
    return xs.mean(), ys.mean(), math.sqrt(len(xs) / math.pi)


def rotation(cx: float, cy: float, angle: float, scale: float, out_size: tuple[int, int]) -> np.ndarray:
    """2x3: rotate `angle` degrees counter-clockwise (on screen) and scale about (cx, cy),
    then move that point to the centre of an out_size (w, h) image."""
    M = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    M[:, 2] += [(out_size[0] - 1) / 2 - cx, (out_size[1] - 1) / 2 - cy]
    return M


class StripeScorer:
    """Stripe energy of one coin photo after a rotation: for the left and right halves of
    the stripe annulus, the variance across columns of the mean horizontal edge strength.
    Straight vertical stripes give sharp column peaks, so a high variance."""

    def __init__(self, img: np.ndarray, mask: np.ndarray, radius: tuple[float, float]):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        self.gray = cv2.GaussianBlur(g, (0, 0), 1.0)
        self.cx, self.cy, self.r = coin_circle(mask)
        h, w = mask.shape
        yy, xx = np.mgrid[:h, :w]
        rr = np.hypot(xx - self.cx, yy - self.cy) / self.r
        ring = (rr > radius[0]) & (rr < radius[1])
        dx = (xx - self.cx) / self.r
        self.halves = {"left": ring & (dx < -0.1), "right": ring & (dx > 0.1)}  # skip the centre line

    def energy(self, angle: float) -> dict[str, float]:
        h, w = self.gray.shape
        M = cv2.getRotationMatrix2D((self.cx, self.cy), angle, 1)
        gx = np.abs(cv2.Sobel(cv2.warpAffine(self.gray, M, (w, h)), cv2.CV_32F, 1, 0))
        out = {}
        for side, m in self.halves.items():
            n = m.sum(0)
            col = (gx * m).sum(0) / np.maximum(n, 1)
            out[side] = float(col[n > 15].var())
        return out

    def find_angle(self) -> tuple[float, float]:
        """Counter-clockwise rotation (degrees, -180..180) that makes the stripes vertical
        and on the left, plus the left/right stripe energy ratio there (>1 = on the left)."""
        coarse = max(range(360), key=lambda a: self.energy(a)["left"])
        best = max(np.arange(coarse - 1, coarse + 1.01, 0.1), key=lambda a: self.energy(a)["left"])
        e = self.energy(best)
        return (best + 180) % 360 - 180, e["left"] / max(e["right"], 1e-9)


def straighten(img: np.ndarray, mask: np.ndarray, angle: float, out_size: tuple[int, int],
               out_r: float, mirror: bool = False) -> np.ndarray:
    """BGRA image of out_size: the coin rotated by `angle`, scaled to radius out_r,
    centred, alpha = coin mask. mirror flips it left-right afterwards."""
    cx, cy, r = coin_circle(mask)
    return warp(img, mask, rotation(cx, cy, angle, out_r / r, out_size), out_size, mirror)


def warp(img: np.ndarray, mask: np.ndarray, M: np.ndarray, out_size: tuple[int, int],
         mirror: bool = False) -> np.ndarray:
    out = np.dstack([cv2.warpAffine(img, M, out_size, flags=cv2.INTER_LINEAR),
                     cv2.warpAffine(mask, M, out_size, flags=cv2.INTER_LINEAR)])
    return cv2.flip(out, 1) if mirror else out


def gold_core(img: np.ndarray, mask: np.ndarray, clip_level: int):
    """The gold core (polar.Core: cx, cy, r) of a template photo, found by colour as the
    polar matcher does, or None. Also None if it isn't about the real 10 NIS core/coin
    ratio (0.71): then the colours don't separate (e.g. the webcam's warm white balance)."""
    from .polar import find_core
    bgr = img.copy()
    bgr[mask < 128] = (60, 50, 60)   # the same neutral background the matcher uses
    r = coin_circle(mask)[2]
    core = find_core(bgr, clip_level, work=1.0, min_r=0.5 * r, max_r=0.95 * r)
    return core if core is not None and 0.62 < core.r / r < 0.8 else None


def channel_mask(xray: np.ndarray, core, ccfg: dict) -> np.ndarray:
    """The drilled channel in xray_aligned (BGRA) as a 0/255 mask: inside the gold `core`
    (the reference's, which --align fitted xray's core onto), the pixels least like the gold,
    by darkness plus colour distance (Lab a/b) from the core's median. Blurred, the top
    `percentile` kept, things thinner than `min_width_frac` (stripes, lettering) opened
    away, the largest region kept, closed and widened by `margin_frac` (of the core radius)."""
    h, w = xray.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    inside = np.hypot(xx - core.cx, yy - core.cy) < 0.97 * core.r   # off the core's edge bevel
    lab = cv2.cvtColor(cv2.GaussianBlur(xray[:, :, :3], (0, 0), 2), cv2.COLOR_BGR2Lab).astype(np.float32)
    med = np.median(lab[inside], 0)
    colour = np.hypot(lab[:, :, 1] - med[1], lab[:, :, 2] - med[2])
    dark = np.clip(med[0] - lab[:, :, 0], 0, None)
    score = (colour / max(np.percentile(colour[inside], 99), 1e-6)
             + dark / max(np.percentile(dark[inside], 99), 1e-6))
    score = cv2.GaussianBlur(score, (0, 0), 0.017 * core.r)
    cand = ((score > np.percentile(score[inside], ccfg["percentile"])) & inside).astype(np.uint8)

    def disk(frac: float) -> np.ndarray:
        n = max(3, int(frac * core.r) | 1)
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))

    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, disk(ccfg["min_width_frac"]))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand)
    if n < 2:
        return np.zeros((h, w), np.uint8)
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = cv2.morphologyEx((labels == i).astype(np.uint8), cv2.MORPH_CLOSE, disk(1.25 * ccfg["min_width_frac"]))
    out = cv2.dilate(out, disk(2 * ccfg["margin_frac"]))
    return out * 255


def straighten_by_core(img: np.ndarray, mask: np.ndarray, angle: float, out_size: tuple[int, int],
                       core, target, mirror: bool = False) -> np.ndarray:
    """Like straighten, but the photo's gold core is scaled and moved onto `target` (the
    reference's core in the aligned frame). Only the core is overlaid, so this lines the
    overlay up with what is matched, whatever the crop circle around the coin was. mirror:
    flipped left-right afterwards, with the core still landing on `target`."""
    tx = (out_size[0] - 1) - target.cx if mirror else target.cx   # where it must be before the flip
    s = target.r / core.r
    M = cv2.getRotationMatrix2D((core.cx, core.cy), angle, s)
    M[:, 2] += [tx - core.cx, target.cy - core.cy]
    return warp(img, mask, M, out_size, mirror)


def with_guides(bgra: np.ndarray, n: int = 9) -> np.ndarray:
    """Coin on black with thin vertical guide lines, to judge whether the stripes are straight."""
    img = (bgra[:, :, :3].astype(np.float32) * (bgra[:, :, 3:] / 255.0)).astype(np.uint8)
    h, w = img.shape[:2]
    for i in range(1, n + 1):
        x = round(i * w / (n + 1))
        cv2.line(img, (x, 0), (x, h - 1), (0, 255, 0), 1)
    return img


def preview(ref: np.ndarray, xray: np.ndarray, back: np.ndarray, channel: np.ndarray | None = None) -> np.ndarray:
    """reference | xray (channel outlined in red) | back (mirrored), all with guide lines |
    reference/xray 50-50 blend."""
    from .render import corner_label
    blend = cv2.addWeighted(ref[:, :, :3], 0.5, xray[:, :, :3], 0.5, 0)
    xray_g = with_guides(xray)
    if channel is not None:
        cs, _ = cv2.findContours((channel > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(xray_g, cs, -1, (0, 0, 255), 2)
    return np.hstack([corner_label(with_guides(ref), "reference"), corner_label(xray_g, "xray"),
                      corner_label(with_guides(back), "back (mirrored)"), corner_label(blend, "ref/xray blend")])


def fit_core(results: dict, name: str, img: np.ndarray, mask: np.ndarray, angle: float,
             out_size: tuple[int, int], clip: int) -> np.ndarray:
    """xray_aligned / back_aligned with its gold core on the reference's (results["reference"]
    is already aligned): the crop circle can be a few % off, which showed as the back's dotted
    arc not following the front's core. Falls back to the crop circle (results[name]) if
    either core isn't found."""
    ref = results["reference"]
    target = gold_core(ref[:, :, :3], ref[:, :, 3], clip)
    core = gold_core(img, mask, clip)
    if target is None or core is None:
        print(f"[align]   WARNING: gold core not found, {name} sized by its crop circle instead")
        return results[name]
    crop_r, out_r = coin_circle(mask)[2], coin_circle(ref[:, :, 3])[2]
    print(f"[align]   {name} fitted by its gold core: core/crop circle {core.r / crop_r:.3f} "
          f"(reference {target.r / out_r:.3f}; a difference = the crop circle was off), "
          f"core scaled {target.r / core.r * crop_r / out_r:.3f}x vs. the crop-circle fit")
    return straighten_by_core(img, mask, angle, out_size, core, target, mirror=(name == "back"))


def run(cfg: dict) -> None:
    assets, acfg = cfg["assets"], cfg["xray_alignment"]
    max_dim = assets["template_max_dim"]
    sources = {"reference": assets["reference"], "xray": assets["front"], "back": assets["back"]}
    for name, path in sources.items():
        if not Path(path).exists():
            raise SystemExit(f"{path} missing. Capture it: python main.py --capture-template")

    # Output frame: the reference template's size as the Matcher loads it, coin centred.
    ref_img, ref_mask = load_image(sources["reference"], max_dim)
    out_size = (ref_img.shape[1], ref_img.shape[0])
    out_r = coin_circle(ref_mask)[2]

    manual = acfg.get("manual_deg") or {}
    clip = cfg["matching"].get("polar", {}).get("clip_level", 245)
    results = {}
    for name, path in sources.items():
        img, mask = load_image(path, max_dim)
        if manual.get(name) is not None:
            angle = float(manual[name])
            print(f"[align] {name}: rotate {angle:+.1f} deg (manual, xray_alignment.manual_deg)")
        else:
            band = acfg["back_stripe_radius"] if name == "back" else acfg["stripe_radius"]
            angle, ratio = StripeScorer(img, mask, band).find_angle()
            print(f"[align] {name}: stripes vertical after rotating {angle:+.1f} deg counter-clockwise "
                  f"(auto; stripe energy left/right {ratio:.1f}x)")
            if ratio < 1.3:
                print(f"[align]   WARNING: stripes not clearly on one side, check the preview "
                      f"and set xray_alignment.manual_deg.{name} if it is wrong")
        results[name] = straighten(img, mask, angle, out_size, out_r, mirror=(name == "back"))
        if name in ("xray", "back"):
            results[name] = fit_core(results, name, img, mask, angle, out_size, clip)

    for name, key in (("reference", "reference_aligned"), ("xray", "xray_aligned"), ("back", "back_aligned")):
        cv2.imwrite(assets[key], results[name])
        print(f"[align] wrote {assets[key]}")

    channel = None
    ccfg = cfg["overlay"].get("channel") or {}
    if ccfg.get("detect", True):
        ref = results["reference"]
        core = gold_core(ref[:, :, :3], ref[:, :, 3], clip)
        if core is None:
            print("[align] WARNING: gold core not found on reference_aligned, no xray_channel.png")
        else:
            channel = channel_mask(results["xray"], core, ccfg)
            cv2.imwrite(assets["xray_channel"], channel)
            print(f"[align] wrote {assets['xray_channel']} (drilled channel: "
                  f"{np.count_nonzero(channel) / (math.pi * core.r ** 2):.0%} of the core)")
    elif Path(assets["xray_channel"]).exists():
        print(f"[align] {assets['xray_channel']} kept as is (overlay.channel.detect: false)")
        channel = cv2.imread(assets["xray_channel"], cv2.IMREAD_GRAYSCALE)

    dbg = Path(cfg["debug_dir"])
    dbg.mkdir(parents=True, exist_ok=True)
    out = dbg / "aligned_preview.png"
    cv2.imwrite(str(out), preview(results["reference"], results["xray"], results["back"], channel))
    print(f"[align] check it: {out} (stripes parallel to the green lines, the \"10\" overlapping in the "
          f"blend, the red outline around the whole drilled channel)")
