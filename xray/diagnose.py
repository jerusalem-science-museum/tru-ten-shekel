"""Matching diagnostics: `python main.py --diagnose [frame.png ...]`.

Writes images to debug/ and prints statistics that explain WHY matching works or
not:
  - keypoints per template, split into outer ring / inner core
  - a breakdown of every template keypoint under the final transform:
      inlier     matched correctly
      ambiguous  the correct point WAS the best or 2nd-best candidate, but the ratio
                 test threw it away because another spot looked almost the same
                 (repetitive patterns: the stripes, the rim lettering)
      wrong      the correct point wasn't among the 2 best candidates (the spot looks
                 different: another coin variant, wear, the hole, lighting/reflections)
  - for each saved frame: the normal runtime match, its debug view and the x-ray.

With matching.method polar (the default), the SIFT statistics are replaced by a self-test:
each frame is rotated by known angles, with and without synthetic glare (blown-out streaks
and hot spots), and the detected angle must follow by exactly that much.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from . import render
from .matcher import FeatureMatch, Matcher, Template

RING_FRAC = 0.72   # approx. inner/outer radius ratio of the bimetallic 10 NIS coin


def region_of(pt, size) -> str:
    h, w = size
    r = math.hypot(pt[0] - (w - 1) / 2, pt[1] - (h - 1) / 2) / (min(w, h) / 2)
    return "ring" if r > RING_FRAC else "core"


def breakdown(m: Matcher, t: Template, kp, des, M: np.ndarray, thr: float) -> dict[str, dict[str, int]]:
    """Classify every template keypoint by what happened to it, given the true transform M."""
    out = {r: {"inlier": 0, "ambiguous": 0, "wrong": 0} for r in ("ring", "core")}
    if t.descriptors is None or des is None:
        return out
    ratio = m.cfg["ratio_test"]
    pts = np.float32([k.pt for k in kp])
    for pair in m.bf.knnMatch(t.descriptors, des, k=2):
        if len(pair) < 2:
            continue
        src = t.keypoints[pair[0].queryIdx].pt
        expect = M @ np.float64([src[0], src[1], 1])
        hit = [np.hypot(*(pts[p.trainIdx] - expect)) < thr for p in pair]
        passed = pair[0].distance < ratio * pair[1].distance
        if passed and hit[0]:
            kind = "inlier"
        elif hit[0] or hit[1]:
            kind = "ambiguous"
        else:
            kind = "wrong"
        out[region_of(src, t.image.shape[:2])][kind] += 1
    return out


def print_breakdown(title: str, b: dict[str, dict[str, int]]) -> None:
    print(f"  {title}")
    for region, d in b.items():
        n = sum(d.values()) or 1
        print(f"    {region:4s}: " + "  ".join(f"{k} {v:4d} ({v / n:4.0%})" for k, v in d.items()))


def draw_inliers(t: Template, img: np.ndarray, kp, fm: FeatureMatch) -> np.ndarray:
    inl = [g for g, ok in zip(fm.good, fm.inlier_mask) if ok] if fm.inlier_mask is not None else []
    out = cv2.drawMatches(t.image, t.keypoints, img, kp, fm.good, None,
                          matchColor=(0, 0, 255), singlePointColor=(80, 80, 80),
                          flags=cv2.DrawMatchesFlags_DEFAULT)
    return cv2.drawMatches(t.image, t.keypoints, img, kp, inl, out,
                           matchColor=(0, 255, 0),
                           flags=cv2.DrawMatchesFlags_DRAW_OVER_OUTIMG | cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)


def label(img: np.ndarray, text: str) -> np.ndarray:
    return render.corner_label(img, text)


def diagnose_templates(m: Matcher) -> None:
    ref = m.front
    print("\n== Templates ==")
    for t in (ref, m.templates["back"]):
        regions = [region_of(k.pt, t.image.shape[:2]) for k in t.keypoints]
        print(f"  {t.name:6s} {t.image.shape[1]}x{t.image.shape[0]}: {len(t.keypoints)} keypoints "
              f"(ring {regions.count('ring')}, core {regions.count('core')})")

    if not m.has_reference:
        print("\nNo reference.png yet: capture one with  python main.py --capture-template (key 3)")
        return
    back = m.templates["back"]
    fm = m.match_features(ref, back.keypoints, back.descriptors, m.cfg["ransac_threshold"])
    print(f"\n  baseline, reference vs back (unrelated images): {fm.inliers} inliers / {len(fm.good)} good")


def diagnose_frame(m: Matcher, cfg: dict, path: str, out: Path) -> None:
    frame = cv2.imread(path)
    if frame is None:
        print(f"\nCould not read {path}")
        return
    stem = Path(path).stem
    print(f"\n== Frame {path} ==")
    res = m.match(frame)
    print(f"  {res.summary()}")
    cv2.imwrite(str(out / f"{stem}_debug.png"), render.debug_view(frame, res, m.templates))

    print(f"  matched region: {'whole frame' if res.crop is None else 'crop %s' % (res.crop,)}")
    f = m.detect(frame)  # the same (cropped, downscaled) region the runtime matches
    for name, t in m.templates.items():
        fm = m.match_features(t, f.kp, f.des, m.cfg["ransac_threshold"])
        cv2.imwrite(str(out / f"{stem}_matches_{name}.png"),
                    label(draw_inliers(t, f.image, f.kp, fm), f"{name}: {fm.inliers} inliers / {len(fm.good)} good"))
        sc = res.scores[name]
        if sc.M is not None:
            print_breakdown(f"{name}: what happened to each template keypoint:",
                            breakdown(m, t, f.kp, f.des, f.from_frame(sc.M), m.cfg["ransac_threshold"]))
    if res.side == "front" and m.overlay is not None:
        cv2.imwrite(str(out / f"{stem}_xray.png"),
                    render.composite_xray(frame, m, res.M, cfg["tint"]))


TEST_ANGLES = (-170, -95, -33, 12, 61, 140)


def add_glare(img: np.ndarray, cx: float, cy: float, r: float, seed: int) -> np.ndarray:
    """Synthetic glare over the coin: three blown-out streaks and two hot spots, soft-edged."""
    rng = np.random.default_rng(seed)
    layer = np.zeros(img.shape[:2], np.float32)
    for _ in range(3):
        a, o = rng.uniform(0, np.pi), rng.uniform(-0.6, 0.6) * r
        p = np.array([cx, cy]) + o * np.array([-math.sin(a), math.cos(a)])
        d = r * np.array([math.cos(a), math.sin(a)])
        cv2.line(layer, tuple((p - d).astype(int)), tuple((p + d).astype(int)), 1.0,
                 max(1, int(rng.uniform(0.04, 0.12) * r)))
    for _ in range(2):
        q = (np.array([cx, cy]) + rng.uniform(-0.6, 0.6, 2) * r).astype(int)
        cv2.circle(layer, tuple(q), int(rng.uniform(0.1, 0.25) * r), 1.0, -1)
    layer = cv2.GaussianBlur(layer, (0, 0), 0.03 * r)
    return np.clip(img.astype(np.float32) + 330 * layer[:, :, None], 0, 255).astype(np.uint8)


def diagnose_frame_polar(m: Matcher, cfg: dict, path: str, out: Path) -> list[float]:
    """Runtime match + debug view + x-ray, then the rotation/glare self-test. Returns the
    angle errors (degrees; inf = not found or wrong side)."""
    frame = cv2.imread(path)
    if frame is None:
        print(f"\nCould not read {path}")
        return []
    stem = Path(path).stem
    print(f"\n== Frame {path} ==")
    res = m.match(frame)
    print(f"  {res.summary()}")
    cv2.imwrite(str(out / f"{stem}_debug.png"), render.debug_view(frame, res, m.templates))
    if res.side == "front" and m.overlay is not None:
        cv2.imwrite(str(out / f"{stem}_xray.png"), render.composite_xray(frame, m, res.M, cfg["tint"]))
    if res.side is None or res.core is None:
        return []

    base, side = res.angle_deg, res.side
    cx, cy, rc = res.core
    r = rc / m.polar.core_frac
    h, w = frame.shape[:2]
    errs = []
    print(f"  self-test: the frame rotated about the coin, the angle must follow ({side} side)")
    for glare in (False, True):
        row = []
        for a in TEST_ANGLES:
            R = cv2.getRotationMatrix2D((cx, cy), -a, 1.0)       # +a in image coordinates
            test = cv2.warpAffine(frame, R, (w, h), borderMode=cv2.BORDER_REFLECT)
            if glare:
                test = add_glare(test, cx, cy, r, seed=a + 1000)
            t = m.match(test)
            if glare and a == TEST_ANGLES[4]:
                cv2.imwrite(str(out / f"{stem}_glare_test.png"), render.debug_view(test, t, m.templates))
            if t.side != side:
                errs.append(math.inf)
                row.append(f"{a:+d}: {t.side or 'none'}")
                continue
            e = (t.angle_deg - (base + a) + 180) % 360 - 180
            errs.append(abs(e))
            row.append(f"{a:+d}: {e:+.1f}")
        print(f"    {'with glare' if glare else 'clean     '}  " + "  ".join(row))
    return errs


def run(cfg: dict, frames: list[str]) -> None:
    out = Path(cfg["debug_dir"])
    out.mkdir(parents=True, exist_ok=True)
    m = Matcher(cfg, require_overlay=False)
    if m.method == "polar":
        errs = []
        for f in frames:
            errs += diagnose_frame_polar(m, cfg, f, out)
        if errs:
            e = np.array(errs)
            print(f"\nSelf-test: {len(e)} rotated frames, worst error {e.max():.1f} deg, "
                  f"{int((e > 2).sum())} over 2 deg or not found")
        print(f"\nImages written to {out.resolve()}  (matching.method: sift for the SIFT statistics)")
        return
    diagnose_templates(m)
    for f in frames:
        diagnose_frame(m, cfg, f, out)
    print(f"\nImages written to {out.resolve()}")
