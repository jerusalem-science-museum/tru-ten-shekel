"""Drawing: x-ray compositing, scanline sweep, text panels and the debug view."""

from __future__ import annotations

import cv2
import numpy as np

from .matcher import Matcher, MatchResult, Template

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _warp(t: Template, M: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Template image and soft-edged alpha (HxWx1, 0..1) warped into the frame by M (front
    matching template -> frame; t.warp_scale maps t's pixels to that template's)."""
    if t.warp_scale != 1:
        M = M.copy()
        M[:, :2] *= t.warp_scale
    img = cv2.warpAffine(t.image, M, size, flags=cv2.INTER_LINEAR)
    mask = cv2.warpAffine(t.mask, M, size, flags=cv2.INTER_LINEAR)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)                 # soften the edge slightly
    return img, (mask.astype(np.float32) / 255.0)[:, :, None]


def _gray3(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)


def composite_xray(frame: np.ndarray, m: Matcher, M: np.ndarray, tint: dict) -> np.ndarray:
    """The x-ray picture of the coin, M = front matching template -> frame.

    Inside the coin (its outline, Matcher.outline): the real coin from the frame (its ring) with
    the modified coin's core (m.overlay) on top, mixed with the whole mirrored back
    (m.back_overlay) at weight m.back_weight, as if seen through the coin. Then the
    whole coin is inverted / tinted. Outside: the frame (grayscale, dimmed).

    Only the coin's bounding box is composited (a 5 MP Pi frame is ~10x the coin's area);
    the rest is just the converted frame."""
    rim = m.outline(M, frame)               # the coin's real outer edge
    gray = tint.get("grayscale", True)
    conv = _gray3 if gray else (lambda x: x)
    dim = float(tint.get("background_dim", 0.0)) if tint.get("enabled") else 0.0
    if radiograph_on(tint):
        out = np.zeros_like(frame)          # air: black
        _draw_traces(out, frame, rim, tint)
    else:
        out = conv(frame)
        if dim:
            out = (out.astype(np.float32) * (1.0 - dim)).astype(np.uint8)

    # The coin's bounding box in the frame, with a margin for the soft edge.
    (x0, y0), (x1, y1) = (np.floor([rim[0] - rim[2], rim[1] - rim[2]]).astype(int) - 4,
                          np.ceil([rim[0] + rim[2], rim[1] + rim[2]]).astype(int) + 4)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(frame.shape[1], x1), min(frame.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return out
    out[y0:y1, x0:x1] = _composite_box(frame[y0:y1, x0:x1], m, M, (x0, y0), tint, conv, dim,
                                       out[y0:y1, x0:x1], rim)
    return out


def radiograph_on(tint: dict) -> bool:
    return bool((tint.get("radiograph") or {}).get("enabled"))


def _draw_traces(out: np.ndarray, frame: np.ndarray, rim: tuple[float, float, float], tint: dict) -> None:
    """The metal lines around the coin (the tray's printed antenna), faint, drawn into `out`:
    tint.radiograph.traces. Only a square around the coin, which is all the antenna covers."""
    tc = tint["radiograph"].get("traces") or {}
    level = float(tc.get("level", 0))
    if level <= 0 or not tint.get("grayscale", True):
        return
    cx, cy, r = rim
    half = float(tc.get("size", 1.32)) * r
    x0, y0 = max(0, int(cx - half)), max(0, int(cy - half))
    x1, y1 = min(frame.shape[1], int(cx + half)), min(frame.shape[0], int(cy + half))
    if x1 <= x0 or y1 <= y0:
        return
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (0, 0), max(0.004 * r, 0.5))      # sensor noise
    # Top-hat: bright structure thinner than the kernel, so the plastic and broad glare drop out.
    k = max(3, int(float(tc.get("line_width_frac", 0.07)) * r)) | 1
    hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((k, k), np.uint8))
    yy, xx = np.ogrid[y0:y1, x0:x1]
    hat = hat.astype(np.float32)
    hat[(xx - cx) ** 2 + (yy - cy) ** 2 < (1.02 * r) ** 2] = 0      # the coin itself
    # Average along the lines (vertical beside the coin, horizontal above/below it) so the
    # metal's texture doesn't show as grain; not at the corners, where they turn.
    dx, dy = np.abs(xx - cx), np.abs(yy - cy)
    n = max(1, int(float(tc.get("smooth_frac", 0.1)) * r)) | 1
    side = np.clip((np.abs(dx - dy) / r - 0.15) / 0.15, 0, 1).astype(np.float32)
    along = np.where(dx > dy, cv2.blur(hat, (1, n)), cv2.blur(hat, (n, 1)))
    hat = hat * (1 - side) + along * side
    # Even out the lighting; the floor keeps bare plastic's noise from being amplified.
    local = np.sqrt(np.maximum(cv2.blur(hat * hat, (4 * k + 1, 4 * k + 1)), 0))  # rounding can dip below 0
    lines = hat / np.maximum(1.5 * local, float(tc.get("floor", 30)))
    lines = level * np.clip((lines - 0.3) / 0.7, 0, 1)              # drop the weak texture
    # Keep only long pieces that get well away from the coin. Drops dust, hole edges and the
    # coin's own rim where it peeks out (a core that isn't centred in its ring).
    pieces = cv2.dilate((lines > 0.03 * level).astype(np.uint8), np.ones((5, 5), np.uint8))  # bridges small breaks
    count, labels, stats, _ = cv2.connectedComponentsWithStats(pieces)
    far = np.zeros(count)
    np.maximum.at(far, labels.ravel(), np.hypot(xx - cx, yy - cy).ravel())
    keep = (stats[:, 2:4].max(1) > float(tc.get("min_length_frac", 0.18)) * r) & (far > 1.15 * r)
    keep[0] = False
    lines *= keep[labels]
    edge = np.minimum(half - np.abs(xx - cx), half - np.abs(yy - cy))
    lines *= np.clip(edge / (0.05 * r), 0, 1)                       # no hard square border
    if tint.get("enabled"):
        out[y0:y1, x0:x1] = lines[:, :, None] / 255.0 * np.float32(tint["color_bgr"])
    else:
        out[y0:y1, x0:x1] = lines[:, :, None]


def _radiograph(background, coin_alpha, xray, core_alpha, back, back_alpha, m: Matcher, rc: dict):
    """The coin as a radiograph (grayscale, float, HxW), see tint.radiograph in config.yaml."""
    inside = (coin_alpha > 0.5).astype(np.float32)
    coin_r = max(float(np.sqrt(coin_alpha.sum() / np.pi)), 1.0)
    # Relief of both faces: the inverted photos mixed (back at back_weight), high-passed.
    # Where the overlay isn't just the channel (core / whole coin) its photo is part of the front.
    front = background if m.overlay_is_channel else background * (1.0 - core_alpha) + xray * core_alpha
    mixed = 255.0 - front
    if back is not None:
        a = m.back_weight * back_alpha
        mixed = mixed * (1.0 - a) + (255.0 - back) * a
    s = float(rc.get("detail_sigma_frac", 0.04)) * coin_r
    # blurred inside the coin only, so the black outside doesn't darken its edge
    low = cv2.GaussianBlur(mixed * inside, (0, 0), s) / np.maximum(cv2.GaussianBlur(inside, (0, 0), s), 1e-3)
    coin = float(rc.get("base", 175)) + float(rc.get("detail", 1.3)) * (mixed - low)
    # The raised rim: more metal along the edge.
    dist = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5)
    coin += float(rc.get("rim", 30)) * np.clip(1.0 - dist / (float(rc.get("rim_width_frac", 0.05)) * coin_r), 0, 1)
    if m.overlay_is_channel and core_alpha.max() > 0:
        # The electronics sit INSIDE the coin: the surface relief (already in `coin`) carries
        # on over them, the pocket holding them is a little darker (less metal), and the
        # components show as their fine structure only: the drilled photo NOT inverted and
        # high-passed, so shiny metal parts (leads, wire, solder) are bright and the photo's
        # overall darkness and the torn walls' shading drop out.
        soft = float(rc.get("pocket_feather_frac", 0.03)) * coin_r
        pocket = cv2.GaussianBlur(core_alpha, (0, 0), soft) if soft > 0 else core_alpha
        cs = float(rc.get("components_sigma_frac", 0.02)) * coin_r
        wsum = np.maximum(cv2.GaussianBlur(core_alpha, (0, 0), cs), 1e-3)
        local = cv2.GaussianBlur(xray * core_alpha, (0, 0), cs) / wsum
        # only well inside the pocket: its border is the drilled cut's torn wall, which a
        # sealed-in part wouldn't have
        e = float(rc.get("components_inset_frac", 0.03)) * coin_r
        inner = core_alpha
        if e > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(e) + 1, 2 * int(e) + 1))
            inner = cv2.GaussianBlur(cv2.erode(core_alpha, k), (0, 0), e / 2)
        parts = float(rc.get("components", 2.0)) * (xray - local) * inner
        coin = coin - float(rc.get("pocket", 60)) * pocket + parts
    return coin


def _composite_box(frame: np.ndarray, m: Matcher, M: np.ndarray, origin: tuple[int, int],
                   tint: dict, conv, dim: float, behind: np.ndarray,
                   rim: tuple[float, float, float]) -> np.ndarray:
    """composite_xray inside a box of the frame whose top-left corner is `origin`.
    `behind` is what a radiograph shows outside the coin (air + traces).
    Grayscale (the default) is computed on one channel: a third of the work."""
    M = M.copy()
    M[:, 2] -= origin
    h, w = frame.shape[:2]
    gray = tint.get("grayscale", True)
    if gray:  # single channel, alphas HxW
        def chan(img):
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

        def warp(t):
            img, a = _warp(t, M, (w, h))
            return img, a[:, :, 0]
    else:
        def chan(img):
            return img.astype(np.float32)

        def warp(t):
            return _warp(t, M, (w, h))

    background = chan(frame)
    # The coin: a soft-edged disk at its outline.
    yy, xx = np.ogrid[:h, :w]
    d = np.hypot(xx - (rim[0] - origin[0]), yy - (rim[1] - origin[1]))
    coin_alpha = np.clip((rim[2] - d) / 3 + 0.5, 0, 1).astype(np.float32)
    if not gray:
        coin_alpha = coin_alpha[:, :, None]

    if gray and radiograph_on(tint):
        xray, core_alpha = warp(m.overlay)
        back = back_alpha = None
        if m.back_overlay is not None and m.back_weight:
            back, back_alpha = warp(m.back_overlay)
            back = chan(back)
        coin = _radiograph(background, coin_alpha, chan(xray), core_alpha, back, back_alpha, m, tint["radiograph"])
        if tint.get("enabled"):
            coin = (coin / 255.0)[:, :, None] * np.float32(tint["color_bgr"])[None, None, :]
            coin_alpha = coin_alpha[:, :, None]
        else:
            behind = behind[:, :, 0]
        out = np.clip(coin * coin_alpha + behind * (1.0 - coin_alpha), 0, 255).astype(np.uint8)
        return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR) if out.ndim == 2 else out

    # Front layer: real coin (ring) + x-ray core.
    xray, core_alpha = warp(m.overlay)
    coin = background * (1.0 - core_alpha) + chan(xray) * core_alpha

    # Mirrored back, mixed over the whole coin.
    if m.back_overlay is not None and m.back_weight:
        back, back_alpha = warp(m.back_overlay)
        a = m.back_weight * back_alpha
        coin = coin * (1.0 - a) + chan(back) * a

    if tint.get("invert"):
        coin = 255.0 - coin                                    # negative, like a radiograph (whole coin)

    if tint.get("enabled"):  # colour: from here on 3 channels
        g = coin if gray else cv2.cvtColor(np.clip(coin, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        coin = (g / 255.0)[:, :, None] * np.float32(tint["color_bgr"])[None, None, :]
        if gray:
            background, coin_alpha = background[:, :, None], coin_alpha[:, :, None]

    background *= 1.0 - dim

    out = np.clip(coin * coin_alpha + background * (1.0 - coin_alpha), 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR) if out.ndim == 2 else out


def sweep(raw: np.ndarray, xray: np.ndarray, progress: float, cfg: dict) -> np.ndarray:
    """Top-to-bottom scanline revealing `xray` over `raw`. progress in [0, 1]."""
    h = raw.shape[0]
    y = int(np.clip(progress, 0, 1) * h)
    out = raw.copy()
    out[:y] = xray[:y]

    color = np.float32(cfg["line_color_bgr"])
    glow = int(cfg["glow"])
    y0, y1 = max(0, y - glow), min(h, y + glow)
    if y1 > y0:
        dist = np.abs(np.arange(y0, y1) - y).astype(np.float32)
        a = (1.0 - dist / max(glow, 1))[:, None, None] ** 2 * 0.6
        band = out[y0:y1].astype(np.float32)
        out[y0:y1] = np.clip(band * (1 - a) + color * a, 0, 255).astype(np.uint8)
    cv2.line(out, (0, y), (out.shape[1], y), tuple(int(c) for c in color), int(cfg["line_thickness"]))
    return out


def text_panel(img: np.ndarray, lines: list[str], where: str = "bottom", scale: float | None = None) -> np.ndarray:
    """Draw centred text lines on a semi-transparent dark band."""
    out = img.copy()
    h, w = out.shape[:2]
    scale = scale or h / 900
    thick = max(1, int(round(scale * 2)))
    line_h = int(45 * scale)
    pad = int(25 * scale)
    band_h = pad * 2 + line_h * len(lines)
    top = h - band_h if where == "bottom" else 0

    overlay = out.copy()
    cv2.rectangle(overlay, (0, top), (w, top + band_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, out, 0.4, 0, out)

    for i, line in enumerate(lines):
        (tw, th), _ = cv2.getTextSize(line, FONT, scale, thick)
        org = ((w - tw) // 2, top + pad + line_h * i + th + (line_h - th) // 2)
        cv2.putText(out, line, org, FONT, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return out


def legend(img: np.ndarray, entries: list[tuple[str, str]]) -> np.ndarray:
    """Key legend (key, description) in a semi-transparent box at the top-right corner."""
    out = img.copy()
    scale, thick, line_h, pad, gap = 0.6, 1, 26, 12, 16

    def text_w(s: str) -> int:
        return cv2.getTextSize(s, FONT, scale, thick)[0][0]

    key_w = max(text_w(k) for k, _ in entries)
    width = key_w + gap + max(text_w(d) for _, d in entries) + 2 * pad
    height = line_h * len(entries) + 2 * pad
    x0, y0 = out.shape[1] - width - 10, 10

    overlay = out.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + width, y0 + height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, out, 0.4, 0, out)
    for i, (key, desc) in enumerate(entries):
        y = y0 + pad + line_h * i + 18
        cv2.putText(out, key, (x0 + pad, y), FONT, scale, (0, 255, 255), thick, cv2.LINE_AA)
        cv2.putText(out, desc, (x0 + pad + key_w + gap, y), FONT, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return out


def corner_label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.putText(out, text, (15, 35), FONT, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, text, (15, 35), FONT, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    return out


def fit(img: np.ndarray, screen: tuple[int, int] | None, upscale: bool = False) -> np.ndarray:
    """Scale down (and up only with upscale) to fit inside screen (w, h), keeping the aspect
    ratio. So the per-frame drawing works on screen-sized images, not the Pi camera's 5 MP frames."""
    if not screen:
        return img
    s = min(screen[0] / img.shape[1], screen[1] / img.shape[0])
    if s == 1 or (s > 1 and not upscale):
        return img
    return cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def letterbox(img: np.ndarray, screen: tuple[int, int] | None) -> np.ndarray:
    """Pad with black bars to the screen's aspect ratio (nothing is cropped), centred."""
    if not screen:
        return img
    h, w = img.shape[:2]
    target_w = max(w, round(h * screen[0] / screen[1]))
    target_h = max(h, round(w * screen[1] / screen[0]))
    if (target_w, target_h) == (w, h):
        return img
    left, top = (target_w - w) // 2, (target_h - h) // 2
    return cv2.copyMakeBorder(img, top, target_h - h - top, left, target_w - w - left,
                              cv2.BORDER_CONSTANT, value=(0, 0, 0))


def draw_crop(img: np.ndarray, crop: tuple[int, int, int, int] | None) -> np.ndarray:
    """Debug: outline the region the matcher searches (the profile's crop), in place."""
    if crop is not None:
        x0, y0, x1, y1 = crop
        thick = max(2, img.shape[0] // 400)
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (255, 200, 0), thick, cv2.LINE_AA)
        cv2.putText(img, "crop", (x0 + 8, y0 + 12 * thick), FONT, thick * 0.4, (255, 200, 0), thick, cv2.LINE_AA)
    return img


def debug_view(frame: np.ndarray, result: MatchResult, templates: dict[str, Template]) -> np.ndarray:
    """Captured frame with the matched region, each side's detected coin outline, inlier
    points (SIFT) or the gold core (polar), and scores."""
    out = draw_crop(frame.copy(), result.crop)
    colors = {"front": (0, 255, 0), "back": (0, 0, 255)}
    k = max(1.0, out.shape[0] / 1080)  # sizes made for 1080p; larger frames get shrunk for display

    for name, score in result.scores.items():
        color = colors.get(name, (255, 255, 0))
        if score.skipped:
            continue
        if score.inlier_pts is not None:
            for x, y in score.inlier_pts.astype(int):
                cv2.circle(out, (int(x), int(y)), round(4 * k), color, -1)
        if score.M is not None:
            t = templates[name]
            h, w = t.image.shape[:2]
            # Coin outline + an "up" tick so the detected rotation is visible.
            ang = np.linspace(0, 2 * np.pi, 72)
            r = min(w, h) / 2
            circle = np.stack([w / 2 + r * np.cos(ang), h / 2 + r * np.sin(ang)], 1)
            up = np.float32([[w / 2, h / 2], [w / 2, h / 2 - r]])
            pts = cv2.transform(circle[None].astype(np.float32), score.M)[0].astype(np.int32)
            upt = cv2.transform(up[None], score.M)[0].astype(np.int32)
            thick = round((3 if name == result.side else 1) * k)
            cv2.polylines(out, [pts], True, color, thick, cv2.LINE_AA)
            cv2.arrowedLine(out, tuple(upt[0]), tuple(upt[1]), color, thick, cv2.LINE_AA, tipLength=0.08)

    if result.core is not None:  # polar: the gold core it found
        cx, cy, r = result.core
        cv2.circle(out, (round(cx), round(cy)), round(r), (0, 200, 255), round(2 * k), cv2.LINE_AA)

    lines = [f"DEBUG  side: {result.side}"]
    if result.note:
        lines.append(result.note)
    if result.side:
        lines.append(f"angle: {result.angle_deg:.1f} deg   scale: {result.scale:.3f}")
    for name, s in result.scores.items():
        if s.skipped:
            lines.append(f"{name}: skipped (front matched)")
        elif s.score is not None:
            lines.append(f"{name}: score {s.score:.3f}  next angle {s.second:.3f}")
        else:
            ratio = s.inliers / s.good_matches if s.good_matches else 0
            lines.append(f"{name}: inliers {s.inliers} / good {s.good_matches} ({ratio:.0%})")

    for i, line in enumerate(lines):
        org = (round(15 * k), round((35 + 32 * i) * k))
        cv2.putText(out, line, org, FONT, 0.8 * k, (0, 0, 0), round(4 * k), cv2.LINE_AA)
        cv2.putText(out, line, org, FONT, 0.8 * k, (255, 255, 255), round(2 * k), cv2.LINE_AA)
    return out
