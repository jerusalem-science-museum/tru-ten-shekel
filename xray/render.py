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

    Inside the coin (the reference's coin mask): the real coin from the frame (its ring) with
    the modified coin's core (m.overlay) on top, mixed with the whole mirrored back
    (m.back_overlay) at weight m.back_weight, as if seen through the coin. Then the
    whole coin is inverted / tinted. Outside: the frame (grayscale, dimmed).

    Only the coin's bounding box is composited (a 5 MP Pi frame is ~10x the coin's area);
    the rest is just the converted frame."""
    gray = tint.get("grayscale", True)
    conv = _gray3 if gray else (lambda x: x)
    dim = float(tint.get("background_dim", 0.0)) if tint.get("enabled") else 0.0
    out = conv(frame)
    if dim:
        out = (out.astype(np.float32) * (1.0 - dim)).astype(np.uint8)

    # The coin's bounding box in the frame, with a margin for the soft edge.
    h0, w0 = m.coin.image.shape[:2]
    A = M.copy()
    A[:, :2] *= m.coin.warp_scale
    corners = cv2.transform(np.float32([[[0, 0], [w0, 0], [0, h0], [w0, h0]]]), A)[0]
    x0, y0 = np.floor(corners.min(0)).astype(int) - 4
    x1, y1 = np.ceil(corners.max(0)).astype(int) + 4
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(frame.shape[1], x1), min(frame.shape[0], y1)
    if x1 <= x0 or y1 <= y0:
        return out
    out[y0:y1, x0:x1] = _composite_box(frame[y0:y1, x0:x1], m, M, (x0, y0), tint, conv, dim)
    return out


def _composite_box(frame: np.ndarray, m: Matcher, M: np.ndarray, origin: tuple[int, int],
                   tint: dict, conv, dim: float) -> np.ndarray:
    """composite_xray inside a box of the frame whose top-left corner is `origin`.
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
    _, coin_alpha = warp(m.coin)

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
