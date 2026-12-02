"""The coin's real outer edge in the frame (`overlay.rim`), for drawing only.

Matching places everything by the gold core, so the outline it implies is off where the core
isn't centred in its ring or the reference's crop circle wasn't exact. Here whole circles near
that outline are scored by how consistently the picture goes from bright (silver) to dark
(tray) across them, all around the coin: a stretch where the bevel is as dark as the tray, or
glare, only lowers the score a little."""

from __future__ import annotations

import cv2
import numpy as np

ANGLES = 360


def find_rim(gray: np.ndarray, cx: float, cy: float, r: float, rc: dict) -> tuple[float, float, float] | None:
    """Circle (cx, cy, r) of the coin's edge near the given one, or None if it isn't clear.
    `gray`: single channel uint8."""
    shift, dr = float(rc.get("max_shift_frac", 0.03)) * r, float(rc.get("max_radius_frac", 0.03)) * r
    w = max(2, round(float(rc.get("edge_width_frac", 0.012)) * r))    # compared width on each side
    th = np.arange(ANGLES) * (2 * np.pi / ANGLES)
    r0 = int(r - dr - shift) - 2 * w
    rows = int(2 * (dr + shift)) + 4 * w + 4
    radii = r0 + np.arange(rows)
    polar = cv2.remap(gray, (cx + np.outer(radii, np.cos(th))).astype(np.float32),
                      (cy + np.outer(radii, np.sin(th))).astype(np.float32), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
    log = np.log(polar.astype(np.float32) + 8.0)        # ratios: the light is uneven around the coin
    c = np.vstack([np.zeros((1, ANGLES), np.float32), np.cumsum(log, 0)])
    # step[i] = mean of the w rows before i minus the w rows from i on (radius r0 + i - 0.5)
    i = np.arange(w, rows - w)
    step = np.full((rows, ANGLES), -1.0, np.float32)
    step[i] = (2 * c[i] - c[i - w] - c[i + w]) / w
    step = np.clip(step, -0.3, 0.6)                     # no single stretch may dominate

    cols = np.arange(ANGLES)

    def at(dx, dy, rad):
        off = np.rint(rad + dx * np.cos(th) + dy * np.sin(th) - r0 + 0.5).astype(int)
        return step[np.clip(off, 0, rows - 1), cols]

    def search(x0, y0, rad0, sx, sr, n_x, n_r):
        best = (-9.0, x0, y0, rad0)
        for dx in x0 + sx * np.arange(-n_x, n_x + 1):
            for dy in y0 + sx * np.arange(-n_x, n_x + 1):
                if np.hypot(dx, dy) > shift:
                    continue
                for rad in rad0 + sr * np.arange(-n_r, n_r + 1):
                    if abs(rad - r) <= dr:
                        s = float(at(dx, dy, rad).mean())
                        if s > best[0]:
                            best = (s, dx, dy, rad)
        return best

    coarse = max(2.0, w / 2)
    b = search(0.0, 0.0, r, coarse, coarse, int(shift / coarse), int(dr / coarse))
    b = search(b[1], b[2], b[3], 1.0, 1.0, int(coarse), int(coarse))
    support = float((at(*b[1:]) > float(rc.get("min_step", 0.15))).mean())
    if support < float(rc.get("min_support", 0.6)):
        return None
    if abs(b[3] - r) > dr - 1.5 or np.hypot(b[1], b[2]) > shift - 1.5:  # at the limit of the search
        return None
    # the score peaks a little inside the edge (the bevel darkens towards it)
    return cx + b[1], cy + b[2], b[3] + float(rc.get("grow_frac", 0.004)) * r
