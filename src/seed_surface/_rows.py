"""Rank reader responses by stroke shape, background density and row spacing.

Work in millimeters regardless of scan resolution. All measurements are on
the response maps. No synthetic strokes, text labels or alphabet templates.
"""

import cv2 as cv
import numpy as np

from .rank import _avg, _shift
from .scan import REDUCTION


def _profiles(a, valid):
    # The input is sampled every 86.4 µm. Halve the resolution again for
    # the directional filters. The estimated stroke radius is ~0.69 mm.
    h, w = (n // 2 for n in a.shape)

    def reduce(t):
        return cv.resize(t[: 2 * h, : 2 * w], (w, h), interpolation=cv.INTER_AREA)

    raw = reduce(a)
    x = cv.GaussianBlur(raw, (7, 7), 0.86)
    bg = cv.erode(x, cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7)))
    mask = reduce(
        cv.erode(
            valid.astype("u1"), np.ones((9, 9), "u1"), borderType=cv.BORDER_CONSTANT, borderValue=0
        ).astype("f")
    )
    ridge = []
    for dx, dy in ((4, 0), (3, 3), (0, 4), (-3, 3)):
        left, right = _shift(x, dx, dy), _shift(x, -dx, -dy)
        u, v = round(-dy * 0.52), round(dx * 0.52)
        along = np.minimum(_shift(x, u, v), _shift(x, -u, -v))
        ridge.append(
            np.maximum(
                0, x * 0.65 + 0.35 * along - np.maximum(left, right) * 0.62 - 0.19 * (left + right)
            )
        )

    # Varying tangent directions and quiet background help distinguish
    # strokes from fibers or a saturated response across the whole sheet.
    detail = np.maximum.reduce(ridge) * np.maximum(x - bg - 0.17, 0) ** 0.55
    f1, f2, f3, f4 = (_avg(t * x, 13, 13) for t in ridge)
    total = f1 + f2 + f3 + f4
    diversity = 1 - np.hypot(f1 - f3, f2 - f4) / (total + 0.0001)
    strength = np.clip(f1 + f3 + 0.75 * (f2 + f4), 0, 0.08) / 0.08
    tilt = np.clip((f1 + f2 * 0.75 + f4 * 0.75) / (0.46 * total + 0.001), 0, 1)
    clear = np.clip((0.59 - _avg(raw, 15, 17)) / 0.24, 0.1, 1)
    bright = np.clip((x - 0.15) / 0.49, 0, 1)
    score = detail * (0.25 + 0.75 * diversity) * (0.12 + 0.88 * tilt) * clear * bright * strength
    return np.stack((score * mask, 0.33 * np.maximum(x - 0.32, 0) * mask, mask), -1)


def _scores(scan):
    # A 20 mm horizontal run of 1.9 × 2.8 mm slots. A square root before
    # averaging limits the influence of an isolated very bright response.
    slot = _avg(scan, 11, 16)
    row = _avg(np.sqrt(np.maximum(0, slot)), 105, 1) ** 2
    q, ink, cover = row.transpose(2, 0, 1)
    base = q * np.clip(cover / 0.76, 0, 1)
    hint = _avg(scan[:, :, 0], 115, 5)
    gap = 0.5 * (_shift(hint, 0, 11) + _shift(hint, 0, -11))
    contrast = np.maximum(base - 0.68 * gap, 0)
    single = (np.maximum(base - 0.29 * ink, 0) * contrast) ** 0.5
    # The second row can come from either side. Allow a short horizontal
    # displacement and a range of separations, from about 3 to 8 mm.
    top = cv.dilate(single, np.ones((11, 9), "u1"))
    paired = np.zeros_like(single)
    for d in (21, 30, 39):
        up, down = _shift(top, 0, d), _shift(top, 0, -d)
        one = np.minimum(np.maximum(up, down), single)
        both = np.minimum(single, np.minimum(up, down))
        paired = np.maximum(paired, 0.1 * single + 0.64 * one + 0.26 * both)
    return {"pair": paired, "single": single}


def _cost(a, valid, x, y, slope):
    """Discourage texture within, beside, and across the entire strip."""
    yy, xx = np.ogrid[: len(a), : a.shape[1]]
    dx = xx - x
    distance = np.abs(yy - y - slope * dx)
    field = valid & (abs(dx) < 111)

    def fraction(mask, threshold):
        v = a[mask]
        return float(np.mean(v > threshold)) if v.size else 1.0

    inside = fraction(field & (distance < 19), 0.22)
    around = fraction(field & (distance >= 19) & (distance < 51), 0.22)
    broad = fraction(valid, 0.25)
    return (
        (max(0, broad - 0.045) / 0.115) ** 2
        + (max(0, around - 0.065) / 0.16) ** 2
        + (max(0, inside - 0.31) / 0.23) ** 2
    )


def proposals(a, valid, step):
    """Return at most one hit per score with the native image position."""
    profiles = _profiles(a, valid)
    h, w = profiles.shape[:2]
    x, y = np.arange(w), np.arange(h)[:, None]
    best = {}
    for slope in np.arange(-4, 5) * 0.096:
        # Shear by whole map pixels so interpolation cannot create an edge.
        offset = np.rint(slope * (x - w / 2)).astype(int)
        offset = offset.max() - offset
        scan = np.zeros((h + offset.max(), w, 3), "f")
        scan[y + offset, x] = profiles
        for source, score in _scores(scan).items():
            _, peak, _, (ix, iy) = cv.minMaxLoc(score)
            if peak <= 0 or (source in best and peak <= best[source]["score"]):
                continue
            px, py = (float(t * 10 * step + 4) for t in (ix, iy - offset[ix]))
            best[source] = {
                "source": source,
                "score": peak,
                "slope": float(slope),
                "x": px,
                "y": py,
            }
    for r in best.values():
        r["cost"] = _cost(
            a, valid, r["x"] / (step * REDUCTION), r["y"] / (step * REDUCTION), r["slope"]
        )
    return list(best.values())
