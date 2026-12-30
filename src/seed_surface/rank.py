"""Nominate short lines of potential ink without interpreting the characters.

Compare the same physical windows across scans. Both model responses, the two
stroke directions and the context above and below each row contribute to the
score. It is a review order, not a posterior probability.
"""

from __future__ import annotations

import hashlib
import json
import math

import cv2 as cv
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from .scan import REDUCTION

SAMPLE_MM = 0.0864
COARSEN = 3
WIDTH, HEIGHT = 60, 12
METHODS = ("pen", "hot", "rid", "row")


def _check_scale(pixel_um):
    if not math.isfinite(pixel_um) or not 1 <= pixel_um <= 30:
        raise ValueError("Invalid native voxel size")


def nomination(path, method, rank, scroll):
    """Read one native XYZ point from a single-band or pooled ranking."""
    point, _, _ = selected(path, method, rank, scroll)
    return point


def selected(path, method, rank, scroll):
    """Keep the point, its nomination and the ranking metadata from a single read."""
    raw = path.read_bytes()
    try:
        data = json.loads(raw)
        hits = data["rankings"][method]
        pixel_um = float(data["options"]["pixel_um"])
        _check_scale(pixel_um)
        if not isinstance(hits, list):
            raise TypeError("Invalid ranking settings")
        if not 1 <= rank <= len(hits):
            raise ValueError(f"Rank must be between 1 and {len(hits)} inclusive")
        hit = hits[rank - 1]
        seed = np.asarray(hit["seed"], float)
        if seed.shape != (3,) or not np.isfinite(seed).all() or (seed < 0).any():
            raise ValueError("Expected a finite XYZ seed in the ranking")
        axis = hit.get("axis_xy", data.get("axis_xy"))
        name = data.get("scroll")
        if scroll and name not in (scroll.removeprefix("PHerc"), None):
            raise ValueError("The scroll must match the ranking")
        record = {
            "method": method,
            "rank": rank,
            "scroll": name,
            "strip": hit["strip"],
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        return (seed.tolist(), pixel_um, axis, record), data, hit
    except (KeyError, TypeError, AttributeError, OverflowError) as err:
        raise ValueError(f"Invalid or missing {method} ranking") from err


def _shift(a, x, y):
    h, w = a.shape
    out = np.zeros_like(a)
    if abs(x) < w and abs(y) < h:
        out[max(0, -y) : min(h, h - y), max(0, -x) : min(w, w - x)] = a[
            max(0, y) : min(h, h + y), max(0, x) : min(w, w + x)
        ]
    return out


def _avg(a, w, h):
    return cv.boxFilter(a, -1, (w, h), borderType=cv.BORDER_CONSTANT)


def _evidence(a, valid):
    # A stroke must stay bright along its tangent and separate from the
    # background on both sides. Suppress edges at the boundary of the mesh.
    s = cv.GaussianBlur(a, (9, 9), 1.25)
    er = cv.erode(
        valid.astype("u1"), np.ones((11, 11), "u1"), borderType=cv.BORDER_CONSTANT, borderValue=0
    )
    vertical, horizontal, best = np.zeros((3, *a.shape), dtype="f")
    for x, y in [(6, 0), (6, 2), (4, 4), (2, 6), (0, 6), (-2, 6), (-4, 4), (-6, 2)]:
        dx, dy = round(-y * 0.52), round(x * 0.52)
        tangent = np.minimum(_shift(s, dx, dy), _shift(s, -dx, -dy))
        left, right = _shift(s, x, y), _shift(s, -x, -y)
        d = (
            np.minimum(s, tangent * 0.68 + s * 0.32)
            - np.maximum(left, right) * 0.75
            - (left + right) * 0.125
        )
        if abs(y) <= abs(x):
            np.maximum(d, vertical, out=vertical)
        if abs(x) <= abs(y):
            np.maximum(d, horizontal, out=horizontal)
        np.maximum(d, best, out=best)
    return np.stack(
        [
            (best * er) ** 1.6,
            np.maximum(vertical * er - 0.14, 0) ** 1.6,
            np.maximum(horizontal * er - 0.14, 0) ** 1.6,
            a**2 * er,
            valid,
        ],
        -1,
    )


def _joint(a, b, pixel_um):
    if a.ndim != 2 or a.shape != b.shape or a.dtype != np.uint8 or b.dtype != np.uint8:
        raise ValueError("Expected two aligned grayscale byte maps")
    _check_scale(pixel_um)
    step = SAMPLE_MM / (0.001 * pixel_um * REDUCTION)
    h, w = (math.floor(n / step) for n in a.shape)
    if min(h, w) < 16 or h * w > 16_000_000:
        raise ValueError("Invalid map dimensions for physical scoring")

    def reduce(img):
        if step == 2:
            img = img[: 2 * h, : 2 * w]
        return cv.resize(img, (w, h), interpolation=cv.INTER_AREA).astype("f")

    a, b = reduce(a), reduce(b)
    v = (a >= 38) & (b >= 38)
    joint = np.sqrt(np.clip((a - 88) / 110, 0, 1.15) * np.clip((b - 103) / 94, 0, 1.15))
    return joint, v, step


def _scores(features):
    # Use integer offsets to avoid manufacturing edges by interpolating the image.
    h, w = features.shape[:2]
    out = {key: np.zeros((2, h, w), "f") for key in METHODS}
    x = np.arange(w)
    y = np.arange(h)[:, None]

    def neighbors(a):
        return (_shift(a, 0, HEIGHT) + _shift(a, 0, -HEIGHT)) * 0.5

    for slope in (0, 0.11, -0.11, 0.22, -0.22, 0.34, -0.34):
        offset = np.rint(slope * x).astype("i")
        offset -= offset.max()
        scan = np.zeros((h - offset.min(), w, features.shape[-1]), "f")
        scan[y - offset, x] = features
        slot = _avg(scan, 9, HEIGHT)
        line = _avg(slot, WIDTH - 8, 1)
        occupied = _avg(np.sqrt(np.maximum(slot, 0)), WIDTH - 8, 1)
        support = np.clip(line[:, :, 4] / 0.8, 0, 1)
        ridges = occupied[:, :, 0] ** 2
        two_axes = occupied[:, :, 1] * occupied[:, :, 2]
        metrics = {
            "hot": line[:, :, 3],
            "rid": line[:, :, 0],
            "row": ridges - 0.65 * neighbors(ridges),
            "pen": two_axes - 0.62 * neighbors(two_axes),
        }
        margin = HEIGHT / 2 + abs(slope) * WIDTH / 2
        valid = (y >= margin) & (y < h - margin)
        for key, value in metrics.items():
            score, angle = out[key]
            back = (value * support)[y - offset, x]
            improve = (back > score) & valid
            score[improve] = back[improve]
            angle[improve] = slope
    return out


def _peaks(score, angle, step, limit):
    # One nomination per local maximum with deterministic ties.
    maxp = cv.dilate(score, np.ones((23, 59), "u1"))
    yy, xx = np.nonzero((score >= maxp) & (score > 0))
    selected = []
    for i in (-score[yy, xx]).argsort(kind="stable"):
        x, y = int(xx[i]), int(yy[i])
        if any(abs(u - x) <= 29 and abs(v - y) <= 11 for u, v in selected):
            continue
        selected.append((x, y))
        pix = COARSEN * step * REDUCTION
        yield {
            "score": float(score[y, x]),
            "x": (x + 0.5) * pix - 0.5,
            "y": (y + 0.5) * pix - 0.5,
            "slope": float(angle[y, x]),
        }
        if len(selected) >= limit:
            return


def candidates(v3, v4, pixel_um):
    """Up to six nominations per strip and method in native surface pixels."""
    joint, valid, step = _joint(v3, v4, pixel_um)
    e = _evidence(joint, valid)
    k = COARSEN
    h, w = (n // k for n in joint.shape)
    features = e[: h * k, : w * k].reshape(h, k, w, k, -1).mean((1, 3))
    return {key: list(_peaks(*pair, step, 6)) for key, pair in _scores(features).items()}


def rows(v3, v4, pixel_um):
    """Strongest narrow strokes and strongest parallel rows in this strip."""
    from ._rows import proposals

    return proposals(*_joint(v3, v4, pixel_um))


def combine(proposals):
    """Pool two review queues from one plane before 3D overlap suppression."""
    best = {}
    order = lambda r: (-r["score"], r["strip"])
    for source, weight in (("pair", 2), ("single", 1)):
        queue = sorted((p for p in proposals if p["source"] == source), key=order)
        for hit in queue[:120]:
            score = weight * hit["score"] / (1 + hit["cost"])
            strip = hit["strip"]
            if strip not in best or score > best[strip]["score"]:
                best[strip] = dict(hit, score=score, raw_score=hit["score"])
    return sorted(best.values(), key=order)


def window(g, pitch, hit, pixel_um):
    """Map the tilted 15.552 × 3.1104 mm window back to 3D without bridging holes."""
    _check_scale(pixel_um)
    if not 6 <= pitch <= 16:
        raise ValueError("Invalid sweep pitch")
    y, x = hit["y"] / pitch, hit["x"] / pitch
    unit = pixel_um * 0.001 * pitch
    half = COARSEN * SAMPLE_MM * 0.5
    dx = np.arange(-WIDTH * half, WIDTH * half, unit) / unit
    dy = np.arange(-HEIGHT * half, HEIGHT * half, unit)[:, None] / unit
    yy = dy + y + hit["slope"] * dx
    idx = np.stack([yy, np.broadcast_to(x + dx, yy.shape)])
    xyz = np.stack([map_coordinates(c, idx, cval=-1, order=1) for c in g.transpose(2, 0, 1)], -1)
    valid = np.isfinite(g).all(2) & (g >= 0).all(2) & (g > 0).any(2)
    xyz[map_coordinates(valid.astype("f"), idx, order=1) <= 0.9999] = -1
    return xyz


def _seed(surface, valid):
    # The center of mass can lie off a curved sheet. Use the on-surface
    # sample closest to the middle of the review window in image space.
    i, j = np.nonzero(valid)
    y, x = np.array(surface.shape[:2]) / 2
    k = np.argmin((i - y) ** 2 + (j - x) ** 2)
    return np.rint(surface[i[k], j[k]]).astype(int).tolist()


def _duplicate(points, lo, hi, previous):
    for a, b, tree in previous:
        if (hi < a - 20).any() or (lo > b + 20).any():
            continue
        if np.mean(tree.query(points, distance_upper_bound=14)[0] < 14) > 0.55:
            return True
    return False


def distinct(ranked, pixel_um, grid, limit):
    """Suppress nominations that overlap an earlier window in the original CT."""
    out = []
    used = []
    for hit in ranked:
        surface = window(*grid(hit["strip"]), hit, pixel_um)
        valid = surface[:, :, 0] >= 0
        if not valid.any():
            continue
        pts = surface[valid]
        lo, hi = pts.min(0), pts.max(0)
        if _duplicate(pts, lo, hi, used):
            continue
        used.append((lo, hi, cKDTree(pts)))
        out.append(dict(hit, seed=_seed(surface, valid), support=round(float(valid.mean()), 4)))
        if len(out) >= limit:
            break
    return out
