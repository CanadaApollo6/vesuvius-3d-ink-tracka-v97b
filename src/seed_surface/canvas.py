"""Move dense teacher maps between full renders of one half-cell-regridded mesh.

All pairs are in row, column order. This requires a shared normalized node
grid, the same orientation and the same extent. An unrelated surface,
manual crop or warp needs a geometric registration first.
"""

import math
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
from numba import njit


def _dimensions(pair):
    if len(pair) != 2 or any(
        isinstance(x, bool) or not isinstance(x, Integral) or x <= 0 for x in pair
    ):
        raise ValueError("Expected positive integer height and width")


@dataclass(frozen=True)
class Frame:
    """Uncropped render with a centered mesh. Scale is nodes per pixel."""

    shape: tuple[int, int]
    nodes: tuple[int, int]
    scale: tuple[float, float]

    def __post_init__(self):
        _dimensions(self.shape)
        _dimensions(self.nodes)
        if len(self.scale) != 2 or any(
            isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x) or x <= 0
            for x in self.scale
        ):
            raise ValueError("Expected positive finite node scales")

    @classmethod
    def legacy(cls, shape):
        """Only for confirmed 20-pixel renders without canvas rounding."""
        _dimensions(shape)
        if any(x % 20 for x in shape):
            raise ValueError("Legacy canvas axes must be divisible by 20")
        h, w = shape
        return cls(tuple(shape), (h // 20, w // 20), (0.05, 0.05))


@dataclass(frozen=True)
class Mapping:
    """Destination pixel edges to teacher pixel edges in both axes."""

    step: tuple[float, float]
    start: tuple[float, float]
    offset: tuple[float, float]

    @classmethod
    def between(cls, source, destination):
        # Centered render to mesh nodes, then (j + 1/2) * Ns/Nd - 1/2,
        # then nodes to source render. The half-node terms survive even
        # on a canvas whose dimensions are exact multiples of the pitch.
        ratio = np.asarray(source.nodes, dtype=np.float64) / destination.nodes
        step = ratio * (np.asarray(destination.scale) / source.scale)
        shift = (ratio - 1) / (2 * np.asarray(source.scale))
        origin = (source.shape - step * destination.shape) / 2 + shift
        # Offset of the center in a dimension-resized teacher image.
        # At the edges use the full affine map, including canvas rounding.
        delta = shift * destination.shape / source.shape
        if not np.isfinite([step, origin, delta]).all() or np.any(step <= 0):
            raise ValueError("Invalid scale between the two canvases")
        return cls(tuple(step), tuple(origin), tuple(delta))

    def source_index(self, yx):
        """Continuous teacher array indices for destination pixel centers."""
        return (np.asarray(yx) + 0.5) * self.step + self.start - 0.5


def _arrays(teacher, support):
    if teacher.ndim != 2 or teacher.dtype != np.uint8 or support.ndim != 2 or support.dtype != bool:
        raise ValueError("Expected uint8 teacher map and boolean CT support plane")


def classify(teacher, support):
    """Reader v2 labels. Unknown 0, background 1, ink 2."""
    _arrays(teacher, support)
    if teacher.shape != support.shape:
        raise ValueError("Teacher and support must share a canvas")
    a = np.zeros(teacher.shape, np.uint8)
    a[(teacher <= 64) & support] = 1
    a[(teacher >= 128) & support] = 2
    return a


@njit(cache=True)
def _footprints(n, target, step, start, legacy):
    if legacy:
        # In units of 1/target, all overlaps on a 20-pixel node grid
        # are integers. Preserve exact half ties at the two thresholds.
        edge = np.arange(target + 1, dtype=np.float64) * n + 10 * (n - target)
        return edge, float(target)
    # Suppress only floating-point error at integer boundaries. A partial
    # footprint gets no label, including at the last row and column.
    edge = np.arange(target + 1, dtype=np.float64) * step + start
    tol = 64 * np.finfo(np.float64).eps * max(1, n, abs(start), abs(step * target))
    for i in range(target + 1):
        if abs(edge[i] - round(edge[i])) < tol:
            edge[i] = round(edge[i])
    return edge, 1.0


@njit(cache=True)
def _area(a, valid, step, start, legacy):
    h, w = valid.shape
    sy, sx = step
    y, uy = _footprints(a.shape[0], h, sy, start[0], legacy)
    x, ux = _footprints(a.shape[1], w, sx, start[1], legacy)
    out = np.zeros((h, w), np.uint8)
    for r in range(h):
        if y[r] < 0 or y[r + 1] > a.shape[0] * uy:
            continue
        for c in range(w):
            if not valid[r, c] or x[c] < 0 or x[c + 1] > a.shape[1] * ux:
                continue
            v = 0.0
            for i in range(math.floor(y[r] / uy), math.ceil(y[r + 1] / uy)):
                wy = min(y[r + 1], (i + 1) * uy) - max(y[r], i * uy)
                acc = 0.0
                for j in range(math.floor(x[c] / ux), math.ceil(x[c + 1] / ux)):
                    wx = min(x[c + 1], (j + 1) * ux) - max(x[c], j * ux)
                    acc += a[i, j] * wx
                v += wy * acc
            q = round(v / ((y[r + 1] - y[r]) * (x[c + 1] - x[c])))
            if q >= 128:
                out[r, c] = 2
            elif q <= 64:
                out[r, c] = 1
    return out


def transfer(teacher, source, destination, support):
    """Integrate native teacher pixels over each target pixel before thresholding.

    Support must come from the destination CT at the label plane. Both
    unknown scores and unsupported pixels remain unsupervised. Memory
    overhead is one byte per destination pixel plus the two edge vectors.
    """
    _arrays(teacher, support)
    if teacher.shape != tuple(source.shape) or support.shape != tuple(destination.shape):
        raise ValueError("Input sizes disagree with canvas frames")
    if source == destination:
        return classify(teacher, support)
    mapping = Mapping.between(source, destination)
    legacy = all(
        tuple(f.scale) == (0.05, 0.05) and tuple(f.shape) == tuple(20 * n for n in f.nodes)
        for f in (source, destination)
    )
    return _area(teacher, support, mapping.step, mapping.start, legacy)
