"""Fit PHerc. 500 P2 in ZYX voxels, then project the map into Villa's XYZ spline.

The .55 µm volume is assembled from detector regions. Two nearby samples
can share an offset along one acquisition axis, both, or neither. A global
smooth warp alone smears these jumps across the joins.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg.blas import dsyrk
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from scipy.stats import qmc

from .registration import fit_spline


def apply(pose, points):
    return np.asarray(points, float) @ pose[:3, :3].T + pose[:3, 3]


def _regions(values, cuts, width):
    f = ndtr((values[:, None] - np.asarray(cuts)) / width)
    return np.column_stack([1 - f[:, 0], -np.diff(f), f[:, -1]])


def membership(fine):
    """Soft membership along Y and Z, calibrated on this particular scan."""
    return (
        _regions(fine[:, 1], [3684, 7128], 48),
        _regions(fine[:, 0], [1880, 3592, 5304, 7016, 8728, 10440], 88),
    )


class Mosaic:
    """Regularised displacement model with an unpenalised affine tail."""

    scale = np.array([1, 1, 0.5]) / 128

    def __init__(self, pose, fixed, peak, phase):
        n = len(fixed)
        if n < 16 or any(
            v.shape != (n, 3) or not np.isfinite(v).all() for v in (fixed, peak, phase)
        ):
            raise ValueError("Need at least 16 complete fixed, peak and phase coordinates")
        self.pose = pose
        self.base = np.linalg.inv(pose)
        self.x = fixed
        self.mean = fixed.mean(0)
        self.fine = apply(self.base, fixed)
        self.regions = membership(self.fine)
        features = self._affine(fixed)
        k = self._kernel(fixed, self.fine)
        system = np.block([[k, features], [features.T, np.zeros((4, 4))]])
        target = np.vstack([peak - self.fine, np.zeros((4, 3))])
        # Start with disagreement between phase and peak estimates. Twice use
        # leave-one-out residuals to reduce the influence of isolated peaks.
        raw = 0.12 * (1 + np.linalg.norm(peak - phase, axis=1) ** 2)
        noise = raw.copy()
        for step in range(3):
            system[np.arange(n), np.arange(n)] = k.diagonal() + noise
            inverse = np.linalg.inv(system)
            self.weights = inverse @ target
            if step < 2:
                residual = self.weights[:n] / inverse.diagonal()[:n, None]
                noise = raw * (1 + np.minimum(50, (np.linalg.norm(residual, axis=1) / 6) ** 4))
        self.downweighted = int((noise > 3 * raw).sum())

    def _affine(self, x):
        return np.column_stack([np.ones(len(x)), (x - self.mean) / 1024])

    def _kernel(self, x, fine):
        y, z = membership(fine)
        ry, rz = self.regions
        i, j = y @ ry.T, z @ rz.T
        return 16 * (i + j + i * j) - cdist(x * self.scale, self.x * self.scale)

    def predict(self, x):
        u = apply(self.base, x)
        return u + self._affine(x) @ self.weights[-4:] + self._kernel(x, u) @ self.weights[:-4]

    def cloud(self, shape, bits, seed):
        """Cover the fine field of view out to a rim around measured support."""
        v = qmc.Sobol(3, scramble=True, seed=seed).random_base2(bits) * (np.array(shape) - 1)
        distance = cKDTree(self.fine).query(v)[0]
        return apply(self.pose, v[distance < 960])


def _batched(func, x):
    return np.vstack([func(a) for a in np.array_split(x, len(x) // 1024 + 1)])


def _select(points, errors):
    """Start sparsely, then allow closer pairs across a narrow detector join."""
    tree = cKDTree(points)
    indices = []
    for j in range(360):
        i = np.argmax(errors)
        if errors[i] <= 0:
            break
        indices.append(i)
        errors[tree.query_ball_point(points[i], 106 if j < 270 else 70)] = -1
    return indices


def _knots(pair, model, steps, bits, progress):
    from volreg import scoring

    x = model.cloud(pair.moving.shape, bits, 20624)
    target = _batched(model.predict, x)
    knots = model.x.copy()
    # Interpolation at a knot can leave a tiny positive residual. Exclude
    # measured sites and all earlier selections even in a sparse cloud.
    used = cKDTree(knots).query(x)[0] < 1e-8
    for i in range(steps):
        if used.all():
            break
        y = _batched(model.predict, knots)
        doc = fit_spline(pair, y[:, ::-1], knots[:, ::-1])
        approx = scoring.coarse_to_fine(doc, True)
        errors = np.linalg.norm(_batched(approx, x) - target, axis=1)
        progress(f"Round {i + 1}/{steps}, {len(knots)} knots, median error {np.median(errors):.3f}")
        errors[used] = -1
        chosen = _select(x, errors)
        if not chosen:
            break
        used[chosen] = True
        knots = np.vstack([knots, x[chosen]])
    return knots


def _project(model, knots, cloud):
    """Solve for a least-squares radial spline on the chosen basis.

    Only model evaluations enter this approximation. No new measurements
    are taken. Retain the four side constraints that make the affine part
    identifiable. Accumulate the Gram matrix a batch at a time.
    """
    n = len(knots)
    mean = model.mean

    def design(q):
        return np.column_stack([-cdist(q, knots) / 128, (q - mean) / 128, np.ones(len(q))])

    x = np.vstack([cloud, model.x])
    y = _batched(model.predict, x) - apply(model.base, x)
    observed = np.arange(len(x)) >= len(cloud)
    gram = np.zeros((n + 4, n + 4), order="F")
    rhs = np.zeros((n + 4, 3))
    for i in range(0, len(x), 768):
        rows = slice(i, i + 768)
        a = design(x[rows])
        factor = np.sqrt(np.where(observed[rows], 7.0, 1.0))[:, None]
        a *= factor
        gram = dsyrk(1.0, a.T, 1.0, gram, overwrite_c=1, lower=1)
        rhs += a.T @ (y[rows] * factor)
    gram = np.tril(gram) + np.tril(gram, -1).T
    gram[:n, :n] += 0.001 * (-cdist(knots, knots) / 128)
    p = np.column_stack([(knots - mean) / 128, np.ones(n)])
    p = np.vstack([p, np.zeros((4, 4))])
    system = np.block([[gram, p], [p.T, np.zeros((4, 4))]])
    beta = np.linalg.solve(system, np.vstack([rhs, np.zeros((4, 3))]))[:-4]
    if not np.isfinite(beta).all() or np.max(abs(p.T @ beta)) >= 1e-5:
        raise ValueError("Unstable radial spline projection")
    return _batched(lambda q: apply(model.base, q) + design(q) @ beta, knots)


def export(pair, model, *, steps=11, bits=17, progress=lambda _: None):
    """Encode both directions on the same knots in the native Villa schema."""
    if pair.name != "PHerc0500P2-micro":
        raise ValueError("Detector joins are calibrated only for PHerc. 500 P2")
    knots = _knots(pair, model, steps, bits, progress)
    progress(f"Projecting onto {len(knots)} knots")
    y = _project(model, knots, model.cloud(pair.moving.shape, bits, 412753))
    return fit_spline(pair, y[:, ::-1], knots[:, ::-1])
