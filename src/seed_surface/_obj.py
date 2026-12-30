"""Transfer VolCart OBJ meshes without changing texture coordinates or vertex IDs.

The supported format has positive absolute corner indices and, if present,
one normal per position. A normal at a shared position has one Jacobian.
A normal shared by distinct positions would need splitting under a bend.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def _corner(ref, counts):
    fields = ref.split("/")
    if not (1 <= len(fields) <= 3 and fields[0] and fields[-1]):
        raise ValueError(f"Unsupported OBJ corner {ref!r}")
    for field, count in zip(fields, counts):
        if field and not (field.isdecimal() and 1 <= int(field) <= count):
            raise ValueError(f"Invalid OBJ corner index in {ref!r}")
    if len(fields) == 3 and int(fields[0]) != int(fields[2]):
        raise ValueError("Expected per-vertex normals indexed like OBJ positions")
    return int(fields[0])


def _read(lines, reverse):
    records = {"v": [], "vn": []}
    textures = faces = 0
    for i, line in enumerate(lines):
        content, mark, comment = line.partition("#")
        if not content.strip():
            continue
        name, *items = content.split()
        if name in records:
            if len(items) != 3:
                raise ValueError(f"Expected three coordinates on line {i + 1}")
            records[name].append((i, [float(a) for a in items]))
        elif name == "vt":
            if not 1 <= len(items) <= 3 or not np.isfinite(np.array(items, float)).all():
                raise ValueError(f"Invalid OBJ texture coordinate on line {i + 1}")
            textures += 1
        elif name == "f":
            counts = (len(records["v"]), textures, len(records["vn"]))
            indices = [_corner(k, counts) for k in items]
            if len(items) < 3 or len(set(indices)) != len(items):
                raise ValueError(f"Invalid face on line {i + 1}")
            if reverse:
                corners = [items[0], *reversed(items[1:])]
                lines[i] = "f " + " ".join(corners) + (" #" + comment if mark else "")
            faces += 1
        elif name not in {"mtllib", "usemtl", "s", "o", "g"}:
            raise ValueError(f"Unsupported OBJ directive {name!r}")
    if not faces or len(records["vn"]) not in (0, len(records["v"])):
        raise ValueError("Expected faces and either zero or one normal per position")
    return records


def _map(points, normals, transform, reflected):
    mapped = transform.apply(points)
    if not len(normals):
        return mapped, normals
    # The inverse transpose carries covectors. Central differences also apply
    # to the separately fitted inverse spline when mapping back to the source.
    axes = np.eye(3) * 0.25
    jac_t = np.stack(
        [(transform.apply(points + v) - transform.apply(points - v)) / 0.5 for v in axes], axis=1
    )
    det = np.linalg.det(jac_t)
    if not np.isfinite(det).all() or np.any((det < 0) != reflected) or np.any(det == 0):
        raise ValueError("Registration changes orientation inside this mesh")
    normal = np.linalg.solve(jac_t, normals[..., None])[..., 0]
    norms = np.linalg.norm(normal, axis=1)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        raise ValueError("Bad OBJ normal")
    return mapped, normal / norms[:, None]


def transfer_obj(source, fitted, *, back=False, max_gap=800.0):
    """Return an OBJ file as bytes. Reject an unsupported mesh as a whole."""
    pair, warp, controls, digest = fitted
    if not np.isfinite(max_gap) or max_gap <= 0:
        raise ValueError("Need a positive maximum gap in coarse voxels")
    src, dst = (pair.moving, pair.fixed) if back else (pair.fixed, pair.moving)
    transform = warp if back else warp.inverted()
    lines = source.read_text(encoding="utf-8").splitlines()
    records = _read(lines, pair.reflection)
    points = np.array([p for _, p in records["v"]])
    normals = np.array([n for _, n in records["vn"]])
    if not (np.isfinite(points).all() and (points >= 0).all() and (points < src.shape[::-1]).all()):
        raise ValueError("OBJ positions outside source volume")
    tree = cKDTree(controls)
    for start in range(0, len(points), 2048):
        x = points[start : start + 2048]
        y, n = _map(x, normals[start : start + 2048], transform, pair.reflection)
        if not (np.isfinite(y).all() and (y >= 0).all() and (y < dst.shape[::-1]).all()):
            raise ValueError("Transferred OBJ outside target volume")
        if tree.query(y if back else x)[0].max() > max_gap:
            raise ValueError("OBJ extends beyond registration support")
        for name, array in (("v", y), ("vn", n)):
            for j, row in enumerate(array, start):
                i = records[name][j][0]
                _, mark, comment = lines[i].partition("#")
                lines[i] = (
                    name
                    + " "
                    + " ".join(f"{a:.13g}" for a in row)
                    + (" #" + comment if mark else "")
                )
    lines.insert(0, f"# XYZ level 0, {src.id} to {dst.id}, transform SHA256 {digest}")
    return ("\n".join(lines) + "\n").encode()
