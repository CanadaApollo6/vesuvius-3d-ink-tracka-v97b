"""Retain only parts of a prediction needed beyond the current strip."""

import numcodecs
import numpy as np


class StripCache:
    """Keep X faces for the next strip before Y faces for the next row.

    Y and X faces may each cross into another strip. Z spans the entire
    region on every strip. Since a cube touches at most two tiles per
    axis, its remaining consumers read only the union of these two faces.
    """

    def __init__(self, grid, end, limit, stats):
        self.side, self.stride = grid.side, grid.stride
        self.end = end
        self.limit = limit
        self.stats = stats
        self.stats.update(reused=0, reuse_peak_bytes=0, reuse_dropped=0)
        self.codec = numcodecs.Blosc(cname="lz4", clevel=1, shuffle=0)
        self.near = {}
        self.later = {}
        self.near_size = 0
        self.size = 0

    def __contains__(self, key):
        return key in self.near or key in self.later

    def _faces(self, along_y, along_x):
        t = self.stride
        if along_y:
            yield np.s_[:, t:, :]
        if along_x:
            # Store the corner only once.
            yield np.s_[:, :t, t:] if along_y else np.s_[:, :, t:]

    @staticmethod
    def _charge(blob):
        # Budget the encoded payload plus a fixed charge for every entry,
        # including empty predictions. This is not an estimate of Python RSS.
        return len(blob) + 256

    def _pop(self, key):
        if key in self.near:
            entry = self.near.pop(key)
            self.near_size -= self._charge(entry[2])
        else:
            entry = self.later.pop(key)
        self.size -= self._charge(entry[2])
        return entry

    def take(self, key):
        y, x, blob = self._pop(key)
        self.stats["reused"] += 1
        if not blob:
            return None
        out = np.zeros((self.side,) * 3, np.uint8)
        data = np.frombuffer(self.codec.decode(blob), np.uint8)
        offset = 0
        for face in self._faces(y, x):
            part = out[face]
            part[:] = data[offset : offset + part.size].reshape(part.shape)
            offset += part.size
        return out

    def finish(self, key, idx, current):
        """Called only on this strip's final possible use, even on resume."""
        y = key[1] == idx[1] and idx[1] + 1 < self.end[1]
        x = key[2] == idx[2] and idx[2] + 1 < self.end[2]
        if not y and not x:
            # A resumed run may have skipped every consumer on this strip.
            if key in self:
                self._pop(key)
            return
        if key not in current:
            # Verified tiles can skip a whole strip without taking this
            # entry. Keep its original face encoding, but give priority
            # only to cubes still needed in the next column.
            if x and key in self.later:
                self.near[key] = entry = self.later.pop(key)
                self.near_size += self._charge(entry[2])
            elif not x and key in self.near:
                self.later[key] = entry = self.near.pop(key)
                self.near_size -= self._charge(entry[2])
            return
        cube = current[key]
        blob = b""
        if cube is not None:
            faces = [cube[s].ravel() for s in self._faces(y, x)]
            data = faces[0] if len(faces) == 1 else np.concatenate(faces)
            if data.any():
                blob = self.codec.encode(data)
        cost = self._charge(blob)
        # Prefer pending entries within a group. A new X face can
        # displace Y-only entries, starting at the end of the row.
        if cost + (self.near_size if x else self.size) > self.limit:
            self.stats["reuse_dropped"] += 1
            return
        if x:
            while self.size + cost > self.limit:
                _, (_, _, old) = self.later.popitem()
                self.size -= self._charge(old)
                self.stats["reuse_dropped"] += 1
            self.near[key] = (y, x, blob)
            self.near_size += cost
        else:
            self.later[key] = (y, x, blob)
        self.size += cost
        self.stats["reuse_peak_bytes"] = max(self.stats["reuse_peak_bytes"], self.size)
