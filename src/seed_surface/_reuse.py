"""Plan the order of CT reads without moving any Reader tiles or changing the raster."""

from __future__ import annotations

import math

import numpy as np

from .render import _pieces, _quads

# Bound the lookahead even for a sweep with thousands of small groups.
_MAX_GROUPS = 48
_MAX_READS = 250_000


def _ids(keys, lookup):
    return np.ravel_multi_index(keys.T, lookup.shape).tolist()


def _route(groups):
    """Start on the periphery and prefer the largest overlap with the last group."""
    blocks = {k: set().union(*parts) for k, parts in groups.items()}
    first = min(blocks, key=lambda k: (sum(len(blocks[k] & s) for s in blocks.values()), k))
    result = [first]
    last = blocks.pop(first)
    while blocks:
        key = min(blocks, key=lambda k: (-len(blocks[k] & last), k))
        result.append(key)
        last = blocks.pop(key)
    return result


class _Pool:
    """Hold decoded chunks in fixed slots. Evict the farthest future use first."""

    def __init__(self, reads, capacity, chunks):
        self.events = []
        future = {}
        for i in range(len(reads) - 1, -1, -1):
            # The event also pins all chunks needed by this piece of the raster.
            self.events.append({q: future.get(q, len(reads)) for q in reads[i]})
            future.update(dict.fromkeys(reads[i], i))
        capacity = min(capacity, len(future))
        self.data = np.empty((capacity, *chunks), np.uint8)
        self.free = list(range(capacity))
        self.slots = {}
        self.next_use = {}
        self.hits = 0

    def assign(self, keys, lookup):
        ids = _ids(keys, lookup)
        if not self.events or list(self.events[-1]) != ids:
            raise ValueError("CT chunk requests differ from the sweep plan")
        upcoming = self.events.pop()
        needed = upcoming.keys() - self.slots.keys()
        n = len(needed) - len(self.free)
        if n > 0:
            other = self.slots.keys() - upcoming.keys()
            victims = sorted(other, key=self.next_use.get, reverse=True)[:n]
            for key in victims:
                self.free.append(self.slots.pop(key))
                del self.next_use[key]
        self.next_use.update(upcoming)
        self.hits += len(ids) - len(needed)
        reads = []
        for i, key in enumerate(ids):
            if key in needed:
                self.slots[key] = self.free.pop()
                reads.append((i, self.slots[key]))
        lookup[tuple(keys.T)] = [self.slots[q] for q in ids]
        return self.data, reads


def _run(groups, source, budget):
    order = _route(groups)
    reads = [piece for key in order for piece in groups[key]]
    pool = _Pool(reads, budget // math.prod(source.chunks), source.chunks)
    for key in order:
        yield key, pool
    if pool.events:
        raise ValueError("Incomplete CT chunk plan")
    # The loop variable of the caller may still refer to this pool.
    del pool.data


def schedule(source, layout, pending, budget, band):
    """Yield whole groups in read order, with no more than one decoded pool live."""
    groups = {}
    total = 0
    for key, group in pending.items():
        grid = np.load(layout / (key + ".npy"), mmap_mode="r", allow_pickle=False)
        mask, _ = _quads(grid, group["step_vox"])
        parts = []
        count = 0
        for _, _, lookup, keys in _pieces(grid, mask, source, band, budget):
            count += len(keys)
            if count > _MAX_READS:
                break
            parts.append(_ids(keys, lookup))
            del lookup, keys
        del grid, mask
        if groups and (len(groups) == _MAX_GROUPS or count + total > _MAX_READS):
            yield from _run(groups, source, budget)
            groups = {}
            total = 0
        if count > _MAX_READS:
            # An unusually large single montage can still use the ordinary renderer.
            yield key, None
        else:
            groups[key] = parts
            total += count
    if groups:
        yield from _run(groups, source, budget)
