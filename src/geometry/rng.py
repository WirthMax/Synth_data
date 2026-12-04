"""Structural randomness: draws addressed by WHAT they belong to, never by the order they are taken.

The legacy tape draws everything up front in a fixed order, which is right for arrays whose shape
never depends on theta. v4 has many things whose COUNT does: cells born by a soft rank threshold,
processes, branches, steps along a branch, capillaries on triple lines, cluster children. Drawn in
order, adding one branch would shift every later draw, so a tiny change in BRANCH would resample
every other branch -- finite differences in theta were pure noise in the prototype. Keyed by
structure, a branch that exists in both settings gets exactly the same numbers in both.

`rng_for(seed, stream, *key)` is the only way v4 code makes a generator. `stream` is one of the
SIDE_STREAMS ids below (each family of draws has its own, so families never share numbers), and
`key` names the structure: a cell id, a branch path, a step, a sorted triple of neighbour ids.

Two deliberate departures from the design-review prototype, which hashed repr(key) with crc32:
  * 32 bits collide. With N keys the chance of some collision is about N^2 / 2^33 -- certain by
    N ~ 100k, which a tile of branching cells reaches. A collision silently gives two different
    branches identical draws. The key is hashed with blake2b to 128 bits instead.
  * repr() is not a canonical encoding. Under numpy 2, repr(np.int64(3)) is 'np.int64(3)', not
    '3', so the same cell id hashed differently depending on whether it came out of an array. Keys
    are canonicalised first (numpy scalars -> python, tuples/lists flattened with their nesting),
    and anything that is not an int, a str or a nested tuple of those is refused.
"""
import hashlib

import numpy as np

# Side-stream ids, np.random.default_rng([seed, K]). 7001-7002 are taken by the legacy tape
# (tape.py: drawTissueBg, drawExpr); 7003 was its drawMatrix, retired 2026-12-01 with the
# block-wide matrix textures (the extracellular matrix now draws on "materials") -- never reuse it.
# The order below is the v4 brief's; never renumber one -- a stored seed would then mean a
# different scene.
SIDE_STREAMS = dict(
    materials=7004,       # block-level material textures, collagen white noise
    rbc=7005,             # red-cell candidates in large lumens
    stain=7006,           # uneven-staining fields
    brightfield=7007,     # brightfield sensor noise, seams
    prep=7008,            # preparation: retraction, clefts, folds, serial warp
    geometry_v4=7009,     # candidates, sizes, frame jitter
    shapes=7010,          # harmonic coefficients, process roots and walks
    objects=7011,         # curves, clusters, tube centrelines
    second_pass=7012,     # graph-element gates (capillaries, interface cells)
)


def _canon(key):
    """A canonical, type-tagged byte encoding of a structural key."""
    if isinstance(key, (bool, np.bool_)):
        raise TypeError(f"structural key element {key!r} is a bool. Use 0/1 or a string label -- "
                        f"a bool and an int would otherwise collide.")
    if isinstance(key, (int, np.integer)):
        return b"i" + str(int(key)).encode() + b";"
    if isinstance(key, str):
        return b"s" + str(len(key)).encode() + b":" + key.encode() + b";"
    if isinstance(key, (tuple, list)):
        return b"(" + b"".join(_canon(k) for k in key) + b")"
    raise TypeError(
        f"structural key element {key!r} of type {type(key).__name__} cannot be hashed stably. "
        f"Use ints, strings, or tuples of them -- e.g. rng_for(seed, SIDE_STREAMS['shapes'], "
        f"int(cell_id), tuple(int(s) for s in path)). Floats are refused on purpose: a key must "
        f"name a structure, not a value that theta can move.")


def key_entropy(*key):
    """The two 64-bit words a key contributes to the seed sequence."""
    h = hashlib.blake2b(_canon(key), digest_size=16).digest()
    return int.from_bytes(h[:8], "little"), int.from_bytes(h[8:], "little")


def rng_for(seed, stream, *key):
    """A generator for one structure: the same (seed, stream, key) always gives the same draws,
    and adding or removing OTHER structures never changes them. ~10 us per call."""
    if isinstance(stream, str):
        if stream not in SIDE_STREAMS:
            raise KeyError(f"unknown side stream {stream!r}. Known: {sorted(SIDE_STREAMS)}; add a "
                           f"new one to geometry.rng.SIDE_STREAMS with the next free id.")
        stream = SIDE_STREAMS[stream]
    h1, h2 = key_entropy(*key)
    return np.random.default_rng([int(seed), int(stream), h1, h2])


def side_rng(seed, stream):
    """A plain side stream, for families whose shapes never depend on theta (a block-level
    texture, a sensor frame) -- the tape.py 700x pattern, with the id taken from SIDE_STREAMS."""
    if isinstance(stream, str):
        stream = SIDE_STREAMS[stream]
    return np.random.default_rng([int(seed), int(stream)])
