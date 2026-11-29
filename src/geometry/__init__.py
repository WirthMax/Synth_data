"""The v4 partition engine: compartments, the cell shape grammar, the volume-constrained partition,
the second pass, the cell interior, the matrix and the free objects.

A real package inside the otherwise flat src/: its modules are imported as `geometry.<module>`
with src/ on sys.path, exactly like the bare-name modules around it, and they may import those
(`import config as cfg`). Nothing in the legacy path imports this package, so with
cfg.GEOMETRY_ENGINE == "legacy" none of it runs.
"""
