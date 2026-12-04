"""The v4 partition engine: compartments, the cell shape grammar, the volume-constrained partition,
the second pass, the cell interior, the matrix and the free objects.

A real package inside the otherwise flat src/: its modules are imported as `geometry.<module>`
with src/ on sys.path, exactly like the bare-name modules around it, and they may import those
(`import config as cfg`). It is the only tissue builder: scene.build_scene packs through it (the
legacy GROW tessellation and the engine switch were removed on 2026-11-29).
"""
