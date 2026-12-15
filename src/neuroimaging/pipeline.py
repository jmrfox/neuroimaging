"""Run cleanup, mask and mesh in one go.

    uv run python -m neuroimaging.pipeline data/preprocessed_stitched.tif [--z-scale 1.0]

Same options as ``neuroimaging.segment`` and ``neuroimaging.mesh``. Writes to
``outputs/`` (or ``--out``): cleaned.tif, tubeness.tif, mask.tif, segment.json,
neuron.ply / .stl / .obj and neuron.json. Then, to check the result:

    uv run --extra viz3d python -m neuroimaging.viz3d data/preprocessed_stitched.tif \\
        --mask outputs/mask.tif --mesh outputs/neuron.ply
"""

from __future__ import annotations

import argparse
from pathlib import Path

from neuroimaging import mesh, segment
from neuroimaging.viz import load_stack


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tif", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    segment.add_arguments(parser)
    mesh.add_arguments(parser)
    args = parser.parse_args(argv)
    params = segment.params_from_args(args)

    stack = load_stack(args.tif)
    print(f"stack {stack.shape} {stack.dtype}")
    result = segment.segment(stack, params)
    paths = segment.save(result, args.out, params, args.tif)
    for p in paths.values():
        print(f"wrote {p}")
    mesh.run(paths["mask"], args.out / "neuron", params.z_scale, args.faces, args.smooth, args.blur, args.level,
             args.keep_all_pieces)


if __name__ == "__main__":
    main()
