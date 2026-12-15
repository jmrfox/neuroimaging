"""Interactive 3D viewer for a (Z, Y, X) image stack, using napari.

Needs the optional ``viz3d`` extra. Run from the repo root:
    uv run --extra viz3d python -m neuroimaging.viz3d data/preprocessed_stitched.tif

Opens a napari window in 3D: drag to rotate, scroll to zoom. The "2D/3D" button
at the bottom left switches to single slices, with a slider to step through Z.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from neuroimaging.viz import contrast_limits, load_stack

GAMMA = 0.6  # same as viz.normalize: lifts faint processes
COLORMAP = "magma"
RENDERING = "mip"  # maximum intensity projection along each viewing ray


def add_stack(viewer, stack: np.ndarray, z_scale: float = 1.0, downsample: int = 1, name: str = "stack"):
    """Add ``stack`` to ``viewer`` as an image layer set up for 3D viewing.

    Works with ``napari.Viewer`` and the window-less ``napari.components.ViewerModel``.
    ``downsample`` keeps every Nth pixel in Y and X (Z has only ~100 slices, so it is
    kept whole); the layer scale grows to match, so coordinates stay in full-resolution
    pixels. Returns the new layer.
    """
    if downsample < 1:
        raise ValueError(f"downsample must be >= 1, got {downsample}")
    data = stack[:, ::downsample, ::downsample] if downsample > 1 else stack
    lo, hi = contrast_limits(data)  # non-zero voxels only: zeros are stitching padding
    if hi <= lo:
        hi = lo + 1
    layer = viewer.add_image(
        data,
        name=name,
        scale=(z_scale, downsample, downsample),
        contrast_limits=(lo, hi),
        gamma=GAMMA,
        colormap=COLORMAP,
        rendering=RENDERING,
    )
    viewer.dims.ndisplay = 3
    return layer


def view(stack: np.ndarray, z_scale: float = 1.0, downsample: int = 1, show: bool = True):
    """Open a napari window showing ``stack`` in 3D and return the viewer."""
    import napari  # imported here so the rest of the package works without the extra

    viewer = napari.Viewer(title="neuroimaging viz3d", ndisplay=3, show=show)
    add_stack(viewer, stack, z_scale=z_scale, downsample=downsample)
    viewer.reset_view()
    return viewer


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tif", type=Path)
    parser.add_argument("--z-scale", type=float, default=1.0,
                        help="Z step / XY pixel size, for correct depth proportions")
    parser.add_argument("--downsample", type=int, default=1,
                        help="keep every Nth pixel in X and Y, for a lighter, faster view")
    args = parser.parse_args(argv)

    import napari

    stack = load_stack(args.tif)
    print(f"stack {stack.shape} {stack.dtype}; opening napari viewer")
    view(stack, z_scale=args.z_scale, downsample=args.downsample)
    napari.run()


if __name__ == "__main__":
    main()
