"""Interactive 3D viewer for a (Z, Y, X) image stack, using napari.

Needs the optional ``viz3d`` extra. Run from the repo root:
    uv run --extra viz3d python -m neuroimaging.viz3d data/preprocessed_stitched.tif

Opens a napari window in 3D: drag to rotate, scroll to zoom. The "2D/3D" button
at the bottom left switches to single slices, with a slider to step through Z.

Optional overlays, from ``neuroimaging.segment`` and ``neuroimaging.mesh``:
    --mask outputs/mask.tif     the neuron mask, as a coloured labels layer
    --mesh outputs/neuron.ply   the surface mesh, as a surface layer
    --swc outputs/pytube.swc    a traced tree (SWC) as lines; repeat for several, each
                                gets its own colour (yellow, magenta, orange, white)
    --swc-radii                 also draw each SWC's thickness: every point as a ball as
                                wide as its radius (2 x radius), coloured by radius, to
                                compare widths with the image
Toggle each layer with the eye icon in the layer list to compare them.

    --side-by-side              (with --mesh) image on the left, mesh on the right,
                                sharing one camera: rotate or zoom either, both follow.
                                With --mask, the mask sits on the image's panel.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from neuroimaging.viz import contrast_limits, load_stack

GAMMA = 0.6  # same as viz.normalize: lifts faint processes
COLORMAP = "magma"
RENDERING = "mip"  # maximum intensity projection along each viewing ray
MASK_COLOR = "lime"
SWC_COLORS = ("yellow", "magenta", "orange", "white")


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


def add_mask(viewer, mask: np.ndarray, z_scale: float = 1.0, downsample: int = 1, name: str = "mask"):
    """Add a binary (Z, Y, X) mask as a semi-transparent labels layer over the stack."""
    if downsample < 1:
        raise ValueError(f"downsample must be >= 1, got {downsample}")
    from napari.utils.colormaps import DirectLabelColormap

    data = (mask[:, ::downsample, ::downsample] if downsample > 1 else mask).astype(np.uint8)
    # One fixed bright green: napari's default label colours are random and can blend
    # into the magma colour map of the image.
    colors = DirectLabelColormap(color_dict={None: "transparent", 0: "transparent", 1: MASK_COLOR})
    return viewer.add_labels(data, name=name, scale=(z_scale, downsample, downsample), opacity=0.5,
                             colormap=colors)


def add_mesh(viewer, vertices_zyx: np.ndarray, faces: np.ndarray, name: str = "mesh"):
    """Add a surface mesh. Vertices are (z, y, x) in world units (z already scaled)."""
    return viewer.add_surface((vertices_zyx, faces), name=name, colormap="cyan", opacity=0.8, shading="smooth")


def read_swc_zyx(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read an SWC file; return node ids, parent ids and positions in (z, y, x) order.

    SWC stores x, y, z; napari works in (z, y, x). Positions stay in the file's units
    (here XY pixels, z already multiplied by the z-scale used when tracing).
    """
    rows = np.loadtxt(path, comments="#", ndmin=2)
    if rows.size == 0:
        return np.empty(0, int), np.empty(0, int), np.empty((0, 3))
    return rows[:, 0].astype(int), rows[:, 6].astype(int), rows[:, [4, 3, 2]].astype(float)


def add_swc(viewer, path, color: str = SWC_COLORS[0], name: str | None = None, width: float = 3.0):
    """Draw an SWC tree as one line per parent-child link (a napari vectors layer)."""
    ids, parents, zyx = read_swc_zyx(path)
    index = {int(i): k for k, i in enumerate(ids)}
    links = [(index[int(p)], k) for k, p in enumerate(parents) if int(p) in index]
    vectors = np.zeros((len(links), 2, 3))
    for row, (a, b) in enumerate(links):
        vectors[row, 0] = zyx[a]
        vectors[row, 1] = zyx[b] - zyx[a]  # napari vectors are (start, direction)
    return viewer.add_vectors(vectors, name=name or Path(path).stem, edge_color=color, edge_width=width,
                              vector_style="line")


def add_swc_radii(viewer, path, name: str | None = None, opacity: float = 0.35):
    """Draw an SWC's thickness: one ball per point, 2 x radius across, coloured by radius."""
    rows = np.loadtxt(path, comments="#", ndmin=2)
    zyx, radius = rows[:, [4, 3, 2]].astype(float), rows[:, 5].astype(float)
    return viewer.add_points(zyx, name=name or f"{Path(path).stem} radii", size=2 * radius,
                             features={"radius": radius}, face_color="radius", face_colormap="viridis",
                             border_width=0, opacity=opacity, shading="spherical",
                             face_contrast_limits=(0.0, 8.0))  # same colours for any file: 0 to 8 px


def side_by_side(viewer, mesh_layer) -> None:
    """Show the mesh in its own panel to the right of everything else, in napari's grid mode.

    The grid fills panels in layer-list order, ``stride`` layers per panel. With the
    mesh last, a stride of (number of layers - 1) puts the image (and mask, if any) in
    the first panel and the mesh alone in the second: two panels, never an empty one.
    All panels share one camera, so rotating or zooming one moves both.
    """
    layers = viewer.layers
    if layers.index(mesh_layer) != len(layers) - 1:
        layers.move(layers.index(mesh_layer), len(layers))
    viewer.grid.stride = max(1, len(layers) - 1)
    viewer.grid.shape = (1, 2)
    viewer.grid.enabled = True


def view(stack: np.ndarray, z_scale: float = 1.0, downsample: int = 1, show: bool = True,
         mask: np.ndarray | None = None, mesh: tuple[np.ndarray, np.ndarray] | None = None,
         split: bool = False, swcs: list | None = None, swc_radii: bool = False):
    """Open a napari window showing ``stack`` in 3D (plus optional mask and mesh); return the viewer.

    ``split`` (needs ``mesh``) shows the image and the mesh side by side; see ``side_by_side``.
    ``swcs`` are SWC paths drawn as lines; with ``split`` they join the image's panel.
    """
    if split and mesh is None:
        raise ValueError("side-by-side view needs a mesh")
    import napari  # imported here so the rest of the package works without the extra

    viewer = napari.Viewer(title="neuroimaging viz3d", ndisplay=3, show=show)
    add_stack(viewer, stack, z_scale=z_scale, downsample=downsample)
    if mask is not None:
        add_mask(viewer, mask, z_scale=z_scale, downsample=downsample)
    for i, swc in enumerate(swcs or []):
        if swc_radii:
            add_swc_radii(viewer, swc)
        add_swc(viewer, swc, color=SWC_COLORS[i % len(SWC_COLORS)])
    if mesh is not None:
        mesh_layer = add_mesh(viewer, *mesh)
        if split:
            side_by_side(viewer, mesh_layer)
    viewer.reset_view()
    return viewer


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tif", type=Path)
    parser.add_argument("--z-scale", type=float, default=1.0,
                        help="Z step / XY pixel size, for correct depth proportions")
    parser.add_argument("--downsample", type=int, default=1,
                        help="keep every Nth pixel in X and Y, for a lighter, faster view")
    parser.add_argument("--mask", type=Path, help="neuron mask TIFF (from neuroimaging.segment) to overlay")
    parser.add_argument("--mesh", type=Path, help="surface mesh .ply/.stl/.obj (from neuroimaging.mesh) to show")
    parser.add_argument("--side-by-side", action="store_true",
                        help="image (and mask) on the left, mesh on the right, one shared camera; needs --mesh")
    parser.add_argument("--swc", type=Path, action="append", default=[],
                        help="traced tree (SWC) to draw as lines; repeat for several")
    parser.add_argument("--swc-radii", action="store_true",
                        help="also draw each SWC's thickness (balls 2 x radius across, coloured by radius)")
    args = parser.parse_args(argv)
    if args.side_by_side and not args.mesh:
        parser.error("--side-by-side needs --mesh")

    import napari

    stack = load_stack(args.tif)
    mask = mesh = None
    if args.mask:
        mask = load_stack(args.mask).astype(bool)
        if mask.shape != stack.shape:
            parser.error(f"mask shape {mask.shape} does not match the stack {stack.shape}")
    if args.mesh:
        from neuroimaging.mesh import load_mesh_zyx

        mesh = load_mesh_zyx(args.mesh)
        print(f"mesh {len(mesh[0]):,} vertices, {len(mesh[1]):,} triangles (made with its own --z-scale)")
    print(f"stack {stack.shape} {stack.dtype}; opening napari viewer")
    view(stack, z_scale=args.z_scale, downsample=args.downsample, mask=mask, mesh=mesh,
         split=args.side_by_side, swcs=args.swc, swc_radii=args.swc_radii)
    napari.run()


if __name__ == "__main__":
    main()
