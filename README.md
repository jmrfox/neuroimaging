# neuroimaging
Analysis of some neuroimaging data

## Quick start

```
# Flat 2D overview images, written to outputs/
uv run python -m neuroimaging.viz data/preprocessed_stitched.tif

# Interactive 3D viewer (napari desktop window)
uv run --extra viz3d python -m neuroimaging.viz3d data/preprocessed_stitched.tif

# Neuron mask and 3D surface mesh, written to outputs/ (about 4 minutes)
uv run python -m neuroimaging.pipeline data/preprocessed_stitched.tif

# Check them over the image in the 3D viewer
uv run --extra viz3d python -m neuroimaging.viz3d data/preprocessed_stitched.tif --mask outputs/mask.tif --mesh outputs/neuron.ply

# Same, with the image (and mask) and the mesh in two panels side by side, rotating together
uv run --extra viz3d python -m neuroimaging.viz3d data/preprocessed_stitched.tif --mask outputs/mask.tif --mesh outputs/neuron.ply --side-by-side

# Branching tree (SWC), traced two ways and compared, written to outputs/
uv run --extra trace python -m neuroimaging.trace
# kimimaro settings tuned for a cable model; every knob is an option (see --help and docs/design.md)

# Show the tracings over the image (repeat --swc for several; works with --side-by-side);
# several trees are drawn as lines, one colour each, to compare them
uv run --extra viz3d python -m neuroimaging.viz3d data/preprocessed_stitched.tif --swc outputs/pytube.swc --swc outputs/kimimaro.swc

# Check the tree by hand: delete wrong branches, add missed ones from PyTube's tracing.
# Click a branch (red = what goes), D delete, shift+click a cyan guide line, A add, U undo,
# S save (to outputs/neuron_cleaned.swc plus a .json log; the input is never overwritten),
# Esc clear. The panel on the right has the same as buttons, plus the live counts.
uv run --extra viz3d python -m neuroimaging.cleanup data/preprocessed_stitched.tif outputs/neuron.swc --guide outputs/pytube.swc

# Branch radii fitted to the image (for cable models), on the cleaned-up tree; writes
# outputs/neuron_cleaned_radii.swc plus a .json report (with totals over a range of blur values),
# per-point flags (.csv) and a radius-vs-distance plot; --raw finds where the camera saturated
uv run python -m neuroimaging.radii outputs/cleaned.tif outputs/neuron_cleaned.swc --raw data/preprocessed_stitched.tif
# ...and see it as a cable model: a tube along every branch, as wide as the fitted radii,
# coloured by radius (colour bar 0 to 8 px); the soma as a ball. The default for one SWC with radii.
uv run --extra viz3d python -m neuroimaging.viz3d data/preprocessed_stitched.tif --swc outputs/neuron_cleaned_radii.swc
# the same for the other cells, e.g.
uv run --extra viz3d python -m neuroimaging.viz3d data/cell2_2p_registered.tif --swc outputs/cell2_2p_registered/neuron_radii.swc
# other looks: --swc-style lines (thin lines) or --swc-style balls (a ball per point, the old
# --swc-radii, which still works); --tube-sides N for rounder or lighter tubes (default 10)

# Lower-resolution copies for cable models: same tree (every branch point and tip kept), points every
# 5, 10 and 20 px along each branch instead of every pixel; writes neuron_cleaned_radii_5px.swc etc. and a
# .json report (points, length, area, volume, how far the path moves). --d-lambda instead once the voxel size is known
uv run python -m neuroimaging.simplify outputs/neuron_cleaned_radii.swc --spacing 5 10 20

# Tests
uv run --extra viz3d --extra trace pytest
```

Add `--z-scale <Z step / XY pixel size>` to any of these once the voxel size is known.
The mesh (`outputs/neuron.ply`, `.stl`, `.obj`) also opens in Blender, ParaView or MeshLab.

See `docs/design.md` for details on the data, the design and the mask settings.
