# neuroimaging
Analysis of some neuroimaging data

## Quick start

```
# Flat 2D overview images, written to outputs/
uv run python -m neuroimaging.viz data/preprocessed_stitched.tif

# Interactive 3D viewer (napari desktop window)
uv run --extra viz3d python -m neuroimaging.viz3d data/preprocessed_stitched.tif

# Neuron mask and 3D surface mesh, written to outputs/ (2-3 minutes)
uv run python -m neuroimaging.pipeline data/preprocessed_stitched.tif

# Check them over the image in the 3D viewer
uv run --extra viz3d python -m neuroimaging.viz3d data/preprocessed_stitched.tif --mask outputs/mask.tif --mesh outputs/neuron.ply

# Same, with the image (and mask) and the mesh in two panels side by side, rotating together
uv run --extra viz3d python -m neuroimaging.viz3d data/preprocessed_stitched.tif --mask outputs/mask.tif --mesh outputs/neuron.ply --side-by-side

# Branching tree (SWC), traced two ways and compared, written to outputs/
uv run --extra trace python -m neuroimaging.trace
# kimimaro settings tuned for a cable model; every knob is an option (see --help and docs/design.md)

# Show the tracings over the image (repeat --swc for several; works with --side-by-side)
uv run --extra viz3d python -m neuroimaging.viz3d data/preprocessed_stitched.tif --swc outputs/pytube.swc --swc outputs/kimimaro.swc

# Tests
uv run --extra viz3d --extra trace pytest
```

Add `--z-scale <Z step / XY pixel size>` to any of these once the voxel size is known.
The mesh (`outputs/neuron.ply`, `.stl`, `.obj`) also opens in Blender, ParaView or MeshLab.

See `docs/design.md` for details on the data, the design and the mask settings.
