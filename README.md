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

# Tests
uv run --extra viz3d pytest
```

Add `--z-scale <Z step / XY pixel size>` to any of these once the voxel size is known.
The mesh (`outputs/neuron.ply`, `.stl`, `.obj`) also opens in Blender, ParaView or MeshLab.

See `docs/design.md` for details on the data, the design and the mask settings.
