# neuroimaging
Analysis of some neuroimaging data

## Quick start

```
# Flat 2D overview images, written to outputs/
uv run python -m neuroimaging.viz data/preprocessed_stitched.tif

# Interactive 3D viewer (napari desktop window)
uv run --extra viz3d python -m neuroimaging.viz3d data/preprocessed_stitched.tif

# Tests
uv run --extra viz3d pytest
```

See `docs/design.md` for details on the data and the design.
