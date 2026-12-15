# Design notes: visualizing and tracing neuron morphology

Status: draft, 2026-12-15. Nothing beyond the first-look visualization is built yet.

## 1. The data

`data/preprocessed_stitched.tif` (not in git; ~150 MB, from a colleague)

- A 3D stack of 101 depth slices, each 1468 × 525 pixels (axes Z, Y, X).
- One channel, 16-bit (brightness 0–65,535). Saved by ImageJ 1.54f.
- Shows **one neuron**: cell body right of centre (around x ≈ 1050, y ≈ 250, z ≈ 50).
  Many branches run to the left and look spiny, so it may be a pyramidal neuron
  (to be confirmed).

### Known issues and open questions for the colleague

| Issue | What we see | Why it matters | Ask / action |
|---|---|---|---|
| No physical scale | The file stores no pixel size or slice spacing | Lengths can't be given in µm, and side views have the wrong proportions | Ask for XY pixel size and Z step |
| Tiles cover different depths | It was stitched from ~4 tiles. Only one tile has data at all 101 slices; the others have ~50–70. About 34% of voxels are exactly 0 (padding) | Zeros must be treated as "no data", not as dark tissue | Ask whether the height offsets between tiles are real tissue tilt or a stitching error |
| Saturation | ~0.2% of voxels sit at the 65,535 maximum, mostly near the cell body | Detail lost there; the cell body outline will be unreliable | Note it; ask if a lower-gain acquisition exists |
| Tile seams | Background brightness and sharpness change at tile edges | Simple threshold-based methods may pick up the edges as structure | Consider per-tile background correction before tracing |
| Neighbouring cells | The left tile contains processes from other neurons | A tracer must keep only branches connected to this cell body | Seed tracing from the cell body; keep only the connected part |

## 2. Visualization (done)

`src/neuroimaging/viz.py`, run with:

```
uv run python -m neuroimaging.viz data/preprocessed_stitched.tif [--z-scale <Z step / XY pixel size>]
```

Writes to `outputs/` (not in git):

1. `01_orthogonal_mips.png`: maximum intensity projections (each pixel is the brightest
   value along the line of sight) from the top and two sides.
2. `02_depth_coded_mip.png`: top view where colour encodes the depth of the brightest voxel.
   This tells apart branches that cross in the flat view but sit at different depths.
3. `03_slice_montage.png`: 16 evenly spaced individual slices.
4. `04_diagnostics.png`: intensity histogram, brightness by depth, and a coverage map
   showing the stitched tile layout.

Design choices:
- The display range is set from percentiles of **non-zero** voxels only, so the
  stitching padding does not wash out the background.
- A gamma of 0.6 lifts faint thin branches without blowing out the bright ones.

### 3D viewer

`src/neuroimaging/viz3d.py` opens the stack in **napari**, a desktop viewer for 3D images:

```
uv run --extra viz3d python -m neuroimaging.viz3d data/preprocessed_stitched.tif [--z-scale <Z step / XY pixel size>] [--downsample N]
```

- napari is large (it brings its own Qt window toolkit), so it is an optional extra
  (`viz3d`) rather than a core dependency; `--extra viz3d` installs it on first run.
- The window starts in 3D with a maximum intensity projection (each screen pixel shows
  the brightest voxel along its line of sight) and the `magma` colour map. Drag to
  rotate, scroll to zoom. The 2D/3D button at the bottom left switches to single
  slices, with a slider to step through Z.
- Same display choices as the PNGs: range from non-zero voxels only, gamma 0.6.
- `--z-scale` has the same meaning as above. At the default of 1 the stack looks very
  thin from the side (101 slices against 1468 × 525 pixels) until the real ratio is known.
- `--downsample N` keeps every Nth pixel in X and Y for a lighter, faster view.

## 3. Automatic morphology tracing: options

Goal: turn the image into a branching skeleton (3D points with parent–child links),
saved as an **SWC** file, the standard neuron-shape format. From that we can measure
total branch length, number of branch points and branch order, and run a **Sholl
analysis** (count branch crossings on spheres of growing radius around the cell body).

| Option | How it works | Pros | Cons |
|---|---|---|---|
| **A. Python pipeline** | Tubeness filter (Sato / Frangi / Meijering in scikit-image), then threshold, keep the component connected to the cell body, 3D skeletonize, build a branch graph with `skan`, export SWC | Scripted, repeatable, lives in this repo, scales to many cells | Gaps in faint branches break the tree; crossing branches may merge; needs tuning |
| **B. SNT (Fiji plugin)** | Semi-automatic tracing from the cell body, plus an automatic mode; built-in Sholl and morphometry | Field standard, trusted; mistakes are easy to fix by hand | Mostly interactive; scripting via PyImageJ is awkward on Windows |
| **C. Dedicated automatic tracers** (APP2 in Vaa3D, neuTube) | Algorithms built to trace neurons outward from the cell body | Usually bridge gaps better than A | Separate desktop tools, mixed Windows support, parameter tuning |
| **D. Deep learning** (e.g. nnU-Net) | Train a neuron-vs-background segmentation model, then skeletonize | Best for very noisy data or large numbers of cells | Needs hand-labelled training data; overkill for one or a few cells |

### Recommendation

Start with **A**, and use **B** to make a hand-checked reference tracing of this cell
to judge it against. If A is close to the reference, keep it as the repeatable pipeline.
If it struggles with gaps or tile seams, try **C**. Consider **D** only if the project grows
to many cells.

### Sketch of option A

1. Load the stack; build a mask of valid (non-padding) voxels.
2. Optional: per-tile background flattening to remove seams.
3. Rescale Z to make voxels cubic (needs the real voxel size).
4. Tubeness filter at a few scales matched to branch thickness.
5. Threshold (Otsu or hysteresis), restricted to valid voxels.
6. Keep the connected component that contains the cell body (seed point or brightest blob).
7. 3D skeletonize (`skimage.morphology.skeletonize`), then build the graph with `skan`.
8. Prune short spurs; root the tree at the cell body; export SWC.
9. Measure with NeuroM or similar (lengths, branch points, Sholl) and overlay the
   skeleton on the depth-coded projection to check it by eye.

### Evaluation

- Compare against the SNT reference: total length, branch-point count, Sholl profile,
  and a point-wise distance between the two skeletons.
- Check visually on the depth-coded view that branches at different depths are not joined.

## 4. Next steps

- [ ] Get voxel size and stitching details from the colleague.
- [ ] Trace a reference in SNT.
- [ ] Prototype option A.
