# Design notes: visualizing and tracing neuron morphology

Status: draft, 2026-12-15. Built: first-look visualization, 3D viewer, neuron mask and
surface mesh (section 4). Next: SWC skeleton (section 5).

## 1. The data

`data/preprocessed_stitched.tif` (not in git; ~150 MB, from a colleague)

- A 3D stack of 101 depth slices, each 1468 × 525 pixels (axes Z, Y, X).
- One channel, 16-bit (brightness 0–65,535). Saved by ImageJ 1.54f.
- Shows **one neuron**: cell body right of centre (around x ≈ 1090, y ≈ 270, z ≈ 57).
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

## 4. Mask and surface mesh (built)

Plan decision D-3: build the mask and a surface mesh first, then the SWC skeleton in a
second pull request. Both need the same hard part: deciding which voxels are this
neuron (the **mask**).

### How to run

```
# everything in one go (about 2.5 minutes on the full stack)
uv run python -m neuroimaging.pipeline data/preprocessed_stitched.tif [--z-scale <Z step / XY pixel size>]

# or the two steps separately
uv run python -m neuroimaging.segment data/preprocessed_stitched.tif [options]
uv run python -m neuroimaging.mesh outputs/mask.tif [--z-scale ...]

# check the result: image, mask (green) and mesh (cyan) in one window
uv run --extra viz3d python -m neuroimaging.viz3d data/preprocessed_stitched.tif \
    --mask outputs/mask.tif --mesh outputs/neuron.ply
```

In the viewer, the eye icon next to each layer shows or hides it. Hide the mesh to
compare the mask with the image, or hide both image and mask to see the mesh alone.

To compare the image and the mesh directly, add `--side-by-side` (needs `--mesh`). The
window splits into two panels using napari's grid mode: the image on the left, with the
mask on top of it if `--mask` is given, and the mesh alone on the right. The panels
share one camera, so rotating or zooming either one moves both. Without the flag the
viewer shows everything in one panel as before.

Files in `outputs/` (not in git):

| File | What it is |
|---|---|
| `cleaned.tif` | The image after background flattening, uint16. 0 is background or padding; 1000 = one unit of background noise. Input for the SWC tracer in the next step. |
| `tubeness.tif` | The tube filter's response, float32. |
| `mask.tif` | The neuron: 1 inside, 0 outside, uint8. |
| `segment.json` | Every parameter used, the seed point and summary numbers. |
| `neuron.ply`, `.stl`, `.obj` | The surface mesh. Coordinates are (x, y, z) in XY-pixel units, z multiplied by `--z-scale`. Opens in Blender, ParaView or MeshLab. |
| `neuron.json` | Mesh size and closedness. |

### What `neuroimaging.segment` does

1. **Valid-data mask.** Voxels that are exactly 0 are padding and are ignored everywhere.
2. **Tiles from the padding layout.** Each stitched tile covers its own range of slices,
   so columns with the same first and last valid slice belong to the same tile. On this
   stack that finds 5 regions: 3 tiles plus 2 overlap strips. Ragged edges under 2000
   columns are merged into their nearest region.
3. **Background flattening.** Inside each tile, each slice is cut into 64-pixel blocks.
   In each block the background is the median and the noise is the median absolute
   deviation (a robust measure of spread). Both are blended smoothly across the tile,
   then subtracted and divided out. The result is in "noise units". Blocks never mix
   two tiles, so the brightness steps at seams disappear instead of being smeared.
   One noise level per whole tile and slice was tried first and was not enough: the
   middle tile is much grainier on its left side, and that grain came through as a web
   of false branches.
4. **Tubeness** (scikit-image's Sato filter) at scales 1, 2 and 3 pixels (about the
   branch radius). It is computed in overlapping blocks on 8 threads; the result is the
   same as one big call. With `--z-scale` other than 1, Z is resampled to cubic voxels
   first so a tube looks the same in every direction.
5. **Hysteresis threshold** on the tubeness, valid voxels only. A voxel is kept if its
   tubeness is above the *low* threshold and it connects to voxels above the *high*
   threshold. Thresholds are percentiles of the tubeness over valid voxels: low 97,
   high 99.5. The low one matters most (see below).
6. **Cell body.** The tube filter scores blobs low, so the body is added separately.
   The seed is the brightest point after a wide blur of the background-subtracted image
   (auto-found at z 57, y 271, x 1094). The body is the blob around it that stays above
   40% of the seed's blurred brightness. Override the seed with `--seed Z Y X`.
7. **Keep the piece with the cell body** (pieces touching at edges or corners count as
   connected), drop specks under 64 voxels, fill enclosed holes up to 64 voxels.

Parameters: `--sigmas`, `--low-pct`, `--high-pct`, `--seed`, `--soma-frac`,
`--min-object`, `--max-hole`, `--z-scale`. Each run prints what it chose.

### What `neuroimaging.mesh` does

1. Blur the 0/1 mask slightly (0.7 voxel) and pad it with zeros so every surface closes.
2. Marching cubes at level 0.35 with `spacing=(z_scale, 1, 1)`. The level sits below
   the usual 0.5 because at 0.5 the blur cuts one-voxel necks, splitting ~40 small
   pieces off the cell. At 0.35 they stay joined; the surface sits ~0.15 px further out.
3. Taubin smoothing (10 rounds). Unlike plain averaging, it does not shrink thin branches.
4. Quadric decimation to 300,000 triangles (`--faces`), using trimesh with
   fast-simplification (both install from ready-built packages on Windows).
5. Make it one closed surface. Enclosed cavities are filled before meshing, only the
   largest connected piece is kept (`--keep-all-pieces` keeps every piece), and
   MeshFix (`pymeshfix`) closes the few open or tangled edges that decimation leaves.
   Before this step the saved mesh had 10 pieces and was not closed. None of the 9
   extra pieces was a cavity: 2 were bits of mask touching the cell only at a corner,
   3 were thin tips that decimation pinched off, and 4 were stray single triangles.
   Dropping them removes about 1,250 of 300,000 triangles.

### Results on the real stack (default settings, `--z-scale 1`)

Measured on 2026-12-15 (16-core Windows PC, 64 GB):

- **Runtime:** about 2.5 minutes in all: 11 s flattening, 2 min tubeness, 10 s mask,
  10 s mesh.
- **Tiles:** 5 regions found (3 tiles and 2 overlap strips).
- **Cell body seed:** auto-found at (z 57, y 271, x 1094).
- **Mask:** 1,050,961 voxels, 2.0% of the valid voxels. Before keeping the cell's
  piece there were 110 separate pieces; the kept one holds 76% of all candidate voxels.
- **Mesh:** 149,162 points and 298,748 triangles; `.ply` 5.7 MB, `.obj` 12 MB, `.stl`
  15 MB. One piece, fully closed (watertight). About 17 s.

What works:
- The main dendrite tree left of the cell body and most branches right of it are in
  the mask, including faint stretches that hysteresis bridged.
- Tile seams are not picked up as lines, and padding is never in the mask.
- The overexposed cell body is filled in as one solid blob.

Where it falls short (check these in the viewer):
- **Branches not kept.** The bright branches in the top-right corner (above and right
  of the cell body) are left out. In the top view they don't touch this cell, so they
  may belong to another neuron, or the link may be a gap. A very bright, thick segment
  just left of the seam at x ≈ 967, below the main trunk, is also left out, likely for
  the same reason.
- **Other cells' branches kept.** In the left tile, a few branches running to the
  bottom-left edge are probably from neighbouring cells that touch this one's branches.
- **Possible seam artifact.** At the seam at x ≈ 967, a short stretch of mask runs
  right along the seam line above the trunk. It may be a real branch, or the seam.
- **Thickness.** Branch outlines are about 1 pixel fatter than they look (blur in the
  image plus the 0.35 mesh level), and spines merge into a bumpy outline.
- **Depth scale unknown.** With `--z-scale 1` the cell looks flatter than it is.

### Trying other thresholds

| Low threshold (percentile) | Pieces before keeping one | Mask (% of valid voxels) | What changes |
|---|---|---|---|
| 96 | 88 | 2.6% | More neighbouring-cell branches join in the left tile |
| **97 (default)** | 110 | 2.0% | Best balance |
| 98 | 153 | 1.1% | The lower-right dendrites break off at the cell body and are lost |

Raising the high threshold from 99.5 to 99.8 did not change the kept piece.

## 5. Next: SWC skeleton (second pull request)

PyTube traces `outputs/cleaned.tif`, not the raw file, so its automatic threshold is
not thrown off by the padding. kimimaro skeletonizes `outputs/mask.tif` as a second
opinion. `segment.json` gives both the cell-body seed point.

## 6. Next steps

- [ ] Get voxel size and stitching details from the colleague.
- [ ] Trace a reference in SNT.
- [x] Prototype option A up to the mask and mesh.
- [ ] SWC skeleton (PyTube, kimimaro cross-check).
