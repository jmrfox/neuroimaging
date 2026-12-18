# Design notes: visualizing and tracing neuron morphology

Status: draft, 2026-12-15. Built: first-look visualization, 3D viewer, neuron mask and
surface mesh (section 4), SWC skeleton (section 5), hand clean-up (section 6), branch radii (section 7).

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

#### SWC trees as cables (2026-12-17)

`--swc <file>` draws a traced tree over the image, in one of three styles (`--swc-style`):

| Style | What it draws | Default when |
|---|---|---|
| `cable` | A tube (truncated cone) along every parent-child link, as wide as the SWC radii, shaded and coloured by radius (viridis, colour bar top right, fixed 0 to 8 px so colours mean the same in every file); the soma (type 1) as a ball of its radius. The centre line comes along as a hidden lines layer. | one SWC whose radii vary |
| `lines` | One line per link, one colour per file (yellow, magenta, orange, white) | several SWCs (they are there to be compared, and colour by radius cannot tell trees apart), or equal radii |
| `balls` | The lines plus a semi-transparent ball 2 x radius across at every point | never; `--swc-radii` still means this |

The cable view replaced balls as the way to look at fitted radii: the balls overlapped
into blobs and showed points, not a cable model. The terminal prints each file's radius
range and the colour range. Both coordinate systems already agree: the SWC holds x, y, z
in full-resolution XY pixels with z multiplied by the tracing z-scale, the image layer is
scaled by `(z-scale, downsample, downsample)`, so tubes sit on the dendrites at any
`--downsample`, and at any `--z-scale` that matches the one used for tracing (as for the lines).

The mesh is built by `neuroimaging.cable.cable_mesh` (numpy only, tested without napari):

- a ring of `--tube-sides` vertices (default 10) at every point, perpendicular to the path
  and as wide as the point's radius; along an unbranched run, links share these rings, so
  the tube is one closed sleeve;
- ring frames are carried from parent to child by parallel transport, so the tube does
  not twist; ring directions are averaged with their neighbours' 4 times along each run,
  because 1 px steps that wobble by half a pixel tilt a 15 px wide ring enough to cut
  through the next one (ridges on the thick trunk by the soma);
- a link leaving a branch point starts with its own ring of the branch point's radius;
  a link leaving the soma starts with its own radius, inside the soma ball; balls of the
  point's radius close branch points, tips and an open root, so there are no gaps.

The stitched cell's fitted tree (16,836 points) becomes 188k vertices and 368k triangles
in under a second.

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
# everything in one go (about 4 minutes on the full stack; section 8, "Runtime")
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
| `cleaned.tif` | The image after background flattening, uint16. 0 is background or padding; 1000 = one unit of background noise (fewer if the brightest voxel would clip at 65535; `segment.json` has the value used, `cleaned_units_per_noise`). Input for the SWC tracer in the next step. |
| `tubeness.tif` | The tube filter's response, float32. |
| `mask.tif` | The neuron: 1 inside, 0 outside, uint8. |
| `segment.json` | Every parameter used, the seed point and summary numbers. |
| `neuron.ply`, `.stl`, `.obj` | The surface mesh. Coordinates are (x, y, z) in XY-pixel units, z multiplied by `--z-scale`. Opens in Blender, ParaView or MeshLab. |
| `neuron.json` | Mesh size and closedness. |

### What `neuroimaging.segment` does

1. **Valid-data mask.** Voxels that are exactly 0 are padding and are ignored everywhere.
   Negative voxels are data: a background-subtracted float stack has its background around 0.
2. **Tiles from the padding layout.** Each stitched tile covers its own range of slices,
   so columns with the same first and last valid slice belong to the same tile. On this
   stack that finds 5 regions: 3 tiles plus 2 overlap strips. Ragged edges under 2000
   columns are merged into their nearest region. Registration can tilt a stack, so that
   its padding grows one slice at a time across the image; regions linked by such
   one-slice steps are one tile. (Read as separate tiles, cell2's tilt gave 29 thin
   diagonal stripes instead of 3 tiles; the stitched stack's 5 are unaffected.) Two
   regions join only if their own ranges are at most 2 slices apart (2: a step narrower
   than 2000 columns can sit between two large ones, as in cell4). A ragged seam between
   two real tiles can form a ladder of one-slice steps through small regions, but the
   tiles at its ends are many slices apart, so it does not join them. `segment.json`
   lists every join (`tile_joins`, with each part's first and last slice) and every
   refused link (`tile_joins_refused`); `tiles_before_join` is the count before joining.
   Ranges one slice apart are joined even if they are two real tiles: from the padding
   alone they look exactly like a tilt step.
3. **Background flattening.** Inside each tile, each slice is cut into 64-pixel blocks.
   In each block the background is the median and the noise is the median absolute
   deviation (a robust measure of spread), measured again after dropping voxels more
   than 3 noise spreads above the background until none are left to drop. Without that,
   a block packed with dendrites counted the cell as noise (3 to 9 times too high at the
   gap in cell2), and dividing by it dimmed real branches until the mask broke there.
   Both are blended smoothly across the tile, then subtracted and divided out. The
   result is in "noise units". Blocks never mix two tiles, so the brightness steps at
   seams disappear instead of being smeared.
   One noise level per whole tile and slice was tried first and was not enough: the
   middle tile is much grainier on its left side, and that grain came through as a web
   of false branches.
4. **Tubeness** (scikit-image's Sato filter) at scales 1, 2 and 3 pixels (about the
   branch radius). For the filter only, padding is filled with the mirror image of the
   data beside it, so a branch on the padding edge is not cut by a step to 0. Copying
   the nearest value instead would stretch the branch into a sheet, and the filter (the
   geometric mean of the two strongest curvatures) gives a sheet almost nothing.
   Padding stays out of the thresholds, the mask and `cleaned.tif`. The fill finds each
   padding voxel's nearest valid voxel with a distance transform over the whole stack,
   single-threaded; its time is logged and saved as `fill_padding_seconds`. The filter
   is computed in overlapping blocks on 8 threads; the result is the same as one big
   call. With `--z-scale` other than 1, Z is resampled to cubic voxels first so a tube
   looks the same in every direction.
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

Measured on 2026-12-15 (16-core Windows PC, 64 GB), before the segmentation fix of 2026-12-17
(section 8), which changes these numbers and keeps the top-right branches:

- **Runtime:** about 2.5 minutes in all: 11 s flattening, 2 min tubeness, 10 s mask,
  10 s mesh. The fix adds about 1.5 minutes (section 8, "Runtime").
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

## 5. SWC skeleton (built)

Step C of the plan: turn the neuron into a branching tree (an **SWC** file: one line
per point, with its position, radius and parent point), rooted at the cell body, traced
two independent ways so they can check each other.

### How to run

```
# after neuroimaging.pipeline (needs outputs/cleaned.tif, mask.tif, segment.json); about 6.5 minutes
uv run --extra trace python -m neuroimaging.trace [--z-scale <Z step / XY pixel size>]

# draw tracings over the image; repeat --swc for several (yellow, magenta, orange, white)
uv run --extra viz3d python -m neuroimaging.viz3d data/preprocessed_stitched.tif \
    --swc outputs/pytube.swc --swc outputs/kimimaro.swc
# with the mesh beside it: the tracings join the image's panel
uv run --extra viz3d python -m neuroimaging.viz3d data/preprocessed_stitched.tif \
    --swc outputs/neuron.swc --mesh outputs/neuron.ply --side-by-side
```

Files in `outputs/`: `pytube_raw.swc` and `kimimaro_raw.swc` (straight from each tracer),
`pytube.swc` and `kimimaro.swc` (cleaned trees), `neuron.swc` (a copy of the main one),
`sholl.png` and `trace.json` (measurements, comparison, settings, timings). Coordinates
are (x, y, z) in XY pixels with z multiplied by `--z-scale`, the same as the mesh.

### The two tracers

- **PyTube** (main tracer in the plan; Bioinformatics 2026, a Python version of
  neuTube) follows bright tubes in `cleaned.tif`. It is not on PyPI (the name `pytube`
  there is an unrelated YouTube downloader), and it needs numpy < 2 and scipy < 1.15,
  which clash with this project. So it runs in its own isolated environment through
  `uvx`, pinned to one commit of its GitHub repository, and built on first use (about
  40 s; needs the Visual Studio C++ compiler on Windows, which this machine has). Its
  `pyneutube-trace` command exits with an error status even on success (its `main()`
  returns an object), so the wrapper calls `main()` directly. PyTube has no voxel-size
  setting, so for `--z-scale` other than 1 the image is stretched in Z first.
- **kimimaro** (cross-check) skeletonizes `mask.tif` with the TEASAR method: it walks
  along the middle of the mask from a root and adds the longest path to an untouched
  part, again and again. After each path it blanks a tube of radius `--teasar-scale` x
  (local radius) + `--teasar-const` px around it; only parts sticking out of that tube
  start new branches. Defaults 3 and 15 (see "Tuning for a cable model" below).

### Clean-up (navis), the same for both

Keep only the tree touching the cell body (PyTube also traces other cells and noise as
separate trees), root it at the point nearest the seed from `segment.json`, prune tip
branches shorter than 3 x the radius of the branch they leave (`--rel-prune`, repeated
until nothing changes; `--prune` adds a fixed minimum in px, off by default; with
`--rel-prune 0` it is the old fixed cut at 20 px), smooth positions along
branches over 5 points (`--smooth`; takes out voxel-step zig-zags that add false
length), and renumber points 1..N with every parent before its children. The tips
removed by pruning are counted per remaining unbranched stretch of the tree and saved
in `trace.json` (`segments`: SWC node ids at each end, length, count).

### Results on the real stack (`--z-scale 1`, defaults, 2026-12-16)

Before the segmentation fix of 2026-12-17; section 8 has the numbers after it.

| | PyTube on cleaned.tif | kimimaro on mask.tif |
|---|---|---|
| Time | 2.3 min | 0.8 min |
| Total branch length ("cable") | 36,600 px | 19,100 px |
| Branch points | 253 | 148 |
| Tips | 281 | 150 |
| Typical tip-branch length (median) | | 59 px |
| Separate trees in its raw output | 11 (94% of the cable is in the cell's tree) | 1 |
| Root distance from the seed | 4.2 px | 1.0 px |
| Share of its cable within 5 px of the other tracing | 49% | 93% |

Lengths are in pixels until the voxel size is known. The first version of this PR
(kimimaro scale 1.5, const 4, fixed 20 px prune) gave kimimaro 21,300 px, 284 branch
points and 286 tips, many of them spine-sized stubs.

The Sholl profiles (branch crossings on spheres of growing radius around the cell
body, `sholl.png`) have the same shape: a peak at about 230 to 240 px from the cell
body, a second bump near 1,000 px. PyTube's curve sits higher throughout, by its extra
cable.

**Where they agree.** Nearly all of kimimaro's tree (93%) lies along PyTube's: the main
dendrites, the cell body and the right-side branches are traced the same way by both.

**Where they differ, and what is wrong with each:**

- *PyTube finds branches the mask missed.* It traces the bright branches in the
  top-right corner of the right tile, which the mask (and so kimimaro) leaves out.
- *PyTube also traces things it should not.* Only 56% of its cable lies inside the
  mask (allowing 2 px). The rest mixes real missed branches with:
  - false joins: short bridges between neighbouring parallel branches (clear in the
    top-right close-up);
  - the beaded fibre of another cell in the top-left of the left tile, which it
    attaches to the tree;
  - long lines through dark areas, some on faint fibres, some on what looks like noise.
- *kimimaro inherits the mask's errors*: it misses the top-right branches and keeps the
  neighbouring-cell branches the mask kept in the bottom-left of the left tile.

**Main SWC: kimimaro** (`neuron.swc`; `--main pytube` switches). Its errors are the
mask's, which are known and visible in the viewer, and almost all of it is confirmed
by PyTube. PyTube's extra 40% of cable cannot be separated into real and false parts
without a hand-checked reference, so its totals and Sholl counts would be inflated by
an unknown amount. PyTube is the better guide to *where the mask is missing branches*.

### Tuning kimimaro for a cable model (decision D-5)

The tree is meant for a cable model, so a tip should be the end of a real dendrite. Spines
and surface lumps are not branches; a cable model folds them into a "spine factor" on
the membrane area of the branch they sit on. The first settings made a branch out of
anything sticking out about 1.5 radii + 4 px, which is spine-sized.

Sweep on the real stack: 14 kimimaro runs (scale 1.5 to 6, const 4 to 30 px, kimimaro's
cell-body handling on or off, mask smoothing on or off), each pruned four ways. The
table, contact sheets and full notes are in the comparison page (not in the repo; built
by `.pane/scratch/sweep_*.py` in the working copy). Main rows, pruned at 3 x radius:

| kimimaro setting | Tips | Branch points | Cable (px) | Tip branches < 20 px | Share of PyTube's tree covered |
|---|---|---|---|---|---|
| scale 1.5, const 4 (old) | 445 | 441 | 24,222 | 64% | 56% |
| scale 3, const 4 | 242 | 240 | 21,361 | 33% | 54% |
| **scale 3, const 15 (new default)** | **150** | **148** | **19,094** | **11%** | **50%** |
| scale 4.5, const 15 | 140 | 138 | 18,615 | 10% | 48% |
| scale 6, const 15 | 126 | 124 | 17,859 | 8% | 47% |
| scale 4.5, const 30 | 113 | 111 | 17,084 | 9% | 45% |
| scale 3, const 15, mask smoothed | 114 | 112 | 16,278 | 8% | 43% |

- **Spacing settings are the main lever.** Pruning by thickness cannot rescue the old
  setting (445 tips), because 3 x radius is only 3 to 6 px on thin dendrites. Scale 3,
  const 15 is the gentlest setting that clears spine-sized stubs; larger values start
  dropping real side branches (less of PyTube's tree covered).
- **Pruning relative to thickness** (`prune_relative`): a tip branch is measured from
  its parent's centre line, so a bump on a thick dendrite looks longer than the same
  bump on a thin one; comparing with the parent's radius treats both the same. k = 2,
  3, 4 gave 170, 150, 144 tips; a 5 px minimum on top changed nothing, so it is off.
- **kimimaro's cell-body handling: off.** It switches on where the mask is at least
  6 px deep (dendrites here reach about 5.5 px, the cell body about 8) and blanks a ball
  of 1.5 x depth + 3 px (about 15 px, the size of the bright cell body). On this cell it
  joined 5 to 7 distant pieces straight to the cell body with links up to 1,030 px long,
  adding 2,500 to 2,800 px of length that is not there. Without it the cell body is
  already clean at scale 3, const 15. Kept as `--soma`.
- **Mask smoothing: off.** Blurring (sigma 1 px) and re-thresholding shrank the mask by
  9% and cut 15% of the cable, including real thin branch ends. Kept as `--mask-smooth`.
- **Spine counts are an undercount.** At the new settings kimimaro never starts a path
  into most spines, so only 92 bumps are trimmed and counted (at most 7 on one branch). A
  spine factor needs another measure, for example the mask volume of each branch beyond
  a smooth tube of its radius.

**Radius bias.** At 400 points along the dendrites (away from branch points), I took the
image brightness across the branch and halved the width where it is above half its
peak. The mask is about 0.75 px wider than that on each side. The SWC radius, however, is
the distance from the centre line to the *nearest* mask edge in 3D, which includes the
shallower depth direction. So it is about 1.1 px too small on thin dendrites (2.0
against 2.9 px), about right on medium ones (3 px), and about 0.8 px too large on thick
ones (3.7 px). Radii also come in whole-pixel steps, and microscope blur widens thin
branches in the image. A 1 px error on a 2 px radius changes membrane area by about
half and resistance along the branch about two-fold, so radii need a proper fit (after
the voxel size is known) before modelling. Not fixed here.

### Next

A hand-traced reference (with the clean-up tool below, or SNT) would settle which of
PyTube's extra branches are real. Restricting PyTube's tree to the mask plus the branches
it adds at mask tips would combine the strengths of both, but that is a separate step.

## 6. Hand clean-up of the SWC (built, decision D-6)

Automatic tracing plus a quick check by hand is the usual practice for single cells. The
clean-up tool is that check: the tuned kimimaro tree is structurally good but still has
neighbouring cells' branches and misses some branches PyTube reaches. A tree checked by
hand also serves as a reference for scoring the automatic tracers later.

```
uv run --extra viz3d python -m neuroimaging.cleanup data/preprocessed_stitched.tif outputs/neuron.swc \
    --guide outputs/pytube.swc [--mask outputs/mask.tif] [--out outputs/neuron_cleaned.swc]
```

The tree is yellow over the image, the guide (PyTube) thin cyan. A *branch* is an
unbranched stretch, from a branch point (or the cell body) to the next branch point or tip.

| Do | How |
|---|---|
| Select a branch | click it: it turns red with everything beyond it (further from the cell body); the panel says how much a delete removes |
| Delete it and all beyond it | D (or Delete, Backspace) |
| Select a guide branch | shift + click a cyan line: it turns green, with the link it would get |
| Add it to the tree | A: attached at the tree point nearest to where it leaves the tree; parts lying on the tree already are skipped |
| Undo | U (or Ctrl+Z), any number of steps |
| Save | S: a valid SWC (ids 1..N, cell body first, parents before children) and a JSON log of the edits beside it |
| Clear the selection | Escape |

The same actions are buttons in the panel on the right, which also shows tips, branch
points, total length and edits (with the starting values), and "not saved" until saved.
The input is never overwritten, and the cell body cannot be deleted.

Design: the editing logic (`swc_edit.py`) has no napari in it and is tested on its own;
`cleanup.py` only draws, picks and binds keys. A click is turned into a line through the
3D view (napari gives the click's position and viewing direction); the tree point nearest
that line, within `--pick-tol` px (default 6), is picked, and among points about equally
close, the one nearest the viewer. A click that moves is a rotation, not a pick.

Limits:
- A guide branch can be added only if it comes within `--max-gap` px (default 15) of the
  tree. PyTube's tracing is itself broken into pieces with gaps, so a long missed branch
  is added piece by piece outward, and pieces beyond the gap need a larger `--max-gap`.
- Added branches take PyTube's positions and radii as they are; deleting is per branch
  (to shorten a branch, delete it and add the right part from the guide).
- The keys belong to the window, but in napari the selected layer's own keys come
  first: the tool starts with its "tree" layer selected. The mask layer, if selected,
  uses Ctrl+Z for its own undo; U still works.

Checked on the real stack (2026-12-16) with real mouse clicks and key presses: one click
selected the bottom-left neighbour cluster (branch 959: 1,965 px, 13 tips, including a
line to the image's bottom edge), D deleted it; a delete then U restored it exactly; two
PyTube branches in the top-right of the right tile (138 and 42 px) were added with
shift + click and A; S saved. Result: 139 tips, 137 branch points, 17,310 px (from 150,
149, 19,094), reloaded in navis and `viz3d --swc`. The lines reaching the bottom edge in
the middle of the left tile were left alone: they may be this cell's dendrites leaving
the imaged volume, which only a person can judge.

## 7. Branch radii from the image (built, decision D-9)

The radii from tracing are the 3D distance from the centre line to the nearest mask
edge. The stack is shallow in Z, so that edge is often above or below the branch rather
than beside it. Cable models depend strongly on the radius: membrane area grows with it,
and resistance along a branch with 1 / radius squared. So `neuroimaging.radii` measures
it again, sideways in XY, from the image.

```
# best after the hand clean-up (section 6): neighbours' thick branches would skew it
uv run python -m neuroimaging.radii outputs/cleaned.tif outputs/neuron_cleaned.swc \
    --raw data/preprocessed_stitched.tif
#   -> outputs/neuron_cleaned_radii.swc, .json report, _points.csv flags, _vs_distance.png
#      (about 17 minutes with the blur range; --no-range for one blur value, about 8)
uv run --extra viz3d python -m neuroimaging.viz3d data/preprocessed_stitched.tif \
    --swc outputs/neuron_cleaned_radii.swc --swc-radii      # balls 2 x radius across, coloured by radius
```

**How.** At each point of the tree:
1. Take the branch direction in XY from the points a few steps up and down the tree.
2. Sample the brightness along a line across the branch, in the in-focus plane (the
   brightest of the slices within 1 of the point, `--z-window`).
3. Keep only the part from the central peak out to the first dip on each side, so a
   neighbour beyond the dip is ignored. If one side merges with a neighbour, use the
   other side, mirrored.
4. Fit a model: a round branch of radius R, blurred sideways by the microscope, plus a
   background level. **Where the camera saturated** (`--raw`: the source stack reaches
   its maximum, 65535, there), or where the top is flat and a clipped model fits much
   better, the model is cut off at the observed ceiling, so only the flanks below it
   set the radius. A plain fit reads a clipped top as a wider branch: on synthetic
   tubes clipped at 60% of their peak it overestimates by about 1.7 px; the clipped fit
   is within 0.2 px.

Points within 8 px of a branch point, or within 1.5 x the cell body's radius of the
root, are not fitted: the line across would also cut the sister branch or the cell body.
Radii are then smoothed along each unbranched stretch (a running median over about
15 px), and gaps are filled from the stretch (at a branch's start, from the branch's own
first values). **Around each branch point** no radius may exceed the parent branch's
radius just upstream (the median over 10 to 30 px before the branch point), over 20 px
downstream: sister branches that part at a shallow angle stay within the blur of each
other for a while and would read as one wide branch.

**Resolution limit.** A branch's profile only gets measurably wider than the blur once
its radius is about 0.75 x the blur sigma (there, the width at half brightness is 10%
over that of the blur alone): 1.73 px at the default blur. Below it, the fitted value is
noise, so those points are flagged in `_points.csv` and reported at the limit.

**The cell body** gets the radius of a disc with its area in XY: its edge along 72 rays
from the root, at half-way between the background and the cell body's own brightness.
Rays that run out along a dendrite (longer than 1.25 x the median ray) are cut back to
the median.

**Two assumptions, both uncertain until the microscope details are known:**

- **Sideways blur** (`--psf-sigma`, default 2.3 px, as a Gaussian sigma; about 5.4 px
  wide at half its peak), estimated by also fitting the blur on 1,500 points. At 2.8 px
  every thickness class hits the resolution limit (the blur alone would explain all the
  widths), so the true blur is probably below that.
- **Shape of the profile** (`--model`). The default, `round`, takes a half-circle
  profile: each in-focus pixel collects light through the branch's whole depth. That
  holds when the blur along Z is much longer than the branch is thick. `flat` takes a
  flat top: a thin, sharp cut. For the thickest trunks (radius 7 px and more) the truth
  is likely between the two, since they are probably deeper than the Z blur; there the
  round model reads high.

**How much the answer depends on them** (median fitted radius on 1,500 points, in px;
radii below the resolution limit reported at it):

| Setting | Thin | Medium | Thick | All |
|---|---|---|---|---|
| round, blur 1.8 | 3.5 | 4.0 | 4.6 | 4.1 |
| **round, blur 2.3 (default)** | **2.5** | **3.2** | **3.8** | **3.2** |
| round, blur 2.8 | 2.2 (limit) | 2.2 (limit) | 2.3 | 2.2 |
| flat, blur 2.3 | 2.2 | 2.8 | 3.2 | 2.8 |

**Results on the real data** (`neuron_cleaned.swc`; z-scale 1; units px):

| | Before (mask) | After (image, default) | Over blur 1.8 to 2.8 | Flat model |
|---|---|---|---|---|
| Radius: 10% / 25% / median / 75% / 90% | 1.7 / 2.5 / 3.0 / 3.6 / 4.1 | 1.7 / 2.2 / 3.2 / 4.4 / 5.5 | median 4.0 to 2.2 | median 2.7 |
| Membrane area, dendrites | 339,500 px² | 381,200 px² (+12%) | 461,600 to 324,700 | 326,000 |
| Volume, dendrites | 553,500 px³ | 778,600 px³ (+41%) | 1,068,300 to 562,800 | 575,000 |
| Cell body radius | 8.1 | 16.9 (in XY; 22 of 72 directions cut as dendrite bases) | | |

- How each point was handled:
  - fitted: 83% (34% of all points with a clipped top, nearly all saturated);
  - filled from their branch: 16%;
  - old radius kept: 2%;
  - capped at a branch point: 17%;
  - below the resolution limit: 19%.
- **Against the half-brightness width** (400 points, crossings interpolated): on profiles
  that are not clipped, the half-width the fitted radius predicts is within 0.1 to 0.15 px
  of the one measured, for thick and medium branches:
  - medium: 3.30 predicted, 3.15 measured;
  - thick: 3.48 predicted, 3.39 measured.

  The rest of the gap comes from the profiles' shape: a narrower core and wider tails
  than a Gaussian blur, which pulls the fit a little wide. In radius terms that is about
  0.2 px. Thin branches are barely wider than the blur (measured 2.85 against 2.71 for
  the blur alone), which is the resolution limit again. On clipped profiles the measured
  half-width is itself too large (the lowered peak puts half-brightness lower down the
  flanks): 4.1 to 4.2 measured against 3.6 predicted. That is why the earlier
  half-brightness check (D-5) read thick branches wide.
- **Taper.** Radius against distance from the cell body along the tree falls from about
  4.5 px near the cell body to about 2.3 px at 600 to 800 px out.
- **Remaining wide spots** (radius over 7 px, 2.6% of points): mostly real bright,
  swollen stretches at the far end of the main left dendrite (25 to 30 px across in the
  image), and the trunk bases next to the cell body.
- **A hint about Z.** Where the fit gives large radii, the mask is only 3.5 slices deep.
  If those thick dendrites are round, one Z step is about 2 XY pixels. This is only a
  hint.

**Limits:**
- Two parallel branches closer together than the blur merge into one profile.
- Thin radii depend on the assumed blur, and the thickest trunks on the model.
- The cell body is not a sphere, and its Z size depends on the unknown Z spacing. Areas
  are given with and without it.

## 8. Other stacks (2026-12-17)

Two more stacks, run through the same chain with outputs in `outputs/<stem>/` (each folder has a
README; `outputs/results.html` has the details):

- `cell2_2p_registered.tif`: 60 x 200 x 1000, **float64**, background-subtracted (23% of voxels
  negative), exact zeros as registration padding. Two code changes were needed: only exact zeros
  count as padding (it was `> 0`), and `cleaned.tif` lowers its scale when the brightest voxel would
  clip (this stack reaches ~270 noise units; the clipped plateau at 65535 made PyTube take it for the
  background and trace nothing). The automatic seed landed on a bright dendrite at the image edge, so
  `--seed 31 87 746`. Its branches are much narrower than the other stack's, so radii use
  `--psf-sigma 1.5` (a rough scaling, not a measurement). On the first run the mask (and kimimaro's
  tree) stopped just right of the cell body; the fix below brought those dendrites in.
- `cell4_twoPReg-preprocessed.tif`: 41 x 183 x 702, uint32, **unusable**: every value is a 16-bit
  value x 65537 and 86% sit at the maximum (a float-to-integer conversion clipped everything above
  1). Needs the float original.

### Segmentation fix (2026-12-17, decision D-4)

The guess was that cell2's cell body and right-hand dendrites, which sit near the bottom edge of the
valid data, lost their tube response against the step to 0 at the padding. D-4: fill the padding
before the tube filter. Checked on cell2, that cost little (filling raised the response by 3% next to
the padding, and the mask still stopped at x ≈ 781). The cause was the background flattening:

- The noise in each 64-pixel block was the spread of all its voxels, neuron included. Next to cell2's
  cell body the dendrites are dense, and the noise came out at about 2.6 instead of 0.4; divided by it,
  the dendrite at x ≈ 780 to 800 (genuinely dimmer there) fell below the threshold. Now bright outliers
  (over 3 noise spreads above the background) are dropped and both measured again (step 3 above).
- Registration tilted cell2, so its padding grows one slice at a time across the image. The tile
  finder made 29 thin diagonal tiles of that, with small blocks a dendrite easily fills. One-slice steps
  are now one tile (step 2): cell2 has 3, the stitched stack keeps its 5.
- The padding fill went in as decided, for the tube filter only (step 4).

Each was tested alone on cell2: without the noise change the right-hand dendrites stay out; the tile
change without it brings them in but loses the dense top-left fan. All three keep both.
`outputs/cell2_2p_registered/why_the_gap.png` shows the profiles.

| | stitched before | stitched after | cell2 before | cell2 after |
|---|---|---|---|---|
| Mask voxels | 1,050,961 | 1,231,964 | 120,146 | 157,788 |
| Pieces before keeping the cell's (its share) | 110 (76%) | 47 (89%) | 16 (71%) | 4 (93%) |
| Main tree length | 19,094 px | 19,547 px | 3,161 px | 3,739 px |
| Branch points / tips | 148 / 150 | 153 / 155 | 33 / 35 | 41 / 43 |
| Median radius / share at the floor | 3.15 px / 20% | 3.35 px / 16% | 1.65 px / 41% | 2.04 px / 28% |

- **cell2:** the dendrites right of the cell body are now in the main tree (about 520 px of tree right
  of x = 780, none before), plus the branch running down from x ≈ 700; the false branches over the
  out-of-focus blob at x ≈ 200 to 300 are gone.
- **Stitched:** gains the top-right branches (section 4, "Branches not kept") and most of the bright
  segment left of the x ≈ 967 seam; loses a false line along the bottom padding edge and some faint thin
  branches in the lower middle (may be real). Better overall; the bottom-left neighbour cluster is still in.
- Radii rose a little on stretches both trees share (cell2 1.75 to 2.06 px, stitched 3.18 to 3.26 px),
  likely because the old background estimate also included part of the neuron and so cut off the
  flanks of each profile.

#### Runtime (2026-12-17)

The fix makes segmentation slower; nothing else changes. Measured on an 8-thread Windows PC with
32 GB, the timings vary by up to 1.7 times with the machine's load (low to high over two runs, three
on stitched):

| | stitched (101 x 525 x 1468) | cell2 (60 x 200 x 1000) | cell4 (41 x 183 x 702) |
|---|---|---|---|
| Flattening (was 11 s on stitched) | 47 to 78 s | 8 to 12 s | 7 to 10 s |
| Padding fill | 44 to 73 s | 6 to 9 s | 2 to 3 s |
| Whole `segment` step | about 4 minutes, estimated (was about 2.3) | 92 s | 58 s |

- **Flattening** is slower because each 64-pixel block is measured again after dropping bright
  voxels, up to 15 times where the dendrites are dense (2 or 3 in a typical block).
- **The padding fill** finds each padding voxel's nearest valid voxel with scipy's distance
  transform over the whole stack. That runs on one thread and peaks at about 2.3 GB on stitched,
  freed before the tube filter starts, so the overall peak (the tube filter, about 14 GB) does not
  rise. `segment` logs the fill's time and `segment.json` has it as `fill_padding_seconds`.
- A faster fill was tried and dropped: mirroring each column in Z about its own first and last
  valid slice is near-instant, but it differs from the current fill in 19% of cell2's padding
  voxels (32% of cell4's), because the nearest valid voxel is often in a neighbouring column. The
  fill has to stay identical, so the distance transform stays.
- The stitched total takes its tube filter at about 2 minutes, as before (the filter itself is
  unchanged): with the machine short of memory the whole stitched step could not be run again.

## 9. Next steps

- [ ] Get voxel size and stitching details from the colleague.
- [ ] Trace a reference in SNT.
- [x] Prototype option A up to the mask and mesh.
- [x] SWC skeleton (PyTube, kimimaro cross-check).
- [x] Hand clean-up tool for the SWC.
- [x] Fit branch radii against the image (section 7).
- [ ] Get the point-spread function (blur) and voxel size to pin down thin radii.

## 10. Lower-resolution copies of the SWC (built, 2026-12-17)

The traced trees have a point about every pixel (stitched: 16,836 points over 19,547 px; cell2: 3,296
over 3,739 px). A cable model needs far fewer compartments. `neuroimaging.simplify` writes coarser copies
of a tree with the same shape and the same topology.

```
uv run python -m neuroimaging.simplify outputs/<stem>/neuron_radii.swc --spacing 2 5 10 20 \
    --out-dir outputs/<stem>/simplified
#   -> neuron_radii_2px.swc ... _20px.swc and neuron_radii_simplified.json (the numbers below, per copy)
uv run python -m neuroimaging.simplify in.swc --spacing 5 --out in_5px.swc          # one copy (+ in_5px.json)
uv run python -m neuroimaging.simplify in.swc --d-lambda 0.1 --um-per-px 0.4        # by length constant (see below)
```

**How.**
- Kept exactly, with their radii: the root (cell body), every branch point, every tip, and any point where
  the SWC type changes (not counting the root's own type). The tree between them is a set of unbranched
  *sections*.
- Each section of length L is resampled at ceil(L / spacing) even steps along its length, so no step is
  longer than the spacing; a section shorter than the spacing keeps only its two ends. New points are
  interpolated along the original path.
- A new point's radius is the length-weighted mean of the original radius (taken as linear between points)
  over the stretch it stands for, half a step either side. That keeps the integral of the radius along the
  section, which sets the membrane area, and smooths single-point noise in the fitted radii.
- Output: one tree, ids 1..N, parents before children, same coordinate frame and units as the input. It
  reads back with `swc_edit.Tree`, navis and `viz3d --swc` (tested).
- Steps and deviations are 3D distances in the file's units: XY pixels, with Z in slices x the `--z-scale`
  used when tracing (1 so far, so not physical in Z).

**Reported per copy** (printed and in the `.json`): points, sections, branch points, tips, total length,
membrane area and volume of the dendrites (truncated cones, as in `neuroimaging.radii`; links inside the
cell body's sphere and the body itself left out, since resampling never changes them), each with % change
from the original, and the deviation: the distance from each original point to the new path of its
section (max and mean).

**Results** (`neuron_radii.swc` of each stack; full tables in `outputs/<stem>/simplified/README.md`):

| Spacing | Points (change) | Length | Area | Max deviation |
|---|---|---|---|---|
| 2 px | -41 to -42% | -0.5 to -0.6% | -0.8 to -1.1% | 0.4 to 0.6 px |
| 5 px | -75 to -76% | -1.2 to -1.4% | -1.2 to -2.4% | 0.9 to 1.2 px |
| 10 px | -87% | -2.3 to -2.7% | -1.6 to -3.8% | 2.2 to 3.0 px |
| 20 px | -93% | -3.9 to -4.7% | -1.5 to -5.3% | 5.8 to 6.7 px |

Length is lost where straight steps cut the corners of a wiggly path; part of the original's length is
itself pixel-step zigzag, so the coarser length is not necessarily less true. Area follows length, since the
mean radius is kept. Levels: 2 px is below what the image resolves; 5 px is about a branch diameter; 20 px
is the coarsest that still keeps the same shape at a glance. PyTube's trees already have a point about every
7 px, so only 10 and 20 px copies are made of those; a finer spacing than the input's adds points (the CLI
says so).

**Electrotonic spacing (`--d-lambda`).** NEURON's d_lambda rule: each section's step is a fraction of its
AC length constant at a frequency, lambda_f = 1e5 * sqrt(d / (4 pi f Ra Cm)) um (d in um, f in Hz, Ra in
ohm cm, Cm in uF/cm2; defaults f = 100, Ra = 100, Cm = 1), with d the section's length-weighted mean
diameter. It needs physical units, so `--um-per-px` is required and the coordinates must be isotropic (Z
already scaled to XY pixels with the right `--z-scale` when tracing). Unlike NEURON it uses even steps
of at most that length, not an odd number of segments per section. No copies were made with it: the voxel
size is unknown, and with `--z-scale 1` the Z distances are not physical either.

**Limits.** Averaging radii evens out single-point extremes (a one-point bulge spreads over its
step). Volume, which goes with radius squared, can shift a little differently from area. Deviation
compares each section with its own copy, so it says nothing about the tree's placement in the image: for
that, see the original's caveats.
