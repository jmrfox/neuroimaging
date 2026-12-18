"""Find which voxels belong to the neuron: clean up the stack, then build a binary mask.

Run from the repo root:
    uv run python -m neuroimaging.segment data/preprocessed_stitched.tif [--z-scale 1.0]

Steps (each one prints what it chose):
  1. Valid-data mask: voxels that are exactly 0 are stitching padding ("no data").
     Negative voxels are data: a background-subtracted float stack has a background
     around 0, so half of it is below 0.
  2. Per-tile background flattening. Tiles are inferred from the padding layout (each
     tile covers its own range of Z slices; a range that drifts one slice at a time is
     one tilted tile), then each tile's slices are shifted to a
     background of 0 and scaled so their noise has spread 1. The result is in "noise
     units": 5 means five times the background noise above background.
  3. Tubeness (Sato filter) at a few scales: bright for thin tubes such as branches,
     low for flat background, noise and blobs. For this step only, padding is filled
     with the mirror image of the data next to it, so a branch on the edge is not cut.
  4. Hysteresis threshold on the tubeness, valid voxels only: keep weak tube voxels
     only if they connect to strong ones.
  5. Add the cell body, which is a blob and so scores low on tubeness: the bright
     region around the seed point (auto-detected, or ``--seed z y x``).
  6. Keep only the connected piece containing the cell body; fill small holes.

Writes to ``outputs/`` (or ``--out``):
  cleaned.tif   flattened image, uint16, 0 = background or padding, CLEANED_UNITS per noise unit
                (fewer if the brightest voxel would clip; segment.json has the value used)
  tubeness.tif  filter response, float32
  mask.tif      the neuron, uint8 0/1
  segment.json  every parameter used and summary numbers, for the next steps
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy import sparse
from skimage.filters import apply_hysteresis_threshold, sato

from neuroimaging.viz import load_stack

CLEANED_UNITS = 1000  # cleaned.tif stores noise units x 1000 as uint16 (see cleaned_units)
FULL_CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)  # 26-neighbour: diagonal touches count


@dataclass
class Params:
    z_scale: float = 1.0
    sigmas: tuple[float, ...] = (1.0, 2.0, 3.0)  # tubeness scales, in XY pixels (~ branch radius)
    low_pct: float = 97.0  # hysteresis low threshold: percentile of tubeness in valid voxels
    high_pct: float = 99.5  # hysteresis high threshold
    seed: tuple[int, int, int] | None = None  # (z, y, x) inside the cell body; None = auto
    soma_frac: float = 0.4  # cell body = smoothed brightness above this fraction of the seed's
    bg_block: int = 64  # block size (px) for local background and noise estimates
    min_tile_area: int = 2000  # smaller coverage regions are merged into the nearest tile
    min_object: int = 64  # drop specks smaller than this (voxels) before labelling
    max_hole: int = 64  # fill enclosed holes up to this size (voxels)
    block: int = 256  # X width of the blocks the tubeness filter runs on (memory only)


@dataclass
class Result:
    valid: np.ndarray
    tiles: np.ndarray  # (Y, X) tile label per column, 0 = no data
    cleaned: np.ndarray  # float32, noise units
    tubeness: np.ndarray  # float32
    mask: np.ndarray  # bool
    stats: dict = field(default_factory=dict)


# --- step 2: tiles and background -------------------------------------------------


def infer_tiles(valid: np.ndarray, min_area: int = 2000, stats: dict | None = None) -> np.ndarray:
    """Label each (Y, X) column by the stitched tile it came from.

    Every tile was acquired over its own range of Z slices, so columns from one tile
    share the same first and last valid slice. Where tiles overlap the range is the
    union, which forms its own small region: that is fine, overlaps were blended and
    have their own brightness. Regions smaller than ``min_area`` columns (ragged
    tile edges) are merged into the nearest large region.

    Registration can tilt a stack, so that its padding grows one slice at a time across
    the image. Those steps are one tile, not many: regions linked by columns whose range
    changes by at most one slice are joined (see ``_join_tilted``). ``stats`` (if given)
    collects which regions were joined and which links were refused.
    """
    covered = valid.any(axis=0)
    nz = valid.shape[0]
    first = np.where(covered, valid.argmax(axis=0), -1)
    last = np.where(covered, nz - 1 - valid[::-1].argmax(axis=0), -1)
    signature = first * (nz + 1) + last

    tiles = np.zeros(covered.shape, dtype=np.int32)
    n = 0
    for sig in np.unique(signature[covered]):
        labels, k = ndi.label(signature == sig)
        sizes = ndi.sum_labels(np.ones_like(labels), labels, index=np.arange(1, k + 1))
        for i, size in enumerate(sizes, start=1):
            if size >= min_area:
                n += 1
                tiles[labels == i] = n
    core = tiles > 0
    small = covered & ~core
    if small.any() and n > 0:
        _, (iy, ix) = ndi.distance_transform_edt(tiles == 0, return_indices=True)
        tiles[small] = tiles[iy[small], ix[small]]
    elif small.any():  # no region is large enough: treat all coverage as one tile
        tiles[small] = 1
    return _join_tilted(tiles, core, covered, first, last, stats=stats)


MAX_TILT_STEP = 2  # slices between the ranges of two regions joined as steps of one tilt


def _join_tilted(tiles, core, covered, first, last, max_step: int = MAX_TILT_STEP,
                 stats: dict | None = None) -> np.ndarray:
    """Give tiles that are steps of the same tilted padding edge one label.

    Columns are linked to a neighbour whose first and last valid slices are each within
    one slice of their own. Two tiles are joined if their ``core`` columns (the ones that
    defined the tile, before small regions were merged in) are linked, directly or through
    small-region columns only, and their ranges differ by at most ``max_step`` slices.
    A tilt is a staircase of large regions one slice apart (two where a step was too narrow
    to be a region of its own), so a whole tilt is still joined, step by step. A ragged seam
    between two real tiles can also form a ladder of one-slice steps, but only through small
    regions, and its ends (the two tiles) are many slices apart: that link is refused.
    Real stitched tiles start or end many slices apart, so they stay separate.
    """
    stats = {} if stats is None else stats
    index = np.arange(covered.size).reshape(covered.shape)
    links = []
    for a, b in ((np.s_[:-1], np.s_[1:]), (np.s_[:, :-1], np.s_[:, 1:])):
        near = (covered[a] & covered[b] & (np.abs(first[a] - first[b]) <= 1)
                & (np.abs(last[a] - last[b]) <= 1))
        links.append((index[a][near], index[b][near]))
    i, j = (np.concatenate(side) for side in zip(*links))

    # Small-region columns joined to each other: each such piece links the cores it touches.
    small = (covered & ~core).ravel()
    both = small[i] & small[j]
    graph = sparse.coo_matrix((np.ones(both.sum(), bool), (i[both], j[both])), shape=(covered.size,) * 2)
    _, piece = sparse.csgraph.connected_components(graph, directed=False)
    flat_tiles, flat_core = tiles.ravel(), core.ravel()
    touching = set()  # (tile, tile) for core-core links, (tile, -1 - piece) for core-small
    for u, v in ((i, j), (j, i)):
        at_core = flat_core[u]
        to_core = at_core & flat_core[v] & (flat_tiles[u] < flat_tiles[v])
        touching.update(zip(flat_tiles[u][to_core].tolist(), flat_tiles[v][to_core].tolist()))
        to_small = at_core & small[v]
        touching.update(zip(flat_tiles[u][to_small].tolist(), (-1 - piece[v][to_small]).tolist()))
    by_piece: dict[int, set] = {}
    pairs = set()
    for t, other in touching:
        if other > 0:
            pairs.add((t, other))
        else:
            by_piece.setdefault(other, set()).add(t)
    for ts in by_piece.values():
        ts = sorted(ts)
        pairs.update((a, b) for k, a in enumerate(ts) for b in ts[k + 1:])

    n = int(tiles.max())
    span = {}  # tile -> [first, last] of its core
    for t in range(1, n + 1):
        where = core & (tiles == t)
        if where.any():
            span[t] = [int(first[where][0]), int(last[where][0])]
    parent = list(range(n + 1))

    def root(t):
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    refused = []
    for a, b in sorted(pairs):
        step = max(abs(span[a][0] - span[b][0]), abs(span[a][1] - span[b][1]))
        if step <= max_step:
            parent[max(root(a), root(b))] = min(root(a), root(b))
        else:
            refused.append({"ranges": [span[a], span[b]], "step": step})

    joined = np.zeros_like(tiles)
    label_of: dict[int, int] = {}
    parts: dict[int, list] = {}
    for t in range(1, n + 1):
        g = root(t) if t in span else -t  # -t: no core, keep it on its own
        label = label_of.setdefault(g, len(label_of) + 1)
        joined[tiles == t] = label
        if t in span:
            parts.setdefault(label, []).append(span[t])
    stats["tiles_before_join"] = n
    stats["tile_joins"] = [{"tile": k, "ranges": v} for k, v in parts.items() if len(v) > 1]
    stats["tile_joins_refused"] = refused
    return joined


def flatten_background(stack: np.ndarray, valid: np.ndarray, tiles: np.ndarray, block: int = 64,
                       return_noise: bool = False):
    """Shift every tile to a background of 0 and scale its noise to 1, locally.

    Within each tile and slice, the background and the noise are measured in square
    blocks of ``block`` pixels as the median and the median absolute deviation (MAD)
    of the valid voxels, without the neuron's bright ones (``_background_and_noise``), so
    the result is the background, not the cell. The block values are then blended smoothly
    (bilinear) across the tile. Blocks never mix two tiles, so a tile edge stays a
    clean step that the flattening removes, rather than a ramp it smears.

    Local blocks matter: one tile in this stack is much grainier on one side than the
    other, and a single noise level per tile let that grain through as "structure".
    Padding is set to 0, the new background level (``fill_padding`` fills it for the filter).

    With ``return_noise`` also returns the noise level used at each voxel (1 in
    padding), so ``cleaned * noise`` is the image with only the background removed.
    """
    out = np.zeros(stack.shape, dtype=np.float32)
    noise_map = np.ones(stack.shape, dtype=np.float32) if return_noise else None
    for t in range(1, int(tiles.max()) + 1):
        cols = tiles == t
        ys, xs = np.nonzero(cols)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        sub_cols = cols[y0:y1, x0:x1]
        tile_vals = stack[:, y0:y1, x0:x1][:, sub_cols]
        tile_vals = tile_vals[tile_vals != 0]
        if tile_vals.size == 0:
            continue
        fallback = _background_and_noise(tile_vals.astype(np.float32))
        for z in range(stack.shape[0]):
            img = stack[z, y0:y1, x0:x1].astype(np.float32)
            ok = sub_cols & valid[z, y0:y1, x0:x1]
            if not ok.any():
                continue
            bg, noise = _block_stats(img, ok, block, fallback)
            out[z, y0:y1, x0:x1][ok] = ((img - bg) / noise)[ok]
            if noise_map is not None:
                noise_map[z, y0:y1, x0:x1][ok] = noise[ok]
    return (out, noise_map) if return_noise else out


def _block_stats(img: np.ndarray, ok: np.ndarray, block: int, fallback) -> tuple[np.ndarray, np.ndarray]:
    """Per-block background and noise of ``img[ok]``, blended to full size.

    Blocks with too few valid voxels borrow from their nearest neighbour that has
    enough; if none has, the whole tile's values are used.
    """
    ny, nx = img.shape
    by, bx = max(1, round(ny / block)), max(1, round(nx / block))
    yb = np.linspace(0, ny, by + 1).astype(int)
    xb = np.linspace(0, nx, bx + 1).astype(int)
    med = np.full((by, bx), np.nan, dtype=np.float32)
    mad = np.full((by, bx), np.nan, dtype=np.float32)
    min_count = max(50, (ny // by) * (nx // bx) // 4)
    for i in range(by):
        for j in range(bx):
            vals = img[yb[i]:yb[i + 1], xb[j]:xb[j + 1]][ok[yb[i]:yb[i + 1], xb[j]:xb[j + 1]]]
            if vals.size >= min_count:
                med[i, j], mad[i, j] = _background_and_noise(vals)
    missing = np.isnan(med)
    if missing.all():
        return (np.full(img.shape, fallback[0], np.float32), np.full(img.shape, fallback[1], np.float32))
    if missing.any():
        _, (iy, ix) = ndi.distance_transform_edt(missing, return_indices=True)
        med, mad = med[iy, ix], mad[iy, ix]
    return _upsample(med, img.shape), _upsample(mad, img.shape)


def _upsample(grid: np.ndarray, shape) -> np.ndarray:
    """Bilinear blend of a block grid to ``shape``, block centres at block centres."""
    gy, gx = grid.shape
    yc = (np.arange(shape[0]) + 0.5) * gy / shape[0] - 0.5
    xc = (np.arange(shape[1]) + 0.5) * gx / shape[1] - 0.5
    yy, xx = np.meshgrid(np.clip(yc, 0, gy - 1), np.clip(xc, 0, gx - 1), indexing="ij")
    return ndi.map_coordinates(grid, [yy, xx], order=1, mode="nearest").astype(np.float32)


def _background_and_noise(values: np.ndarray) -> tuple[float, float]:
    """Background level and noise spread of ``values``, leaving out the neuron's bright voxels.

    The median and MAD alone hold up only while the neuron is a small part of the block.
    Where dendrites are packed, or a block is small, they count the cell as noise: the
    noise came out 3 to 9 times too high in one such spot, and dividing by it dimmed real branches
    until the tube filter lost them. So values more than 3 noise spreads above the
    background are dropped and both are measured again, until nothing more is dropped.
    Plain Gaussian noise is hardly touched: about 0.1% of it lies that high. Right-skewed
    noise (a long tail of bright values) loses part of its tail too and comes out about 5%
    low (gamma or lognormal noise). Thresholds are percentiles of the tube response, so a
    bias that all blocks share cancels; only blocks whose noise is skewed differently shift.
    """
    med, mad = _median_mad(values)
    for _ in range(20):
        kept = values[values <= med + 3 * mad]
        if kept.size == values.size:
            break
        values = kept
        med, mad = _median_mad(values)
    return med, mad


def _median_mad(values: np.ndarray) -> tuple[float, float]:
    med = float(np.median(values))
    mad = 1.4826 * float(np.median(np.abs(values - med)))  # 1.4826: MAD -> std for Gaussian noise
    return med, max(mad, 1e-3)


# --- step 3: tubeness ---------------------------------------------------------------


def fill_padding(image: np.ndarray, valid: np.ndarray, z_scale: float = 1.0) -> np.ndarray:
    """Fill padding with the mirror image of the data beside it; valid voxels are unchanged.

    The tube filter reads curvature in every direction. With padding at 0, a branch on
    the edge of the data is cut off by a step and its response drops. Each padding voxel
    takes the value as far inside the edge (its nearest valid voxel) as it is outside, so
    half a branch becomes a whole one. The mirror plane is the last valid voxel, which is
    not repeated (like scipy's ``mode="mirror"``, not ``"reflect"``), so a branch centred
    on the last valid slice stays centred there. Copying the nearest value instead would
    stretch the branch into a sheet, which has no curvature across the edge and so no tube
    response. Where the mirror position is not valid data, the nearest valid value is used.
    """
    if valid.all() or not valid.any():
        return image
    nearest = ndi.distance_transform_edt(~valid, sampling=(z_scale, 1, 1), return_distances=False,
                                         return_indices=True)
    pad = np.nonzero(~valid)
    edge = tuple(axis[pad] for axis in nearest)
    del nearest
    mirror = tuple(2 * e - p for e, p in zip(edge, pad))
    usable = np.logical_and.reduce([(m >= 0) & (m < n) for m, n in zip(mirror, image.shape)])
    mirror = tuple(np.where(usable, m, e) for m, e in zip(mirror, edge))  # outside the stack
    out = image.copy()
    out[pad] = np.where(valid[mirror], image[mirror], image[edge])
    return out


def tubeness(image: np.ndarray, sigmas, z_scale: float = 1.0, block: int = 256) -> np.ndarray:
    """Sato tubeness of bright tubes, computed in overlapping X blocks to bound memory.

    The filter only looks a few sigmas around each voxel, so blocks with a margin of
    4 x the largest sigma give the same answer as one big call. If ``z_scale`` is not
    1, Z is first resampled to cubic voxels so the tube scales are the same in every
    direction, then the response is resampled back.
    """
    work = image
    if z_scale != 1.0:
        work = ndi.zoom(image, (z_scale, 1, 1), order=1)
    margin = int(np.ceil(4 * max(sigmas)))
    out = np.zeros(work.shape, dtype=np.float32)
    nx = work.shape[2]

    def run(x0: int) -> None:
        x1 = min(x0 + block, nx)
        a, b = max(0, x0 - margin), min(nx, x1 + margin)
        resp = sato(work[:, :, a:b], sigmas=sigmas, black_ridges=False, mode="reflect")
        out[:, :, x0:x1] = resp[:, :, x0 - a : x0 - a + (x1 - x0)]

    # The heavy numpy/scipy calls release the GIL, so threads run blocks in parallel.
    workers = min(8, os.cpu_count() or 1)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(run, range(0, nx, block)))
    if z_scale != 1.0:
        factor = image.shape[0] / out.shape[0]
        out = ndi.zoom(out, (factor, 1, 1), order=1)
        out = _fit_shape(out, image.shape)
    return out


def _fit_shape(arr: np.ndarray, shape) -> np.ndarray:
    """Crop or edge-pad ``arr`` to ``shape`` (zoom can be off by one slice)."""
    arr = arr[: shape[0], : shape[1], : shape[2]]
    pad = [(0, s - a) for s, a in zip(shape, arr.shape)]
    return np.pad(arr, pad, mode="edge") if any(p[1] for p in pad) else arr


# --- step 5: cell body --------------------------------------------------------------


def find_seed(above_background: np.ndarray) -> tuple[int, int, int]:
    """Centre of the brightest large blob: the maximum after a wide blur.

    ``above_background`` is the image with each tile's background subtracted but not
    divided by its noise. Subtracting stops a brighter tile from winning just for its
    background; not dividing keeps a quiet tile's specks from outranking a cell body
    that sits in a noisier tile (which happened on the real stack). The blur (sigma 4
    voxels) averages away single bright voxels and thin branches, so the peak lands in
    the thick, bright cell body.
    """
    blurred = ndi.gaussian_filter(above_background.astype(np.float32, copy=False), 4)
    return tuple(int(i) for i in np.unravel_index(np.argmax(blurred), blurred.shape))


def soma_region(cleaned: np.ndarray, seed, frac: float) -> np.ndarray:
    """The blob around ``seed`` that stays above ``frac`` of the seed's blurred brightness."""
    blurred = ndi.gaussian_filter(cleaned, 2)
    level = frac * blurred[seed]
    labels, _ = ndi.label(blurred >= level, structure=FULL_CONNECTIVITY)
    lab = labels[seed]
    return labels == lab if lab else np.zeros(cleaned.shape, dtype=bool)


# --- the whole thing ----------------------------------------------------------------


def build_mask(tube: np.ndarray, cleaned: np.ndarray, valid: np.ndarray, seed, p: Params,
               stats: dict | None = None, log=print, auto_seed: bool = False) -> np.ndarray:
    """Steps 4 to 6: threshold the tubeness, add the cell body, keep the piece it is in.

    Cheap compared with the filter, so it can be rerun on a saved ``tubeness.tif`` to
    try other thresholds. ``stats`` (if given) collects the numbers it reports.
    """
    stats = {} if stats is None else stats
    seed = tuple(int(c) for c in seed)
    vals = tube[valid]
    low, high = (float(v) for v in np.percentile(vals, [p.low_pct, p.high_pct]))
    stats.update(tube_low=low, tube_high=high)
    log(f"hysteresis on tubeness: low {low:.3g} ({p.low_pct} pct), high {high:.3g} ({p.high_pct} pct)")
    mask = apply_hysteresis_threshold(tube, low, high) & valid

    stats["seed"] = list(seed)
    soma = soma_region(cleaned, seed, p.soma_frac) & valid
    stats["soma_voxels"] = int(soma.sum())
    log(f"cell body seed (z, y, x) {seed}{' (auto)' if auto_seed else ''}; "
        f"body region {stats['soma_voxels']} voxels")
    mask |= soma

    mask = _remove_small(mask, p.min_object)
    labels, n = ndi.label(mask, structure=FULL_CONNECTIVITY)
    stats["components_before"] = int(n)
    keep = _component_at(labels, seed)
    if keep == 0:
        raise RuntimeError(f"no mask component near the seed {seed}; try --seed or lower thresholds")
    mask = labels == keep
    sizes = np.bincount(labels.ravel())
    stats["kept_component_share"] = float(sizes[keep] / max(1, sizes[1:].sum()))
    log(f"connected pieces: {n}; kept the one at the cell body "
        f"({stats['kept_component_share']:.0%} of all mask voxels)")

    mask = _fill_small_holes(mask, p.max_hole) & valid
    stats["mask_voxels"] = int(mask.sum())
    stats["mask_fraction_of_valid"] = float(mask.sum() / max(1, valid.sum()))
    log(f"mask: {stats['mask_voxels']} voxels = {stats['mask_fraction_of_valid']:.2%} of valid voxels")
    return mask


def segment(stack: np.ndarray, p: Params, log=print) -> Result:
    t0 = time.perf_counter()
    stats: dict = {}

    valid = stack != 0  # only exact zeros are padding; negatives are data
    stats["valid_fraction"] = float(valid.mean())
    log(f"valid (non-padding) voxels: {stats['valid_fraction']:.1%}")

    tiles = infer_tiles(valid, p.min_tile_area, stats)
    stats["tiles"] = int(tiles.max())
    log(f"tiles inferred from padding layout: {stats['tiles']}")
    for join in stats["tile_joins"]:
        log(f"  tile {join['tile']} joins {len(join['ranges'])} steps of a tilt, slices (first, last): "
            + ", ".join(f"{a}-{b}" for a, b in join["ranges"]))
    for refused in stats["tile_joins_refused"]:
        log("  kept apart (ranges {} and {}, {} slices apart)".format(*refused["ranges"], refused["step"]))

    cleaned, noise = flatten_background(stack, valid, tiles, p.bg_block, return_noise=True)
    log(f"background flattened per tile, slice and {p.bg_block}-px block "
        f"(units: background noise) [{time.perf_counter() - t0:.0f} s]")

    # Only the filter sees the fill: thresholds, mask and cleaned.tif still exclude padding.
    t_fill = time.perf_counter()
    filled = fill_padding(cleaned, valid, p.z_scale)
    stats["fill_padding_seconds"] = round(time.perf_counter() - t_fill, 1)
    log(f"padding filled for the filter in {stats['fill_padding_seconds']} s (single-threaded)")
    log(f"tubeness filter, sigmas {p.sigmas} px ...")
    tube = tubeness(filled, p.sigmas, p.z_scale, p.block)
    del filled
    tube[~valid] = 0
    log(f"tubeness done [{time.perf_counter() - t0:.0f} s]")

    seed = tuple(p.seed) if p.seed is not None else find_seed(cleaned * noise)
    del noise
    mask = build_mask(tube, cleaned, valid, seed, p, stats, log, auto_seed=p.seed is None)
    stats["seconds"] = round(time.perf_counter() - t0, 1)
    log(f"done in {stats['seconds']} s")
    return Result(valid, tiles, cleaned, tube, mask, stats)


def _remove_small(mask: np.ndarray, min_size: int) -> np.ndarray:
    labels, n = ndi.label(mask, structure=FULL_CONNECTIVITY)
    sizes = np.bincount(labels.ravel())
    small = sizes < min_size
    small[0] = True
    return ~small[labels]


def _fill_small_holes(mask: np.ndarray, max_size: int) -> np.ndarray:
    holes, _ = ndi.label(~mask)  # 6-neighbour for the background, the usual pairing
    sizes = np.bincount(holes.ravel())
    small = sizes <= max_size
    small[0] = False
    return mask | small[holes]


def _component_at(labels: np.ndarray, seed, radius: int = 10) -> int:
    """Label at ``seed``, else the most common label within ``radius`` voxels of it."""
    if labels[seed]:
        return int(labels[seed])
    sl = tuple(slice(max(0, c - radius), c + radius + 1) for c in seed)
    near = labels[sl]
    near = near[near > 0]
    return int(np.bincount(near).argmax()) if near.size else 0


def cleaned_units(cleaned: np.ndarray) -> int:
    """uint16 steps per noise unit for cleaned.tif: CLEANED_UNITS, or fewer if that would clip.

    At 1000 the ceiling is 65.5 noise units. A stack with a better signal-to-noise ratio
    goes above that, and clipping leaves a flat plateau at 65535 over its brightest parts;
    PyTube then takes that plateau for the background and finds nothing to trace.
    """
    peak = float(cleaned.max(initial=0.0))
    if peak * CLEANED_UNITS < 65535:
        return CLEANED_UNITS
    return max(1, int(65534 // peak))


def save(result: Result, out_dir: Path, params: Params, source: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {k: out_dir / f"{k}.tif" for k in ("cleaned", "tubeness", "mask")}
    units = cleaned_units(result.cleaned)
    cleaned16 = np.clip(result.cleaned * units, 0, 65535).astype(np.uint16)
    tifffile.imwrite(paths["cleaned"], cleaned16, imagej=True, metadata={"axes": "ZYX"})
    tifffile.imwrite(paths["tubeness"], result.tubeness.astype(np.float32), imagej=True, metadata={"axes": "ZYX"})
    tifffile.imwrite(paths["mask"], result.mask.astype(np.uint8), imagej=True, metadata={"axes": "ZYX"})
    info = {"source": str(source), "params": asdict(params), "stats": result.stats,
            "cleaned_units_per_noise": units, "axes": "ZYX"}
    paths["json"] = out_dir / "segment.json"
    paths["json"].write_text(json.dumps(info, indent=2))
    return paths


def add_arguments(parser: argparse.ArgumentParser) -> None:
    d = Params()
    parser.add_argument("--z-scale", type=float, default=d.z_scale,
                        help="Z step / XY pixel size (default 1)")
    parser.add_argument("--sigmas", type=float, nargs="+", default=list(d.sigmas),
                        help=f"tubeness scales in XY pixels, about the branch radius (default {d.sigmas})")
    parser.add_argument("--low-pct", type=float, default=d.low_pct,
                        help=f"hysteresis low threshold, percentile of tubeness (default {d.low_pct})")
    parser.add_argument("--high-pct", type=float, default=d.high_pct,
                        help=f"hysteresis high threshold, percentile of tubeness (default {d.high_pct})")
    parser.add_argument("--seed", type=int, nargs=3, metavar=("Z", "Y", "X"),
                        help="a voxel inside the cell body (default: auto-detect)")
    parser.add_argument("--soma-frac", type=float, default=d.soma_frac,
                        help=f"cell body = blurred brightness above this fraction of the seed's (default {d.soma_frac})")
    parser.add_argument("--min-object", type=int, default=d.min_object,
                        help=f"drop pieces smaller than this many voxels (default {d.min_object})")
    parser.add_argument("--max-hole", type=int, default=d.max_hole,
                        help=f"fill enclosed holes up to this many voxels (default {d.max_hole})")


def params_from_args(args) -> Params:
    return Params(z_scale=args.z_scale, sigmas=tuple(args.sigmas), low_pct=args.low_pct,
                  high_pct=args.high_pct, seed=tuple(args.seed) if args.seed else None,
                  soma_frac=args.soma_frac, min_object=args.min_object, max_hole=args.max_hole)


def main(argv: list[str] | None = None) -> dict[str, Path]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tif", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    add_arguments(parser)
    args = parser.parse_args(argv)
    params = params_from_args(args)

    stack = load_stack(args.tif)
    print(f"stack {stack.shape} {stack.dtype}")
    result = segment(stack, params)
    paths = save(result, args.out, params, args.tif)
    for p in paths.values():
        print(f"wrote {p}")
    return paths


if __name__ == "__main__":
    main()
