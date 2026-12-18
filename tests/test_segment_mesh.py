"""Synthetic checks for the mask and mesh steps.

The test volume mimics the real stack's problems on a small scale: two tiles with
different background brightness and noise, a band of zero padding, a bright "cell
body" with tubes (branches) growing out of it, and a bright tube that does not touch
the cell (another cell's branch).
"""

import numpy as np
import pytest
from scipy import ndimage as ndi

from neuroimaging import mesh as meshmod
from neuroimaging import segment as seg

SHAPE = (24, 64, 128)  # Z, Y, X
BODY = (12, 32, 40)
STRAY_Y = 12  # the disconnected tube runs along X at this row


def tube(shape, start, end, radius):
    """Boolean solid cylinder from ``start`` to ``end`` (z, y, x)."""
    zz, yy, xx = np.indices(shape, dtype=np.float32)
    p = np.stack([zz, yy, xx], -1)
    a, b = np.array(start, np.float32), np.array(end, np.float32)
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    d = np.linalg.norm(p - (a + t[..., None] * ab), axis=-1)
    return d <= radius


def make_volume(seed: int = 0):
    rng = np.random.default_rng(seed)
    z, y, x = SHAPE
    truth = np.zeros(SHAPE, bool)
    zz, yy, xx = np.indices(SHAPE)
    truth |= (zz - BODY[0]) ** 2 + (yy - BODY[1]) ** 2 + (xx - BODY[2]) ** 2 <= 5**2  # cell body
    truth |= tube(SHAPE, BODY, (12, 32, 120), 1.5)  # branch crossing the tile seam at x = 64
    truth |= tube(SHAPE, BODY, (6, 56, 20), 1.5)
    truth |= tube(SHAPE, BODY, (18, 54, 100), 1.5)
    stray = tube(SHAPE, (12, STRAY_Y, 4), (12, STRAY_Y, 56), 1.5)  # never touches the cell

    # Two tiles: left darker and quieter, right brighter and noisier.
    bg = np.where(xx < 64, 1000.0, 3000.0)
    noise = np.where(xx < 64, 60.0, 150.0)
    img = bg + noise * rng.standard_normal(SHAPE)
    img += ndi.gaussian_filter((truth | stray).astype(np.float32), 0.7) * 3000
    img = np.clip(img, 1, 65535).astype(np.uint16)

    # Padding: the right tile has no data in its top 6 slices (a different Z range).
    img[:6, :, 64:] = 0
    truth[:6, :, 64:] = False
    return img, truth, stray


@pytest.fixture(scope="module")
def result():
    img, truth, stray = make_volume()
    res = seg.segment(img, seg.Params(sigmas=(1.0, 2.0), block=48), log=lambda *_: None)
    return img, truth, stray, res


def test_tiles_found_from_padding():
    img, _, _ = make_volume()
    tiles = seg.infer_tiles(img > 0, min_area=100)
    assert tiles.max() == 2
    assert len(np.unique(tiles[:, :64])) == 1 and len(np.unique(tiles[:, 64:])) == 1


def test_flattening_evens_out_tiles():
    img, truth, stray = make_volume()
    valid = img > 0
    tiles = seg.infer_tiles(valid, min_area=100)
    clean = seg.flatten_background(img, valid, tiles, block=32)
    background = valid & ~ndi.binary_dilation(truth | stray, iterations=3)
    left = clean[:, :, :64][background[:, :, :64]]
    right = clean[:, :, 64:][background[:, :, 64:]]
    for side in (left, right):
        assert abs(np.median(side)) < 0.2  # background at 0
        assert 0.8 < np.std(side) < 1.25  # noise spread 1
    assert np.all(clean[~valid] == 0)


def test_seed_lands_in_cell_body(result):
    # The right tile's background alone is about as bright as the cell body in the
    # left tile; the seed must still find the body.
    *_, res = result
    assert np.linalg.norm(np.subtract(res.stats["seed"], BODY)) <= 3


def test_stats_record_padding_fill_time_and_tile_joins(result):
    *_, res = result
    assert res.stats["fill_padding_seconds"] >= 0
    assert res.stats["tiles_before_join"] == 2 and res.stats["tile_joins"] == []


def test_mask_keeps_connected_tubes(result):
    _, truth, _, res = result
    found = (res.mask & truth).sum() / truth.sum()
    assert found > 0.6, f"only {found:.0%} of the neuron is in the mask"
    # each branch reaches near its far end
    for end in [(12, 32, 116), (7, 54, 23), (17, 52, 96)]:
        near = tuple(slice(c - 3, c + 4) for c in end)
        assert res.mask[near].any(), f"branch to {end} is missing"


def test_mask_drops_disconnected_blob(result):
    _, _, stray, res = result
    assert not (res.mask & stray).any()
    assert res.stats["components_before"] >= 2


def test_mask_ignores_padding(result):
    img, _, _, res = result
    assert not (res.mask & (img == 0)).any()
    assert np.all(res.tubeness[img == 0] == 0)


def test_mask_has_little_noise(result):
    _, truth, stray, res = result
    near_truth = ndi.binary_dilation(truth, iterations=3)
    assert (res.mask & ~near_truth).sum() < 0.05 * res.mask.sum()


def test_seed_override(result):
    img, _, _, res = result
    p = seg.Params(sigmas=(1.0, 2.0), seed=BODY)
    mask = seg.build_mask(res.tubeness, res.cleaned, res.valid, BODY, p, log=lambda *_: None)
    assert mask[BODY]
    # a seed placed on the stray tube keeps that tube instead
    stray_seed = (12, STRAY_Y, 30)
    other = seg.build_mask(res.tubeness, res.cleaned, res.valid, stray_seed, p, log=lambda *_: None)
    assert other[stray_seed] and not other[BODY]


def test_anisotropic_z_scale_runs():
    img, truth, _ = make_volume()
    res = seg.segment(img, seg.Params(sigmas=(1.0, 2.0), z_scale=2.0), log=lambda *_: None)
    assert res.tubeness.shape == img.shape
    assert res.mask[BODY]


def test_save_writes_files(result, tmp_path):
    import json

    import tifffile

    _, _, _, res = result
    paths = seg.save(res, tmp_path, seg.Params(), tmp_path / "in.tif")
    assert tifffile.imread(paths["mask"]).dtype == np.uint8
    cleaned = tifffile.imread(paths["cleaned"])
    assert cleaned.dtype == np.uint16 and cleaned.shape == SHAPE
    info = json.loads(paths["json"].read_text())
    assert info["stats"]["mask_voxels"] == int(res.mask.sum())
    assert info["cleaned_units_per_noise"] == seg.CLEANED_UNITS  # nothing near 65.5 noise units here


def test_save_bright_stack_does_not_clip(result, tmp_path):
    # A high-SNR stack: the brightest voxel is 300 noise units, which at 1000 per unit
    # would clip at 65535 (a flat plateau that PyTube then took for the background).
    import dataclasses
    import json

    import tifffile

    _, _, _, res = result
    bright = res.cleaned.copy()
    bright[res.mask] = np.linspace(10, 300, int(res.mask.sum()))
    paths = seg.save(dataclasses.replace(res, cleaned=bright), tmp_path, seg.Params(), tmp_path / "in.tif")
    units = json.loads(paths["json"].read_text())["cleaned_units_per_noise"]
    assert 0 < units < seg.CLEANED_UNITS
    cleaned = tifffile.imread(paths["cleaned"]).astype(np.float64)
    assert cleaned.max() < 65535 and cleaned.max() >= 0.99 * 65535  # uses the range, no plateau
    assert np.allclose(cleaned[res.mask] / units, bright[res.mask], atol=1 / units)


def test_mesh_closed_and_scaled(result, tmp_path):
    _, _, _, res = result
    m = meshmod.mask_to_mesh(res.mask, z_scale=2.0, target_faces=None)
    info = meshmod.describe(m)
    assert info["faces"] > 100
    assert info["watertight"]
    # (x, y, z) order, z stretched by z_scale
    lo, hi = m.bounds
    assert hi[0] > 100  # x spans most of the 128-px width
    assert hi[2] <= SHAPE[0] * 2.0 + 1 and hi[2] > SHAPE[0]  # z in scaled units
    # mesh volume close to the mask volume times z_scale
    assert 0.7 < info["volume_px3"] / (res.mask.sum() * 2.0) < 1.6


def test_mesh_decimation_and_files(result, tmp_path):
    _, _, _, res = result
    m = meshmod.mask_to_mesh(res.mask, target_faces=2000)
    info = meshmod.describe(m)
    assert info["faces"] <= 2000
    assert info["bad_edges"] <= 0.01 * info["edges"]  # "watertight-ish" after decimation
    paths = meshmod.save_mesh(m, tmp_path / "neuron")
    assert {p.suffix for p in paths} == {".ply", ".stl", ".obj"}
    verts_zyx, faces = meshmod.load_mesh_zyx(tmp_path / "neuron.ply")
    assert np.allclose(verts_zyx, np.asarray(m.vertices)[:, ::-1])
    assert len(faces) == info["faces"]


def test_empty_mask_rejected():
    with pytest.raises(ValueError):
        meshmod.mask_to_mesh(np.zeros((4, 4, 4), bool))


def test_tube_with_internal_void_gives_one_closed_piece():
    # A thick solid tube with a hollow pocket inside, plus a separate speck.
    vol = tube((24, 40, 80), (12, 20, 8), (12, 20, 72), 7)
    zz, yy, xx = np.indices(vol.shape)
    vol &= ~((zz - 12) ** 2 + (yy - 20) ** 2 + (xx - 40) ** 2 <= 3**2)  # enclosed void
    vol[2:4, 2:4, 2:4] = True  # separate speck
    m = meshmod.mask_to_mesh(vol, target_faces=3000)
    info = meshmod.describe(m)
    assert info["pieces"] == 1
    assert info["watertight"]
    assert m.volume > 0  # normals point out
    every = meshmod.mask_to_mesh(vol, target_faces=None, keep_all=True)
    assert meshmod.describe(every)["pieces"] == 2  # tube + speck; the void is filled, not a piece


def test_float_stack_with_negative_background():
    # A background-subtracted float stack (as from a registration pipeline): the
    # background sits around 0, so about half of it is negative. Only exact zeros are
    # padding; negative voxels are data and must stay valid.
    img, truth, _ = make_volume()
    pad = img == 0
    rng = np.random.default_rng(1)
    flt = (img.astype(np.float64) - np.where(np.indices(SHAPE)[2] < 64, 1000.0, 3000.0)) / 100.0
    flt[pad] = 0.0
    flt[~pad & (flt == 0)] = rng.choice([-1e-3, 1e-3])  # no accidental exact zeros in the data
    assert (flt < 0).mean() > 0.3
    res = seg.segment(flt, seg.Params(sigmas=(1.0, 2.0), block=48), log=lambda *_: None)
    assert np.array_equal(res.valid, ~pad)
    found = (res.mask & truth).sum() / truth.sum()
    assert found > 0.6, f"only {found:.0%} of the neuron is in the mask"
    near_truth = ndi.binary_dilation(truth, iterations=3)
    assert (res.mask & ~near_truth).sum() < 0.05 * res.mask.sum()


# --- padding fill before the tube filter --------------------------------------------


def edge_tube(noise=0.0):
    """A tube along X whose centre line is the last valid slice (z 11), as registration leaves it."""
    shape = (24, 40, 96)
    whole = ndi.gaussian_filter(tube(shape, (11, 20, 0), (11, 20, 95), 1.5).astype(np.float32), 0.7) * 30
    whole += noise * np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    valid = np.zeros(shape, bool)
    valid[:12] = True
    return whole, np.where(valid, whole, 0).astype(np.float32), valid


def test_fill_padding_mirrors_the_data_and_keeps_valid_voxels():
    _, cut, valid = edge_tube(noise=1.0)
    filled = seg.fill_padding(cut, valid)
    assert np.array_equal(filled[valid], cut[valid])
    # The edge slice is the mirror plane: slice 12 = slice 10, slice 13 = slice 9, ...
    for k in range(1, 12):
        assert np.array_equal(filled[11 + k], cut[11 - k])
    # Further out than the data is deep there is nothing to mirror: nearest valid value.
    assert np.array_equal(filled[23], cut[11])


def test_fill_padding_without_padding_changes_nothing():
    img = np.random.default_rng(0).standard_normal((6, 8, 10)).astype(np.float32)
    assert np.array_equal(seg.fill_padding(img, np.ones(img.shape, bool)), img)


def test_tube_on_the_padding_edge_keeps_its_response():
    whole, cut, valid = edge_tube()
    line = (11, 20, slice(15, 80))
    sigmas = (1.0, 2.0, 3.0)
    want = np.median(seg.tubeness(whole, sigmas)[line])
    with_zeros = np.median(seg.tubeness(cut, sigmas)[line])
    filled = np.median(seg.tubeness(seg.fill_padding(cut, valid), sigmas)[line])
    assert with_zeros < 0.9 * want  # the problem: the zero step weakens the filter
    assert abs(filled - want) < 0.05 * want


def test_padding_edge_without_a_tube_gives_no_response():
    # The fill must not draw lines along the edge: plain noise stays as weak there as inside.
    rng = np.random.default_rng(0)
    valid = np.ones((24, 48, 64), bool)
    valid[14:] = False
    img = np.where(valid, rng.standard_normal(valid.shape), 0).astype(np.float32)
    tube_resp = seg.tubeness(seg.fill_padding(img, valid), (1.0, 2.0, 3.0))
    assert np.percentile(tube_resp[13], 99) < 1.5 * np.percentile(tube_resp[6:9], 99)


def test_mask_follows_a_branch_along_the_padding_edge():
    # Cell body inside the data, one branch leaving it along the last valid slice.
    shape = (24, 48, 128)
    body, end = (11, 24, 20), (11, 24, 120)
    zz, yy, xx = np.indices(shape)
    truth = (zz - 11) ** 2 + (yy - 24) ** 2 + (xx - 20) ** 2 <= 5**2
    truth |= tube(shape, body, end, 1.5)
    img = 1000 + 60 * np.random.default_rng(0).standard_normal(shape)
    img += ndi.gaussian_filter(truth.astype(np.float32), 0.7) * 1500
    img = np.clip(img, 1, 65535).astype(np.uint16)
    img[12:] = 0
    res = seg.segment(img, seg.Params(seed=body, min_tile_area=100), log=lambda *_: None)
    assert res.mask[9:12, 22:27, 112:118].any(), "the branch on the padding edge is cut short"
    assert not res.mask[12:].any() and np.all(res.tubeness[12:] == 0) and np.all(res.cleaned[12:] == 0)


# --- tilted padding is one tile, not a staircase of them ----------------------------


def tilted_valid(shape=(40, 60, 240), step=24):
    """Registration tilt: the last valid slice drops by one every ``step`` columns."""
    zz, _, xx = np.indices(shape)
    return zz <= 34 - xx // step


def test_tilted_padding_is_one_tile():
    assert seg.infer_tiles(tilted_valid(), min_area=100).max() == 1


def test_tilted_tiles_stay_separate_from_each_other():
    # Two tiles, both tilted, ranges 8 slices apart at the seam: still two tiles.
    valid = tilted_valid()
    valid[:8, :, 120:] = False
    tiles = seg.infer_tiles(valid, min_area=100)
    assert tiles.max() == 2
    assert len(np.unique(tiles[:, :120])) == 1 and len(np.unique(tiles[:, 120:])) == 1


def valid_from_last(last, shape=(40, 60)):
    """Columns valid from slice 0 to ``last[y, x]`` (a (Y, X) array)."""
    return np.arange(shape[0])[:, None, None] <= last[None]


def test_tilt_with_a_step_too_narrow_to_be_a_tile_is_still_one():
    # A step narrower than min_area columns is merged into its neighbours, so the
    # large steps on either side of it are two slices apart: still one tilt.
    last = np.repeat([34, 33, 32, 31, 30], [40, 40, 10, 40, 40])
    stats = {}
    tiles = seg.infer_tiles(valid_from_last(np.tile(last, (60, 1))), min_area=1000, stats=stats)
    assert tiles.max() == 1
    assert stats["tiles_before_join"] == 4


def ragged_seam(right_last, ladder=False):
    """Two real tiles side by side: slices 0 to 30 on the left, 0 to ``right_last`` on the right.

    The seam is ragged, at x = 120 to 129 depending on the row. With ``ladder``, in rows 0
    to 5 columns 120 to 128 step down one slice at a time from 29: a ladder of small regions
    from one tile's range to the other's.
    """
    last = np.full((60, 240), 30)
    for y in range(60):
        last[y, 120 + 3 * (y % 4):] = right_last
    if ladder:
        for x in range(120, 129):
            last[:6, x] = 30 - (x - 119)
    return valid_from_last(last)


def test_real_tiles_are_not_joined_through_a_ragged_seam():
    # Each column of the ladder is within one slice of the next, but the tiles at its
    # two ends are 10 slices apart: two tiles, not one tilt.
    stats = {}
    tiles = seg.infer_tiles(ragged_seam(20, ladder=True), min_area=100, stats=stats)
    assert tiles.max() == 2
    assert len(np.unique(tiles[:, :120])) == 1 and len(np.unique(tiles[6:, 130:])) == 1
    assert stats["tile_joins"] == []
    assert stats["tile_joins_refused"] == [{"ranges": [[0, 20], [0, 30]], "step": 10}]


def test_real_tiles_one_slice_apart_are_joined_and_recorded():
    # Ranges one slice apart look exactly like a step of a tilt, so they are joined. The
    # join is recorded (segment.json) so it can be checked.
    stats = {}
    tiles = seg.infer_tiles(ragged_seam(29), min_area=100, stats=stats)
    assert tiles.max() == 1
    assert stats["tiles_before_join"] == 2
    assert stats["tile_joins"] == [{"tile": 1, "ranges": [[0, 29], [0, 30]]}]


def test_branch_keeps_its_brightness_across_tilted_padding():
    # A thick bright branch along a narrow step of the tilt fills much of that step. Read
    # as its own tile, the step's "noise" was the branch itself, and the branch was divided away.
    valid = tilted_valid()
    branch = np.zeros(valid.shape, bool)
    branch[20:30, 10:50, 52:68] = True
    img = np.random.default_rng(0).standard_normal(valid.shape) + 30.0 * branch
    img = np.where(valid, img, 0).astype(np.float32)
    clean = seg.flatten_background(img, valid, seg.infer_tiles(valid, min_area=100), block=64)
    assert np.median(clean[branch]) > 20


# --- background noise where the neuron is dense -------------------------------------


@pytest.mark.parametrize("share", [0.0, 0.1, 0.3])
def test_background_noise_ignores_the_neuron(share):
    # A block packed with dendrites: the bright voxels are cell, not background noise.
    values = np.random.default_rng(0).normal(5.0, 2.0, 4000)
    bright = int(share * values.size)
    values[:bright] += np.linspace(20, 120, bright)
    background, noise = seg._background_and_noise(values)
    assert abs(background - 5.0) < 0.2
    assert abs(noise - 2.0) < 0.2


def test_branch_is_not_dimmed_where_the_neuron_is_dense():
    # Two equally bright branches: one alone, one among many. Same brightness afterwards.
    shape = (4, 128, 256)
    img = np.random.default_rng(0).standard_normal(shape)
    img[:, 60:66, 20:120] += 40  # alone
    for y in range(8, 120, 12):  # one branch every 12 rows: a third to a half of the block
        img[:, y:y + 5, 150:250] += 40
    img = (img + 100).astype(np.float32)
    valid = np.ones(shape, bool)
    clean = seg.flatten_background(img, valid, seg.infer_tiles(valid), block=64)
    alone, dense = np.median(clean[:, 62, 40:100]), np.median(clean[:, 70, 170:230])
    assert abs(alone - dense) < 0.15 * alone
