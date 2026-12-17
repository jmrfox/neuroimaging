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
