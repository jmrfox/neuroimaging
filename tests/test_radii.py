"""Branch radii fitted to the image (neuroimaging.radii), on synthetic tubes of known radius."""

import numpy as np
import pytest
from scipy import ndimage as ndi

from neuroimaging import radii
from neuroimaging.swc_edit import SwcEditor, Tree

SHAPE = (31, 90, 140)
Z0, Y0 = 15, 45.3


def tube_volume(radius, crossing_at=None, cross_radius=3.0):
    """A solid round tube along x at (z 15, y 45.3), anti-aliased; optionally a second
    tube along y crossing it at x = ``crossing_at``, in the same plane."""
    zz, yy, xx = np.mgrid[0:SHAPE[0], 0:SHAPE[1], 0:SHAPE[2]]
    vol = np.zeros(SHAPE, np.float32)
    for dy in (-0.25, 0.25):
        for dz in (-0.25, 0.25):
            inside = ((yy - Y0 + dy) ** 2 + (zz - Z0 + dz) ** 2) <= radius**2
            inside &= (xx >= 10) & (xx <= 129)
            if crossing_at is not None:
                inside |= ((xx - crossing_at + dy) ** 2 + (zz - Z0 + dz) ** 2) <= cross_radius**2
            vol += inside / 4
    return vol


def image(vol, blur_xy, blur_z, seed=0):
    """Blurred like a microscope, scaled to a peak of 1000 over a background of 100, with
    noise of 10 (the real stack's branches stand well clear of its noise too)."""
    v = ndi.gaussian_filter(vol, (blur_z, blur_xy, blur_xy)) if blur_xy else vol
    v = v / v.max()
    return v * 1000 + np.random.default_rng(seed).normal(0, 10, v.shape).astype(np.float32) + 100


def straight_tree(tmp_path, old_radius=2.0):
    """SWC along the tube's centre line, 1 px apart, rooted at its left end."""
    lines = [f"{i + 1} {1 if i == 0 else 3} {x} {Y0} {Z0} {old_radius} {i if i else -1}"
             for i, x in enumerate(range(14, 127))]
    path = tmp_path / "tube.swc"
    path.write_text("\n".join(lines) + "\n")
    return Tree.read(path)


def fitted_along(tree, new, xmin=25, xmax=115):
    return np.array([new[n] for n in tree.parent if xmin <= tree.xyz[n][0] <= xmax])


@pytest.mark.parametrize("radius", [2.0, 3.0, 4.5])
def test_blurred_tube_radius_is_recovered(tmp_path, radius):
    """Microscope-like blur: 2.3 px sideways, 8 px along Z (longer than the tube is thick)."""
    tree = straight_tree(tmp_path)
    new, info, _ = radii.measure_radii(image(tube_volume(radius), 2.3, 8), tree, psf_sigma=2.3, log=lambda *_: None)
    r = fitted_along(tree, new)
    outside_body = info["points"] - info["outcome"].get("cell body", 0)
    fitted = sum(v for k, v in info["outcome"].items() if k.startswith("fitted"))
    assert fitted / outside_body > 0.9
    assert np.median(r) == pytest.approx(radius, abs=0.4), "within 0.4 px (noise matters near the blur limit)"
    assert r.std() < 0.35, "steady along the tube"


@pytest.mark.parametrize("radius", [2.0, 4.5])
def test_unblurred_tube_radius_within_twenty_percent(tmp_path, radius):
    """No blur at all: an in-focus cut through a sharp tube is flat-topped, so the round
    model reads it up to about 15% wide; the flat model gets it closer."""
    tree = straight_tree(tmp_path)
    img = image(tube_volume(radius), 0, 0)
    new, _, _ = radii.measure_radii(img, tree, psf_sigma=0.3, log=lambda *_: None)
    assert np.median(fitted_along(tree, new)) == pytest.approx(radius, rel=0.2)
    flat, _, _ = radii.measure_radii(img, tree, psf_sigma=0.3, model="flat", log=lambda *_: None)
    assert np.median(fitted_along(tree, flat)) == pytest.approx(radius, rel=0.1)


def test_crossing_branch_does_not_inflate_the_width(tmp_path):
    tree = straight_tree(tmp_path)
    img = image(tube_volume(2.5, crossing_at=70), 2.3, 8)
    new, info, _ = radii.measure_radii(img, tree, psf_sigma=2.3, log=lambda *_: None)
    near = fitted_along(tree, new, 60, 80)
    far = fitted_along(tree, new, 25, 50)
    # the crossing branch raises the background along the profile, which the fit absorbs;
    # without the guards a profile through it would read as a branch about 10 px wide
    assert near.max() < np.median(far) + 0.7, f"near the crossing: max {near.max():.2f}, elsewhere {np.median(far):.2f}"


def test_tube_thinner_than_the_blur_is_flagged_and_reported_at_the_resolution_limit(tmp_path):
    """The blur limit: a tube of radius 0.6 px under 2.3 px blur cannot be resolved. Its
    points are flagged and reported at the resolution limit (about 0.75 x the blur)."""
    tree = straight_tree(tmp_path)
    limit = radii.resolution_limit(2.3)
    assert 1.6 < limit < 1.9
    new, info, _ = radii.measure_radii(image(tube_volume(0.6), 2.3, 8), tree, psf_sigma=2.3, log=lambda *_: None)
    r = fitted_along(tree, new)
    assert r.min() >= limit - 1e-9 and np.median(r) < 2.5
    assert info["share_below_resolution_limit"] > 0.5
    # a resolved tube is not flagged
    _, info3, _ = radii.measure_radii(image(tube_volume(3.0), 2.3, 8), tree, psf_sigma=2.3, log=lambda *_: None)
    assert info3["share_below_resolution_limit"] < 0.05


@pytest.mark.parametrize("use_mask", [True, False])
def test_saturated_tube_is_not_read_too_wide(tmp_path, use_mask):
    """The camera clips the top of a bright branch at 60% of its peak. A plain fit reads the
    flat top as a wider branch; the clipped model recovers the radius, both when the
    saturated pixels are known (``saturated``) and from the flat top alone."""
    tree = straight_tree(tmp_path)
    clean = image(tube_volume(4.5), 2.3, 8)
    ceiling = 100 + 0.6 * (clean.max() - 100)
    img = np.minimum(clean, ceiling)
    new, info, _ = radii.measure_radii(img, tree, psf_sigma=2.3, saturated=(img >= ceiling) if use_mask else None,
                                       log=lambda *_: None)
    assert np.median(fitted_along(tree, new)) == pytest.approx(4.5, abs=0.4)
    assert info["share_clipped_top"] > 0.5


def test_branch_points_are_capped_at_the_parent_radius(tmp_path):
    """A parent of radius 2 splits into two children whose first stretch reads 5 (their
    profiles merge with each other): within 20 px of the branch point they are capped at
    2; further out they keep their own values."""
    lines, nid = [], 0

    def add(xyz, parent):
        nonlocal nid
        nid += 1
        lines.append(f"{nid} {1 if parent < 0 else 3} {xyz[0]} {xyz[1]} 5 1 {parent}")
        return nid

    prev = add((0, 50), -1)
    for x in range(1, 61):
        prev = add((x, 50), prev)
    junction = prev
    for dy in (1, -1):
        p = junction
        for k in range(1, 51):
            p = add((60 + k, 50 + dy * 0.3 * k), p)
    path = tmp_path / "y.swc"
    path.write_text("\n".join(lines) + "\n")
    tree = Tree.read(path)
    ed = SwcEditor(tree)
    r = {n: (2.0 if tree.xyz[n][0] <= 60 else 5.0) for n in ed.alive}
    capped = radii.cap_at_junctions(tree, ed.alive, ed.root, r)
    dist = {n: np.linalg.norm(tree.xyz[n][:2] - tree.xyz[junction][:2]) for n in ed.alive}
    assert all(r[n] == 2.0 for n in ed.alive if tree.xyz[n][0] > 60 and dist[n] <= 19)
    assert all(r[n] == 5.0 for n in ed.alive if tree.xyz[n][0] > 60 and dist[n] > 21)
    assert len(capped) > 30


def test_cell_body_leaves_out_dendrite_bases():
    """A round cell body of radius 15 with two thick, brighter dendrites leaving it: the
    measured radius stays near 15."""
    yy, xx = np.mgrid[0:200, 0:200]
    plane = np.where(np.hypot(xx - 100, yy - 100) <= 15, 1000.0, 50.0)
    plane[(np.abs(yy - 100) <= 6) & (xx < 100)] = 1500.0  # thick trunk to the left
    plane[(np.abs(xx - 100) <= 4) & (yy > 100)] = 1200.0  # another one downwards
    plane = ndi.gaussian_filter(plane, 1.5)
    soma = radii.soma_rays(plane, (100, 100))
    assert soma["radius"] == pytest.approx(15, abs=1.0)
    assert soma["n_cut"] >= 4


def test_write_reload_and_area_volume(tmp_path):
    tree = straight_tree(tmp_path, old_radius=2.0)
    ed = SwcEditor(tree)
    new = {n: 3.0 for n in ed.alive}
    out = radii.write_swc_radii(tree, new, tmp_path / "r.swc", "test")
    rows = np.loadtxt(out, comments="#", ndmin=2)
    assert np.allclose(rows[:, 5], 3.0) and rows[0, 6] == -1 and np.all(rows[1:, 6] < rows[1:, 0])
    # a cylinder of radius 3 and length L (from the cell body's surface), plus a sphere of radius 3
    length = 112 - 3.0
    area, vol = radii.area_volume(tree, new, ed.alive, ed.root)
    assert area == pytest.approx(2 * np.pi * 3 * length + 4 * np.pi * 9, rel=1e-6)
    assert vol == pytest.approx(np.pi * 9 * length + 4 / 3 * np.pi * 27, rel=1e-6)


def test_cli_never_overwrites_input(tmp_path):
    tree_path = tmp_path / "tube.swc"
    straight_tree(tmp_path)
    with pytest.raises(SystemExit):
        radii.main([str(tmp_path / "img.tif"), str(tree_path), "--out", str(tree_path)])
