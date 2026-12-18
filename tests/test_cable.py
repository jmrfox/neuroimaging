import time

import numpy as np
import pytest

from neuroimaging.cable import cable_mesh, has_radii, parent_index


def _dist_to_axis(v, a, b):
    """Distance of points ``v`` from the line through ``a`` and ``b``."""
    d = (b - a) / np.linalg.norm(b - a)
    rel = v - a
    return np.linalg.norm(rel - np.outer(rel @ d, d), axis=1)


def test_parent_index_maps_ids_to_rows():
    ids = np.array([10, 20, 30, 40])
    parents = np.array([-1, 10, 20, 99])  # 99 is not in the file: treated as a root
    assert parent_index(ids, parents).tolist() == [-1, 0, 1, -1]


def test_straight_segment_is_a_cylinder_with_closed_ends():
    zyx = np.array([[0.0, 0, 0], [0, 0, 10]])  # along x
    r = np.array([2.0, 2.0])
    sides = 8
    v, f, values = cable_mesh(zyx, r, np.array([-1, 0]), types=np.array([3, 3]), sides=sides)

    assert v.shape[1] == 3 and f.shape[1] == 3
    assert values.shape == (len(v),)
    assert f.min() >= 0 and f.max() < len(v)
    # the tube itself: two rings of `sides` vertices, 2 triangles per side
    rings = v[: 2 * sides]
    assert np.allclose(_dist_to_axis(rings, zyx[0], zyx[1]), 2.0)
    assert np.allclose(np.sort(np.unique(np.round(rings[:, 2], 9))), [0, 10])
    # both ends are open tube ends, so each gets a ball cap of the same radius
    assert np.all(_dist_to_axis(v, zyx[0], zyx[1]) <= 2.0 + 1e-9), "nothing sticks out of the cylinder"
    assert v[:, 2].min() == pytest.approx(-2.0) and v[:, 2].max() == pytest.approx(12.0)
    assert np.allclose(values, 2.0)


def test_cone_follows_the_radii():
    zyx = np.array([[0.0, 0, 0], [0, 5, 0]])  # along y
    r = np.array([3.0, 1.0])
    v, f, values = cable_mesh(zyx, r, np.array([-1, 0]), types=np.array([3, 3]), sides=10, caps=False)
    assert len(v) == 20 and len(f) == 20
    near = v[:, 1] < 2.5
    assert np.allclose(_dist_to_axis(v[near], zyx[0], zyx[1]), 3.0)
    assert np.allclose(_dist_to_axis(v[~near], zyx[0], zyx[1]), 1.0)
    assert np.allclose(values[near], 3.0) and np.allclose(values[~near], 1.0)


def test_unbranched_chain_shares_rings_and_does_not_twist():
    # a gently bending helix-like path: rings are shared, one per point
    t = np.linspace(0, 3 * np.pi, 60)
    zyx = np.stack([np.sin(t) * 5, np.cos(t) * 5, t * 4], axis=1)
    n = len(zyx)
    parent = np.arange(-1, n - 1)
    sides = 8
    v, f, _ = cable_mesh(zyx, np.full(n, 1.0), parent, types=np.full(n, 3), sides=sides, caps=False)
    assert len(v) == n * sides
    assert len(f) == (n - 1) * sides * 2
    rings = v.reshape(n, sides, 3)
    # each ring is round, centred on its point, and nearly perpendicular to the path
    assert np.allclose(np.linalg.norm(rings - zyx[:, None], axis=2), 1.0)
    normal = np.cross(rings[:, 0] - zyx, rings[:, sides // 4] - zyx)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    d = np.diff(zyx, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    path = np.vstack([d[:1], d[:-1] + d[1:], d[-1:]])
    path /= np.linalg.norm(path, axis=1, keepdims=True)
    assert np.all(np.abs((normal * path).sum(1)) > np.cos(np.radians(15)))
    # no twisting: from one ring to the next, the frame turns no more than the ring does
    # (parallel transport), so vertex j stays beside vertex j
    u = rings[:, 0] - zyx
    turn_u = np.arccos(np.clip((u[1:] * u[:-1]).sum(1), -1, 1))
    turn_n = np.arccos(np.clip((normal[1:] * normal[:-1]).sum(1), -1, 1))
    assert np.all(turn_u <= turn_n + 1e-6)


def test_wobbly_thick_run_rings_do_not_cut_through_each_other():
    # 1 px steps that wobble 0.6 px sideways (0, +, 0, -), 15 px wide: rings tilt ~30 degrees
    # apart, so without smoothing their rims cross by up to 7 px
    n = 40
    zyx = np.stack([np.zeros(n), 0.6 * np.array([0, 1, 1, 0] * 10), np.arange(n, dtype=float)], 1)
    v, _, _ = cable_mesh(zyx, np.full(n, 15.0), np.arange(-1, n - 1), types=np.full(n, 3),
                         sides=12, caps=False)
    rings = v.reshape(n, 12, 3)
    # rings stay in order along the run: each ring's rim moves forward, not back
    assert np.all(np.diff(rings[:, :, 2], axis=0)[5:-5] > 0)


def test_branch_point_gets_a_ball_and_children_start_there():
    # root -> 1 -> branch point 2 -> two children
    zyx = np.array([[0.0, 0, 0], [0, 0, 5], [0, 0, 10], [0, 5, 15], [0, -5, 15]])
    r = np.array([2.0, 2.0, 2.0, 1.0, 1.0])
    parent = np.array([-1, 0, 1, 2, 2])
    sides = 8
    v, _f, _values = cable_mesh(zyx, r, parent, types=np.full(5, 3), sides=sides)
    # every segment's faces exist, and a ball of the branch point's radius covers the joint
    near_bp = np.linalg.norm(v - zyx[2], axis=1)
    assert np.isclose(near_bp, 2.0).sum() >= sides * 2, "ball at the branch point"
    # each child tube starts at the branch point with the branch point's radius
    for child in (3, 4):
        start = np.isclose(_dist_to_axis(v, zyx[2], zyx[child]), 2.0) & np.isclose(
            np.linalg.norm(v - zyx[2], axis=1), 2.0)
        assert start.sum() >= sides


def test_counts_with_caps():
    zyx = np.array([[0.0, 0, 0], [0, 0, 5], [0, 0, 10], [0, 5, 15], [0, -5, 15]])
    parent = np.array([-1, 0, 1, 2, 2])
    sides = 8
    v0, f0, _ = cable_mesh(zyx, np.ones(5), parent, types=np.full(5, 3), sides=sides, caps=False)
    # rings: one per node on the trunk (0, 1, 2), a fresh ring at 2 for each child, and one per tip
    assert len(v0) == (3 + 2 + 2) * sides
    assert len(f0) == 4 * 2 * sides
    v1, f1, _ = cable_mesh(zyx, np.ones(5), parent, types=np.full(5, 3), sides=sides, caps=True)
    # balls at the root end, the branch point and the two tips
    assert len(v1) > len(v0) and len(f1) > len(f0)
    ball_v = (len(v1) - len(v0)) // 4
    assert (len(v1) - len(v0)) % 4 == 0 and ball_v > sides


def test_soma_is_a_ball_of_its_radius_and_children_start_at_their_own_width():
    zyx = np.array([[0.0, 0, 0], [0, 0, 12], [0, 0, 20]])
    r = np.array([10.0, 2.0, 2.0])
    types = np.array([1, 3, 3])
    v, _f, values = cable_mesh(zyx, r, np.array([-1, 0, 1]), types=types, sides=8, caps=False)
    d = np.linalg.norm(v - zyx[0], axis=1)
    soma = np.isclose(d, 10.0) & np.isclose(values, 10.0)
    assert soma.sum() > 20, "a ball of radius 10 at the soma"
    tube = ~soma
    # the dendrite starts at the soma centre with its own radius (2), not the soma's (10)
    assert np.allclose(_dist_to_axis(v[tube], zyx[0], zyx[2]), 2.0)


def test_zero_length_segment_is_harmless():
    zyx = np.array([[0.0, 0, 0], [0, 0, 5], [0, 0, 5], [0, 0, 10]])
    v, _f, _ = cable_mesh(zyx, np.ones(4), np.array([-1, 0, 1, 2]), types=np.full(4, 3), sides=8)
    assert np.all(np.isfinite(v))
    assert np.allclose(_dist_to_axis(v[: 4 * 8], zyx[0], zyx[3]), 1.0)


def test_positions_are_used_as_given():
    """Coordinates are world units already (z times the tracing z-scale): no rescaling here."""
    zyx = np.array([[0.0, 0, 0], [30, 0, 0]])  # along z, as a z-scaled tree would be
    v, _, _ = cable_mesh(zyx, np.array([1.0, 1.0]), np.array([-1, 0]), types=np.array([3, 3]), sides=8,
                         caps=False)
    assert v[:, 0].min() == pytest.approx(0) and v[:, 0].max() == pytest.approx(30)
    assert np.allclose(_dist_to_axis(v, zyx[0], zyx[1]), 1.0), "round in world units"


def test_sides_must_be_at_least_three():
    with pytest.raises(ValueError):
        cable_mesh(np.zeros((2, 3)), np.ones(2), np.array([-1, 0]), sides=2)


def test_has_radii():
    assert has_radii(np.array([1.0, 2.0, 3.0]))
    assert not has_radii(np.array([1.0, 1.0, 1.0]))
    assert not has_radii(np.array([0.0, 0.0]))
    # a soma radius alone does not count
    assert not has_radii(np.array([8.0, 1.0, 1.0]), types=np.array([1, 3, 3]))


def test_big_tree_is_fast():
    rng = np.random.default_rng(0)
    n = 17_000
    # a random tree with long unbranched runs, like a traced neuron
    parent = np.arange(-1, n - 1)
    jumps = rng.random(n) < 0.02
    parent[jumps] = (rng.random(jumps.sum()) * np.flatnonzero(jumps)).astype(int)
    parent[0] = -1
    zyx = np.zeros((n, 3))
    steps = rng.normal(size=(n, 3))
    for i in range(1, n):
        zyx[i] = zyx[parent[i]] + steps[i]
    t0 = time.perf_counter()
    v, f, _values = cable_mesh(zyx, rng.uniform(0.5, 3, n), parent, types=np.full(n, 3), sides=10)
    assert time.perf_counter() - t0 < 5
    assert np.all(np.isfinite(v)) and f.max() < len(v)


def test_triangles_face_outwards():
    zyx = np.array([[0.0, 0, 0], [0, 0, 10]])
    v, f, _ = cable_mesh(zyx, np.array([2.0, 2.0]), np.array([-1, 0]), types=np.array([3, 3]), sides=8)
    normal = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    centre = v[f].mean(1)
    # outward: away from the nearest point on the segment
    nearest = np.stack([np.zeros(len(f)), np.zeros(len(f)), np.clip(centre[:, 2], 0, 10)], 1)
    big = np.linalg.norm(normal, axis=1) > 1e-9
    assert np.all(((centre - nearest) * normal).sum(1)[big] > 0)
