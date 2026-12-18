"""Lower-resolution copies of an SWC tree (neuroimaging.simplify)."""

import json

import numpy as np
import pytest

from neuroimaging import simplify as sp
from neuroimaging.swc_edit import Tree


def write_rows(path, rows, comment="test"):
    path.write_text(f"# {comment}\n" + "\n".join(" ".join(str(v) for v in r) for r in rows) + "\n")
    return path


def fork_tree(path, step=1.0, radius=lambda x, y: 2.0):
    """Root (cell body, radius 6) at the origin; a trunk along +x to x=60 that forks at
    x=30 into an arm going up (+y) for 40 px; a second stem along -x for 25 px.
    Points every ``step`` px; written children first, to check the reader does not care."""
    rows, nid = [], 0

    def add(x, y, parent, r=None, t=3):
        nonlocal nid
        nid += 1
        rows.append((nid, t, x, y, 0.0, radius(x, y) if r is None else r, parent))
        return nid

    root = add(0.0, 0.0, -1, r=6.0, t=1)
    p = root
    for x in np.arange(step, 30 + 1e-9, step):
        p = add(float(x), 0.0, p)
    fork = p
    for x in np.arange(30 + step, 60 + 1e-9, step):
        p = add(float(x), 0.0, p)
    p = fork
    for y in np.arange(step, 40 + 1e-9, step):
        p = add(30.0, float(y), p)
    p = root
    for x in np.arange(-step, -25 - 1e-9, -step):
        p = add(float(x), 0.0, p)
    return write_rows(path, rows[::-1])


def test_reads_any_order_and_finds_root(tmp_path):
    m = sp.Morphology.read(fork_tree(tmp_path / "t.swc"))
    assert m.ids[m.root] == 1
    assert len(m) == 1 + 60 + 40 + 25


def test_keeps_topology_branch_points_and_tips(tmp_path):
    m = sp.Morphology.read(fork_tree(tmp_path / "t.swc"))
    out = sp.resample(m, spacing=7.0)
    a, b = sp.summary(m), sp.summary(out)
    for k in ("sections", "branch_points", "tips", "stems"):
        assert a[k] == b[k]
    assert (a["branch_points"], a["tips"], a["stems"]) == (1, 3, 2)
    # every branch point and tip, and the root, is still there at the same place
    for key in m.key_points():
        assert np.min(np.linalg.norm(out.xyz - m.xyz[key], axis=1)) < 1e-9
    assert out.root == 0 and out.parent[0] == -1
    assert all(out.parent[i] < i for i in range(1, len(out)))  # parents before children
    assert list(out.ids) == list(range(1, len(out) + 1))


def test_straight_section_count(tmp_path):
    """A straight 100 px line, points every 1 px: spacing 10 gives 10 segments, 11 points;
    spacing 30 gives ceil(100 / 30) = 4 segments of 25 px."""
    rows = [(1, 1, 0.0, 0.0, 0.0, 3.0, -1)] + [(i + 1, 3, float(i), 0.0, 0.0, 2.0, i) for i in range(1, 101)]
    m = sp.Morphology.read(write_rows(tmp_path / "line.swc", rows))
    out = sp.resample(m, spacing=10.0)
    assert len(out) == 11
    np.testing.assert_allclose(np.diff(out.xyz[:, 0]), 10.0)
    out = sp.resample(m, spacing=30.0)
    assert len(out) == 5
    np.testing.assert_allclose(np.diff(out.xyz[:, 0]), 25.0)
    assert sp.max_deviation(m, out) < 1e-9


def test_short_sections_keep_only_their_end_points(tmp_path):
    m = sp.Morphology.read(fork_tree(tmp_path / "t.swc"))
    out = sp.resample(m, spacing=100.0)
    assert len(out) == len(m.key_points()) == 5  # root, fork, three tips


def test_radii_are_averaged_along_the_section_and_area_kept(tmp_path):
    """Radius tapering linearly along each section, plus a bump: the coarse copy keeps the
    taper and the membrane area within 2%."""
    def r(x, y):
        return 3.0 - 0.02 * abs(x) - 0.02 * y + (1.0 if 40 <= x <= 44 else 0.0)

    m = sp.Morphology.read(fork_tree(tmp_path / "t.swc", radius=r))
    for spacing in (3.0, 8.0, 15.0):
        out = sp.resample(m, spacing=spacing)
        a, b = sp.summary(m), sp.summary(out)
        assert b["total_length_px"] == pytest.approx(a["total_length_px"])  # straight sections
        assert b["area_px2"] == pytest.approx(a["area_px2"], rel=0.02)
        assert b["volume_px3"] == pytest.approx(a["volume_px3"], rel=0.03)
    # end points keep their own radius; the root keeps the cell body radius
    assert out.radius[out.root] == 6.0


def test_length_weighted_mean_radius(tmp_path):
    """Radius 1 on the first half of a straight 20 px line and 3 on the second: with one
    new point in the middle (spacing 10), it gets the mean over its window, 2."""
    rows = [(1, 1, 0.0, 0.0, 0.0, 1.0, -1)]
    for i in range(1, 21):
        rows.append((i + 1, 3, float(i), 0.0, 0.0, 1.0 if i < 10 else 3.0 if i > 10 else 2.0, i))
    m = sp.Morphology.read(write_rows(tmp_path / "step.swc", rows))
    out = sp.resample(m, spacing=10.0)
    assert len(out) == 3
    assert out.radius[1] == pytest.approx(2.0, abs=0.06)
    assert out.radius[2] == 3.0


def test_deviation_of_a_bent_section(tmp_path):
    """A right angle (20 px along x, then 20 px along y) resampled as a single chord:
    the corner is sqrt(2) * 10 px from it."""
    rows = [(1, 1, 0.0, 0.0, 0.0, 1.0, -1)]
    pts = [(float(i), 0.0) for i in range(1, 21)] + [(20.0, float(j)) for j in range(1, 21)]
    for k, (x, y) in enumerate(pts, start=2):
        rows.append((k, 3, x, y, 0.0, 1.0, k - 1))
    m = sp.Morphology.read(write_rows(tmp_path / "bend.swc", rows))
    out = sp.resample(m, spacing=100.0)
    assert len(out) == 2
    assert sp.max_deviation(m, out) == pytest.approx(np.sqrt(2) * 10)
    assert sp.max_deviation(m, sp.resample(m, spacing=20.0)) < 1e-9  # the corner is a new point


def test_soma_only(tmp_path):
    m = sp.Morphology.read(write_rows(tmp_path / "soma.swc", [(1, 1, 5.0, 5.0, 1.0, 4.0, -1)]))
    out = sp.resample(m, spacing=5.0)
    assert len(out) == 1
    s = sp.summary(out)
    assert (s["points"], s["sections"], s["tips"], s["total_length_px"]) == (1, 0, 0, 0.0)
    assert sp.max_deviation(m, out) == 0.0


def test_tip_at_a_branch_point(tmp_path):
    """A zero-length side twig (a tip on top of its branch point) and a one-step twig are kept."""
    rows = [(1, 1, 0.0, 0.0, 0.0, 3.0, -1)] + [(i + 1, 3, float(i), 0.0, 0.0, 1.0, i) for i in range(1, 31)]
    rows += [(32, 3, 15.0, 0.0, 0.0, 1.0, 16), (33, 3, 20.0, 1.0, 0.0, 1.0, 21)]
    m = sp.Morphology.read(write_rows(tmp_path / "twig.swc", rows))
    out = sp.resample(m, spacing=10.0)
    a, b = sp.summary(m), sp.summary(out)
    assert (b["branch_points"], b["tips"]) == (a["branch_points"], a["tips"]) == (2, 3)
    assert b["total_length_px"] == pytest.approx(a["total_length_px"])


def test_type_changes_are_kept(tmp_path):
    """Where the point type changes along a section (say dendrite to axon), both sides stay."""
    rows = [(1, 1, 0.0, 0.0, 0.0, 3.0, -1)]
    rows += [(i + 1, 3 if i <= 12 else 2, float(i), 0.0, 0.0, 1.0, i) for i in range(1, 31)]
    m = sp.Morphology.read(write_rows(tmp_path / "types.swc", rows))
    out = sp.resample(m, spacing=100.0)
    assert sorted(out.xyz[:, 0]) == [0.0, 12.0, 13.0, 30.0]
    assert list(out.type) == [1, 3, 2, 2]


def test_rejects_bad_input(tmp_path):
    with pytest.raises(ValueError, match="root"):
        sp.Morphology.read(write_rows(tmp_path / "two.swc", [(1, 1, 0, 0, 0, 1, -1), (2, 3, 1, 0, 0, 1, -1)]))
    with pytest.raises(ValueError, match="parent"):
        sp.Morphology.read(write_rows(tmp_path / "missing.swc", [(1, 1, 0, 0, 0, 1, -1), (2, 3, 1, 0, 0, 1, 9)]))
    m = sp.Morphology.read(fork_tree(tmp_path / "t.swc"))
    with pytest.raises(ValueError):
        sp.resample(m, spacing=0.0)


def test_round_trip_through_the_existing_readers(tmp_path):
    m = sp.Morphology.read(fork_tree(tmp_path / "t.swc"))
    out = sp.resample(m, spacing=6.0)
    path = out.write(tmp_path / "t_6px.swc", comment="test copy")
    text = path.read_text()
    assert text.startswith("# test copy\n# id type x y z radius parent\n")

    tree = Tree.read(path)  # the hand clean-up and radii steps' reader
    assert len(tree.parent) == len(out)
    assert sum(p < 0 for p in tree.parent.values()) == 1

    from neuroimaging.viz3d import read_swc_zyx  # what the 3D viewer draws from
    ids, parents, zyx = read_swc_zyx(path)
    assert len(ids) == len(out)
    np.testing.assert_allclose(zyx[:, [2, 1, 0]], out.xyz, atol=1e-3)
    assert set(parents[parents >= 0]) <= set(ids)

    again = sp.Morphology.read(path)
    assert sp.summary(again)["total_length_px"] == pytest.approx(sp.summary(out)["total_length_px"], abs=0.01)


def test_round_trip_through_navis(tmp_path):
    pytest.importorskip("navis")
    from neuroimaging.trace import read_swc

    m = sp.Morphology.read(fork_tree(tmp_path / "t.swc"))
    path = sp.resample(m, spacing=6.0).write(tmp_path / "t_6px.swc")
    n = read_swc(path)
    assert n.n_nodes == len(sp.Morphology.read(path))
    assert n.n_trees == 1


def test_drawn_by_viz3d(tmp_path):
    pytest.importorskip("napari")
    from napari.components import ViewerModel

    from neuroimaging.viz3d import add_swc, add_swc_radii

    m = sp.Morphology.read(fork_tree(tmp_path / "t.swc"))
    out = sp.resample(m, spacing=6.0)
    path = out.write(tmp_path / "t_6px.swc")
    viewer = ViewerModel()
    assert len(add_swc(viewer, path).data) == len(out) - 1  # one line per link
    assert len(add_swc_radii(viewer, path).data) == len(out)


def test_d_lambda_spacing():
    """NEURON's AC length constant: lambda_f = 1e5 * sqrt(d / (4 pi f Ra Cm)) um, d in um.
    d = 1 um, f = 100 Hz, Ra = 100 ohm cm, Cm = 1 uF/cm2: about 282 um."""
    lam = sp.lambda_f_um(diam_um=1.0, freq_hz=100.0, ra_ohm_cm=100.0, cm_uf_cm2=1.0)
    assert lam == pytest.approx(1e5 * np.sqrt(1.0 / (4 * np.pi * 100 * 100 * 1)))
    assert lam == pytest.approx(282.1, abs=0.1)


def test_d_lambda_mode_thicker_sections_get_fewer_points(tmp_path):
    """Two 200 px stems from the root, one radius 1 px and one radius 4 px: the thick one
    has twice the length constant (sqrt of 4), so about half the points."""
    rows = [(1, 1, 0.0, 0.0, 0.0, 5.0, -1)]
    nid = 1
    for sign, r in ((1, 1.0), (-1, 4.0)):
        p = 1
        for i in range(1, 201):
            nid += 1
            rows.append((nid, 3, sign * float(i), 0.0, 0.0, r, p))
            p = nid
    m = sp.Morphology.read(write_rows(tmp_path / "two.swc", rows))
    out = sp.resample(m, d_lambda=sp.DLambda(fraction=0.01, um_per_px=1.0))
    thin = int((out.xyz[:, 0] > 0).sum())
    thick = int((out.xyz[:, 0] < 0).sum())
    # thin: d = 2 um, lambda = 1e5 * sqrt(2 / (4 pi 100 100 1)) = 399 um -> 3.99 um steps -> 51 steps
    # (50 if the first link's wider radius at the root counts, as it does: mean radius 1.01 px);
    # thick: d = 8 um, lambda = 798 um -> 7.98 um steps -> 26 steps (25 with the root's radius)
    assert thin == 50
    assert thick == 26
    with pytest.raises(ValueError):
        sp.resample(m, spacing=5.0, d_lambda=sp.DLambda(fraction=0.1, um_per_px=1.0))


def test_cli_writes_levels_and_report(tmp_path):
    src = fork_tree(tmp_path / "neuron_radii.swc")
    outdir = tmp_path / "simplified"
    report = sp.main([str(src), "--spacing", "5", "10", "--out-dir", str(outdir)])
    assert (outdir / "neuron_radii_5px.swc").exists()
    assert (outdir / "neuron_radii_10px.swc").exists()
    saved = json.loads((outdir / "neuron_radii_simplified.json").read_text())
    assert saved == report
    assert [lv["file"] for lv in saved["levels"]] == ["neuron_radii_5px.swc", "neuron_radii_10px.swc"]
    lv = saved["levels"][0]
    for k in ("points", "sections", "branch_points", "tips", "total_length_px", "area_px2", "volume_px3",
              "change_pct", "max_deviation_px"):
        assert k in lv
    assert saved["original"]["points"] == len(sp.Morphology.read(src))
    assert lv["points"] < saved["original"]["points"]
    assert set(lv["change_pct"]) == {"points", "total_length_px", "area_px2", "volume_px3"}


def test_cli_single_output(tmp_path):
    src = fork_tree(tmp_path / "t.swc")
    sp.main([str(src), "--spacing", "2.5", "--out", str(tmp_path / "x.swc")])
    assert (tmp_path / "x.swc").exists()
    assert (tmp_path / "x.json").exists()
    with pytest.raises(SystemExit):
        sp.main([str(src), "--spacing", "2", "4", "--out", str(tmp_path / "y.swc")])
