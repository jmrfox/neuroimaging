"""SWC tracing and clean-up, on the synthetic volume from test_segment_mesh.

The volume has a cell body with three branches (one crossing a tile edge) and a stray
tube that never touches the cell. Tracer tests skip cleanly when the tracer is missing.
"""

import shutil
import subprocess

import numpy as np
import pytest

from neuroimaging import segment as seg
from test_segment_mesh import BODY, make_volume

navis = pytest.importorskip("navis")
from neuroimaging import trace  # noqa: E402

SEED_XYZ = np.array([BODY[2], BODY[1], BODY[0]], float)


@pytest.fixture(scope="module")
def outputs(tmp_path_factory):
    """Run segment on the synthetic volume; return its output folder."""
    out = tmp_path_factory.mktemp("trace")
    img, _, _ = make_volume()
    res = seg.segment(img, seg.Params(sigmas=(1.0, 2.0), block=48), log=lambda *_: None)
    seg.save(res, out, seg.Params(), out / "in.tif")
    return out


def check_rooted_swc(path, seed_xyz=SEED_XYZ, max_root_dist=4.0):
    rows = np.loadtxt(path, comments="#", ndmin=2)
    ids, parents = rows[:, 0].astype(int), rows[:, 6].astype(int)
    assert list(ids) == list(range(1, len(ids) + 1)), "ids must be 1..N"
    assert (parents == -1).sum() == 1, "exactly one root"
    assert parents[0] == -1, "the root comes first"
    assert np.all(parents[1:] < ids[1:]), "every parent comes before its child"
    assert np.linalg.norm(rows[0, 2:5] - seed_xyz) <= max_root_dist, "root at the cell body"
    return rows


def write_two_trees(path):
    """A Y-shaped tree at the seed and a separate straight tree far away."""
    lines = ["# test"]
    pts = [(SEED_XYZ + [i, 0, 0], i) for i in range(0, 30)]  # 1..30 along x
    for k, (p, _) in enumerate(pts, start=1):
        lines.append(f"{k} 3 {p[0]} {p[1]} {p[2]} 1 {k - 1 if k > 1 else -1}")
    k0 = len(pts)
    for j in range(1, 15):  # side branch from node 15, 14 px long
        p = SEED_XYZ + [14, j, 0]
        lines.append(f"{k0 + j} 3 {p[0]} {p[1]} {p[2]} 1 {15 if j == 1 else k0 + j - 1}")
    k1 = k0 + 14
    for j in range(1, 20):  # separate tree
        p = SEED_XYZ + [j, -25, 0]
        lines.append(f"{k1 + j} 3 {p[0]} {p[1]} {p[2]} 1 {-1 if j == 1 else k1 + j - 1}")
    path.write_text("\n".join(lines) + "\n")
    return path


def test_keep_rooted_tree_drops_other_tree_and_roots_at_seed(tmp_path):
    raw = trace.read_swc(write_two_trees(tmp_path / "two.swc"))
    tree, info = trace.keep_rooted_tree(raw, SEED_XYZ + [2, 0, 0], prune=0)
    assert info["trees_before"] == 2
    assert 0.6 < info["cable_share_kept"] < 0.8
    rows = check_rooted_swc(trace.write_swc(trace.renumber(tree), tmp_path / "kept.swc"),
                            seed_xyz=SEED_XYZ + [2, 0, 0], max_root_dist=0.5)
    assert np.all(rows[:, 3] >= SEED_XYZ[1] - 0.5), "the far tree (y - 25) is gone"
    m = trace.measure(tree, SEED_XYZ, sholl_step=5)
    assert m["branch_points"] >= 1 and m["tips"] >= 3  # rooted mid-branch: 2 ends + side branch
    assert 40 < m["cable_length_px"] < 46


def test_prune_removes_short_spur(tmp_path):
    raw = trace.read_swc(write_two_trees(tmp_path / "two.swc"))
    pruned, _ = trace.keep_rooted_tree(raw, SEED_XYZ, prune=20)  # side branch is 14 px
    assert trace.measure(pruned, SEED_XYZ)["tips"] == 1


def write_bumpy_trunk(path):
    """A thick trunk (radius 4, 200 px along x) with five short bumps (7 px from the
    centre line, like spines) and one long real side branch (radius 2, 60 px), which
    itself carries two bumps scaled to its thinner radius (4 px)."""
    rows, nid = [], 0

    def add(x, y, r, parent):
        nonlocal nid
        nid += 1
        rows.append(f"{nid} 3 {x} {y} 0 {r} {parent}")
        return nid

    trunk = {}
    prev = -1
    for x in range(0, 201, 2):
        prev = trunk[x] = add(x, 0, 4, prev)
    for x0 in (20, 50, 80, 110, 170):  # bumps: 7 px from the centre line < 3 x 4
        p = trunk[x0]
        for y in range(2, 8, 2):
            p = add(x0, y if x0 != 110 else -y, 4, p)
        p = add(x0, 7 if x0 != 110 else -7, 1, p)
    side, p = {}, trunk[140]
    for y in range(-2, -62, -2):  # the real side branch, 60 px long
        p = side[y] = add(140, y, 2, p)
    for y0 in (-20, -40):  # bumps on the side branch: 4 px < 3 x 2
        q = add(142, y0, 2, side[y0])
        add(144, y0, 1, q)
    path.write_text("# bumpy trunk\n" + "\n".join(rows) + "\n")
    return path


def test_relative_prune_removes_bumps_keeps_real_branch(tmp_path):
    raw = trace.read_swc(write_bumpy_trunk(tmp_path / "bumpy.swc"))
    before = trace.measure(raw, [0, 0, 0])
    assert before["tips"] == 1 + 5 + 1 + 2  # trunk end, bumps, side branch end, side bumps
    pruned, spines = trace.prune_relative(raw, k=3)
    m = trace.measure(pruned, [0, 0, 0])
    assert m["tips"] == 2 and m["branch_points"] == 1, "only trunk end and side branch remain"
    assert sum(spines.values()) == 7
    ys = pruned.nodes.y.to_numpy()
    assert ys.min() <= -59, "the 60 px side branch is kept whole"
    assert ys.max() <= 0.5, "the bumps above the trunk are gone"
    # a fixed 5 px cut, small enough for the thin branch, removes its bumps but keeps all
    # five on the thick trunk: a fixed length cannot suit both thicknesses
    assert trace.measure(trace.prune_relative(raw, k=0.01, floor=5)[0], [0, 0, 0])["tips"] == 7

    # spine counts survive renumbering and are reported per unbranched segment
    rows, new = trace.renumber(pruned, return_map=True)
    segs = trace.branch_segments(rows, {new[n]: c for n, c in spines.items() if n in new})
    assert sum(s["spines"] for s in segs) == 7
    side = max(segs, key=lambda s: -min(rows[s["to_node"] - 1][3], 0))  # ends lowest in y
    assert side["spines"] == 2 and 58 < side["length_px"] < 62


def test_relative_prune_keeps_a_forked_ending(tmp_path):
    """If every branch at a junction is short, the longest stays: the dendrite ends there."""
    lines = ["# fork", "1 3 0 0 0 3 -1"]
    for i in range(2, 22):
        lines.append(f"{i} 3 {(i - 1) * 2} 0 0 3 {i - 1}")  # 40 px stem
    lines += ["22 3 42 2 0 1 21", "23 3 44 4 0 1 22", "24 3 42 -1 0 1 21"]  # 5.7 and 2.2 px arms
    path = tmp_path / "fork.swc"
    path.write_text("\n".join(lines) + "\n")
    pruned, spines = trace.prune_relative(trace.read_swc(path), k=3)  # limit 9 px at node 21
    assert pruned.n_nodes == 23 and sum(spines.values()) == 1


def test_overlap_identical_and_shifted(tmp_path):
    a, _ = trace.keep_rooted_tree(trace.read_swc(write_two_trees(tmp_path / "a.swc")), SEED_XYZ, prune=0)
    assert trace.overlap(a, a, tol=1) == (1.0, 1.0)
    shifted = a.copy()
    shifted.nodes["z"] += 10
    assert trace.overlap(a, shifted, tol=5) == (0.0, 0.0)


@pytest.fixture(scope="module")
def kimimaro_swc(outputs):
    pytest.importorskip("kimimaro")
    import tifffile

    mask = tifffile.imread(outputs / "mask.tif").astype(bool)
    return trace.run_kimimaro(mask, outputs / "kimimaro_raw.swc", parallel=1)


def test_kimimaro_tree_is_valid_and_rooted(kimimaro_swc, tmp_path):
    tree, info = trace.keep_rooted_tree(trace.read_swc(kimimaro_swc), SEED_XYZ, prune=5, smooth=5)
    check_rooted_swc(trace.write_swc(trace.renumber(tree), tmp_path / "k.swc"))
    m = trace.measure(tree, SEED_XYZ)
    assert m["tips"] >= 3  # three branches
    assert 150 < m["cable_length_px"] < 230  # branches total about 184 px


def _pytube_ready() -> bool:
    """PyTube is built and cached for uvx (no network): else its test skips."""
    if not shutil.which("uvx"):
        return False
    cmd = ["uvx", "--offline", "--python", trace.PYTUBE_PYTHON, "--from", trace.PYTUBE_GIT,
           "python", "-c", "import pyneutube"]
    try:
        return subprocess.run(cmd, capture_output=True, timeout=120).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.mark.skipif(not _pytube_ready(), reason="PyTube not built (run neuroimaging.trace once online)")
def test_pytube_whole_wrapper(outputs):
    report = trace.main(["--out", str(outputs), "--n-jobs", "2", "--prune", "5"])
    for name in ("pytube", "kimimaro"):
        # Inside the cell body (radius 5). PyTube's root has landed 0.4 to 4.4 px from the
        # seed depending on the noise, so 4 px was too tight a cut for "at the cell body".
        check_rooted_swc(outputs / f"{name}.swc", max_root_dist=5.0)
        assert report["tracings"][name]["tips"] >= 3
        # ...and a lost branch cannot hide behind a good root: branches total about 184 px
        # (PyTube's cable has been 159 to 182 px across noise draws).
        assert 140 < report["tracings"][name]["cable_length_px"] < 230
    check_rooted_swc(outputs / "neuron.swc")
    # the stray tube is traced by PyTube but dropped as a separate tree
    assert report["tracings"]["pytube"]["trees_before"] >= 2
    rows = np.loadtxt(outputs / "pytube.swc", comments="#", ndmin=2)
    assert not np.any(np.abs(rows[:, 3] - 12) < 3), "no node on the stray tube's row (y = 12)"
    assert report["agreement"]["pytube_within_tol_of_kimimaro"] > 0.8
    assert (outputs / "sholl.png").exists()
    assert report["main"] == "kimimaro"
    assert (outputs / "neuron.swc").read_text().splitlines()[2:] == (outputs / "kimimaro.swc").read_text().splitlines()[2:]
