"""Hand clean-up of an SWC tree (the logic behind neuroimaging.cleanup), no napari."""

import json

import numpy as np
import pytest

from neuroimaging import swc_edit as se


def write_tree(path):
    """Root at (0, 0, 0); a trunk along +x to x=40 that forks at x=20 into an upper arm
    (to y=+20) and the rest of the trunk; the upper arm forks again at y=10 into a short
    twig. A second branch leaves the root along -x for 30 px. Node spacing 2 px."""
    rows, nid = [], 0

    def add(x, y, parent):
        nonlocal nid
        nid += 1
        rows.append(f"{nid} {1 if parent < 0 else 3} {x} {y} 0 1.5 {parent}")
        return nid

    root = add(0, 0, -1)
    p = root
    for x in range(2, 21, 2):
        p = add(x, 0, p)
    fork = p
    for x in range(22, 41, 2):
        p = add(x, 0, p)
    p = fork
    upper = {}
    for y in range(2, 21, 2):
        p = upper[y] = add(20, y, p)
    p = upper[10]
    for x in range(22, 29, 2):
        p = add(x, 10, p)
    p = root
    for x in range(-2, -31, -2):
        p = add(x, 0, p)
    path.write_text("# test tree\n" + "\n".join(rows[::-1]) + "\n")  # children before parents
    return path


def write_guide(path):
    """A guide tree with one branch that runs along the trunk's end (x 30..40) and then
    goes on to x=60, and one far away."""
    lines, nid = [], 0
    for x in range(30, 61, 2):
        nid += 1
        lines.append(f"{nid} 3 {x} 0.5 0 1 {nid - 1 if nid > 1 else -1}")
    start = nid + 1
    for y in range(100, 121, 2):
        nid += 1
        lines.append(f"{nid} 3 0 {y} 0 1 {nid - 1 if nid > start else -1}")
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def editor(tmp_path):
    return se.SwcEditor(se.Tree.read(write_tree(tmp_path / "t.swc")),
                        guide=se.Tree.read(write_guide(tmp_path / "g.swc")))


def check_valid(path):
    rows = np.loadtxt(path, comments="#", ndmin=2)
    ids, parents = rows[:, 0].astype(int), rows[:, 6].astype(int)
    assert list(ids) == list(range(1, len(ids) + 1))
    assert parents[0] == -1 and (parents == -1).sum() == 1
    assert np.all(parents[1:] < ids[1:]) and np.all(parents[1:] >= 1)
    return rows


def test_branches_and_summary(editor):
    s = editor.summary()
    assert s["tips"] == 4  # trunk end, upper arm end, twig, left branch
    assert s["branch_points"] == 2  # trunk fork, upper fork (the root does not count, as in navis)
    assert s["cable_px"] == pytest.approx(40 + 20 + 8 + 30)
    assert len(editor.branches()) == 6


def test_delete_removes_branch_and_everything_downstream_and_undo_restores(editor):
    upper_start = editor.branch_of(next(n for n, p in editor.tree.xyz.items() if tuple(p[:2]) == (20, 4)))
    prev = editor.preview_delete(upper_start)
    assert prev["cable_px"] == pytest.approx(10 + 10 + 8)  # arm to fork, arm beyond, twig
    assert prev["tips"] == 2
    editor.delete(upper_start)
    s = editor.summary()
    assert s["tips"] == 2 and s["cable_px"] == pytest.approx(70) and s["edits"] == 1
    # the trunk fork is no longer a branch point: the trunk is now one branch from the root
    assert s["branch_points"] == 0
    # delete the left branch too, then undo both, one step at a time
    left = editor.branch_of(next(n for n, p in editor.tree.xyz.items() if p[0] == -10))
    editor.delete(left)
    assert editor.summary()["cable_px"] == pytest.approx(40)
    editor.undo()
    assert editor.summary()["cable_px"] == pytest.approx(70)
    editor.undo()
    assert editor.summary() == editor.start
    assert editor.undo() is None


def test_root_is_never_deleted(editor):
    assert editor.branch_of(editor.root) is None
    with pytest.raises(KeyError):
        editor.delete(editor.root)
    for b in list(editor.branches()):  # deleting every branch leaves the root alone
        if b in editor.branches():
            editor.delete(b)
    assert editor.alive == {editor.root}


def test_add_guide_branch_attaches_only_the_new_part(editor):
    gb = editor.guide_branches()
    near = next(b for b, nodes in gb.items() if editor.guide.xyz[nodes[0]][0] == 30)
    far = next(b for b in gb if b != near)
    assert not editor.plan_add(far)["ok"]
    with pytest.raises(ValueError):
        editor.add_from_guide(far)
    edit = editor.add_from_guide(near)
    anchor = editor.tree.xyz[edit["anchor"]]
    assert anchor[0] == 40, "attached at the trunk's end, where the guide leaves the tree"
    assert edit["cable_px"] == pytest.approx(20, abs=1)
    assert editor.summary()["cable_px"] == pytest.approx(98 + 20, abs=1)
    assert editor.summary()["tips"] == 4  # the trunk end moved out to x=60
    editor.undo()
    assert editor.summary() == editor.start


def test_save_reload_roundtrip_and_never_overwrite(editor, tmp_path):
    editor.delete(editor.branch_of(next(n for n, p in editor.tree.xyz.items() if tuple(p[:2]) == (20, 4))))
    editor.add_from_guide(next(b for b, nodes in editor.guide_branches().items()
                               if editor.guide.xyz[nodes[0]][0] == 30))
    out, log = editor.save(tmp_path / "out" / "clean.swc", source=tmp_path / "t.swc")
    rows = check_valid(out)
    assert np.allclose(rows[0, 2:5], 0), "root at the cell body"
    again = se.SwcEditor(se.Tree.read(out))
    assert again.summary() | {"edits": 2} == editor.summary()
    entry = json.loads(log.read_text())
    assert [e["action"] for e in entry["edits"]] == ["delete", "add"]
    assert entry["before"]["tips"] == 4
    with pytest.raises(ValueError):
        editor.save(tmp_path / "t.swc", source=tmp_path / "t.swc")


def test_navis_reads_the_saved_tree(editor, tmp_path):
    navis = pytest.importorskip("navis")
    editor.delete(editor.branch_of(next(n for n, p in editor.tree.xyz.items() if p[0] == -10)))
    out, _ = editor.save(tmp_path / "c.swc")
    n = navis.read_swc(str(out))
    assert n.n_trees == 1 and n.n_leafs >= 2
    assert n.n_branches == editor.summary()["branch_points"]
    assert n.cable_length == pytest.approx(68)


def test_click_picks_the_front_point_on_the_ray():
    pts = np.array([[0, 0, 0], [10, 0, 0.5], [0, 30, 0]], float)
    # looking along +x through y=0: points 0 and 1 are both on the ray; 0 is in front
    assert se.nearest_to_ray(pts, origin=[-50, 0, 0], direction=[1, 0, 0], tol=3) == 0
    assert se.nearest_to_ray(pts, origin=[-50, 28, 0], direction=[1, 0, 0], tol=3) == 2
    assert se.nearest_to_ray(pts, origin=[-50, 15, 0], direction=[1, 0, 0], tol=3) is None
