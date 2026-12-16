"""The napari side of neuroimaging.cleanup, headless (napari's window-less ViewerModel)."""

import numpy as np
import pytest

pytest.importorskip("napari")
from napari.components import ViewerModel  # noqa: E402

from neuroimaging import cleanup  # noqa: E402
from neuroimaging.swc_edit import SwcEditor, Tree  # noqa: E402
from test_swc_edit import write_guide, write_tree  # noqa: E402


@pytest.fixture
def app(tmp_path):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((4, 130, 70), np.uint16), name="stack")
    viewer.dims.ndisplay = 3
    ed = SwcEditor(Tree.read(write_tree(tmp_path / "t.swc")), guide=Tree.read(write_guide(tmp_path / "g.swc")))
    return cleanup.CleanupApp(viewer, ed, tmp_path / "clean.swc", tmp_path / "t.swc", tmp_path / "g.swc")


def zyx(x, y, z=0):
    return np.array([z, y, x], float)


def test_click_select_delete_undo_add_save(app, tmp_path):
    names = [l.name for l in app.viewer.layers]
    assert names == ["stack", "guide", "guide selected", "tree", "added", "selected"]
    links = len(app.tree_layer.data)
    assert links == len(app.ed.alive) - 1
    looking_down = zyx(0, 0, 1)  # top view: the ray runs along z

    # click on the upper arm, near (20, 5): selects it; red shows the arm, its fork and twig
    assert app.pick(zyx(20.5, 5, -50), looking_down) is not None
    assert len(app.sel_layer.data) == 14
    assert "Deleting it removes 28 px" in app.viewer.text_overlay.text
    app.delete()
    assert len(app.tree_layer.data) == links - 14 and len(app.sel_layer.data) == 0
    assert "edits 1" in app.viewer.text_overlay.text and "not saved" in app.viewer.text_overlay.text

    app.undo()
    assert len(app.tree_layer.data) == links

    # a click far from every line selects nothing
    assert app.pick(zyx(60, 60, -50), looking_down) is None

    # shift-click the guide where it leaves the trunk; add it; it is drawn in orange
    assert app.pick(zyx(50, 0.5, -50), looking_down, guide=True) is not None
    assert "adds 20 px" in app.viewer.text_overlay.text
    app.add()
    assert len(app.added_layer.data) == 9  # x 40 -> 44 (42 lies on the tree) ... 58 -> 60

    app.save()
    assert (tmp_path / "clean.swc").exists() and (tmp_path / "clean.json").exists()
    assert "Saved clean.swc" in app.viewer.text_overlay.text
    assert "not saved" not in app.viewer.text_overlay.text


def test_keys_are_bound(app):
    bound = {str(k) for k in app.viewer.keymap}
    assert {"D", "Delete", "Backspace", "A", "U", "Ctrl+Z", "S", "Escape"} <= bound, bound


def test_root_cannot_be_selected(app):
    assert app.pick(zyx(0, 0, -50), zyx(0, 0, 1)) is not None  # a click at the root picks a branch beside it
    assert app.ed.root not in app.ed.preview_delete(app.sel)["nodes"]
