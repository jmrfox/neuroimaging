import numpy as np
import pytest

pytest.importorskip("napari")
from napari.components import ViewerModel  # noqa: E402

from neuroimaging.viz3d import GAMMA, add_stack  # noqa: E402


def make_stack() -> np.ndarray:
    """Small stack: half zero padding, the rest values 1000..1999."""
    stack = np.zeros((4, 20, 10), dtype=np.uint16)
    stack[:, 10:, :] = 1000 + np.arange(4 * 10 * 10, dtype=np.uint16).reshape(4, 10, 10) % 1000
    return stack


def test_layer_setup():
    viewer = ViewerModel()
    layer = add_stack(viewer, make_stack(), z_scale=2.5)

    assert viewer.dims.ndisplay == 3
    assert tuple(layer.scale) == (2.5, 1, 1)
    assert layer.gamma == pytest.approx(GAMMA)
    assert layer.rendering == "mip"
    lo, hi = layer.contrast_limits
    assert lo >= 1000, "zero padding should not pull the low limit down"
    assert hi <= 1999


def test_downsample_keeps_full_resolution_coordinates():
    viewer = ViewerModel()
    layer = add_stack(viewer, make_stack(), downsample=2)

    assert layer.data.shape == (4, 10, 5)
    assert tuple(layer.scale) == (1, 2, 2)


def test_downsample_rejects_zero():
    with pytest.raises(ValueError):
        add_stack(ViewerModel(), make_stack(), downsample=0)


def test_mask_layer_matches_stack_scale():
    from neuroimaging.viz3d import add_mask

    viewer = ViewerModel()
    mask = make_stack() > 1500
    layer = add_mask(viewer, mask, z_scale=2.5, downsample=2)
    assert layer.data.shape == (4, 10, 5)
    assert tuple(layer.scale) == (2.5, 2, 2)
    assert set(np.unique(layer.data)) <= {0, 1}


def test_mesh_layer_from_saved_file(tmp_path):
    import trimesh

    from neuroimaging.mesh import load_mesh_zyx, save_mesh
    from neuroimaging.viz3d import add_mesh

    box = trimesh.creation.box(extents=(10, 4, 2))  # x, y, z
    save_mesh(box, tmp_path / "box", formats=("ply",))
    verts, faces = load_mesh_zyx(tmp_path / "box.ply")
    layer = add_mesh(ViewerModel(), verts, faces)
    span = verts.max(0) - verts.min(0)
    assert np.allclose(span, (2, 4, 10))  # z, y, x: the long side is X
    assert layer.data[1].shape == faces.shape


def _box_zyx():
    import trimesh

    box = trimesh.creation.box(extents=(10, 4, 2))
    return np.asarray(box.vertices)[:, ::-1].copy(), np.asarray(box.faces)


@pytest.mark.parametrize("with_mask", [False, True])
def test_side_by_side_two_panels_image_and_mesh(with_mask):
    from neuroimaging.viz3d import add_mask, add_mesh, side_by_side

    viewer = ViewerModel()
    image = add_stack(viewer, make_stack())
    mask = add_mask(viewer, make_stack() > 1500) if with_mask else None
    mesh = add_mesh(viewer, *_box_zyx())
    side_by_side(viewer, mesh)

    layers = list(viewer.layers)
    assert viewer.grid.enabled
    assert viewer.grid.actual_shape(layers) == (1, 2)  # exactly two panels, no empty ones
    pos = {layer.name: viewer.grid.position(i, layers) for i, layer in enumerate(layers)}
    assert pos[image.name] == (0, 0)
    assert pos[mesh.name] == (0, 1)
    if with_mask:
        assert pos[mask.name] == (0, 0)  # the mask overlays the image's panel


def test_side_by_side_off_by_default():
    from neuroimaging.viz3d import add_mesh

    viewer = ViewerModel()
    add_stack(viewer, make_stack())
    add_mesh(viewer, *_box_zyx())
    assert not viewer.grid.enabled


def test_side_by_side_needs_mesh():
    from neuroimaging.viz3d import main

    with pytest.raises(SystemExit):
        main(["missing.tif", "--side-by-side"])


def _write_swc(path):
    # root at (x 1, y 2, z 3), two children
    path.write_text("# test\n1 1 1 2 3 1 -1\n2 3 5 2 3 1 1\n3 3 1 6 3 1 1\n")
    return path


def test_swc_layer_draws_one_line_per_link(tmp_path):
    from neuroimaging.viz3d import add_swc, read_swc_zyx

    path = _write_swc(tmp_path / "t.swc")
    ids, parents, zyx = read_swc_zyx(path)
    assert np.allclose(zyx[0], (3, 2, 1))  # (z, y, x)
    layer = add_swc(ViewerModel(), path, color="magenta")
    assert layer.data.shape == (2, 2, 3)
    assert np.allclose(layer.data[0, 0], (3, 2, 1))  # starts at the root
    assert np.allclose(layer.data[0, 1], (0, 0, 4))  # direction to child 2 (x + 4)


def test_side_by_side_keeps_swc_with_image(tmp_path):
    from neuroimaging.viz3d import add_mesh, add_swc, side_by_side

    viewer = ViewerModel()
    add_stack(viewer, make_stack())
    swc = add_swc(viewer, _write_swc(tmp_path / "t.swc"))
    mesh = add_mesh(viewer, *_box_zyx())
    side_by_side(viewer, mesh)
    layers = list(viewer.layers)
    assert viewer.grid.actual_shape(layers) == (1, 2)
    assert viewer.grid.position(layers.index(swc), layers) == (0, 0)


def test_swc_radii_draws_one_ball_per_point_sized_by_radius(tmp_path):
    from neuroimaging.viz3d import add_swc_radii

    path = tmp_path / "r.swc"
    path.write_text("1 1 5 6 2 4.0 -1\n2 3 6 6 2 1.5 1\n3 3 7 6 2 2.5 2\n")
    viewer = ViewerModel()
    layer = add_swc_radii(viewer, path)
    assert len(layer.data) == 3
    assert np.allclose(layer.data[0], [2, 6, 5]), "(z, y, x)"
    assert np.allclose(np.asarray(layer.size).ravel()[:3], [8.0, 3.0, 5.0]), "diameter = 2 x radius"


def _write_radii_swc(path):
    # soma at (x 5, y 6, z 2), radius 4; a dendrite of 2 points along x with varying radii
    path.write_text("1 1 5 6 2 4.0 -1\n2 3 6 6 2 1.5 1\n3 3 9 6 2 2.5 2\n")
    return path


def test_swc_cable_is_a_surface_on_the_swc_positions(tmp_path):
    from neuroimaging.viz3d import RADIUS_RANGE, add_swc_cable

    layer = add_swc_cable(ViewerModel(), _write_radii_swc(tmp_path / "r.swc"), sides=8)
    verts, faces, values = layer.data
    assert tuple(layer.scale) == (1, 1, 1), "positions as in the file, like the lines layer"
    # (z, y, x): the tree runs along x at z 2, y 6; the soma ball reaches 4 px round it
    assert verts[:, 2].min() == pytest.approx(1.0) and verts[:, 2].max() == pytest.approx(9 + 2.5)
    assert verts[:, 0].min() == pytest.approx(2 - 4.0) and verts[:, 0].max() == pytest.approx(2 + 4.0)
    assert set(np.round(np.unique(values), 6)) == {1.5, 2.5, 4.0}
    assert tuple(layer.contrast_limits) == RADIUS_RANGE
    assert layer.colorbar.visible


def test_swc_style_default_is_cable_for_one_tree_with_radii_else_lines(tmp_path):
    from napari.layers import Surface, Vectors

    from neuroimaging.viz3d import add_swc_layers

    radii, flat = _write_radii_swc(tmp_path / "r.swc"), _write_swc(tmp_path / "t.swc")
    layers = add_swc_layers(ViewerModel(), [radii])
    assert [type(layer) for layer in layers] == [Surface, Vectors]
    assert not layers[1].visible, "the cable's centre line is there but hidden"
    layers = add_swc_layers(ViewerModel(), [flat])
    assert [type(layer) for layer in layers] == [Vectors] and layers[0].visible, "equal radii: lines"
    # several trees are for comparing: one colour each, as lines
    layers = add_swc_layers(ViewerModel(), [radii, radii])
    assert [type(layer) for layer in layers] == [Vectors, Vectors]
    assert layers[0].edge_color[0].tolist() != layers[1].edge_color[0].tolist()


def test_swc_styles_can_be_chosen(tmp_path):
    from napari.layers import Points, Surface, Vectors

    from neuroimaging.viz3d import add_swc_layers

    path = _write_radii_swc(tmp_path / "r.swc")
    assert [type(x) for x in add_swc_layers(ViewerModel(), [path], style="lines")] == [Vectors]
    assert [type(x) for x in add_swc_layers(ViewerModel(), [path], style="balls")] == [Points, Vectors]
    cables = add_swc_layers(ViewerModel(), [path, path], style="cable")
    assert [type(x) for x in cables] == [Surface, Vectors, Surface, Vectors]
    assert cables[0].colorbar.visible and not cables[2].colorbar.visible, "one colour bar"
    with pytest.raises(ValueError):
        add_swc_layers(ViewerModel(), [path], style="spheres")


def test_cable_lines_up_with_image_at_any_z_scale_and_downsample(tmp_path):
    from neuroimaging.viz3d import add_swc, add_swc_cable

    viewer = ViewerModel()
    image = add_stack(viewer, make_stack(), z_scale=2.5, downsample=2)
    path = _write_radii_swc(tmp_path / "r.swc")
    lines = add_swc(viewer, path)
    cable = add_swc_cable(viewer, path)
    # the image layer's scale maps its pixels to full-resolution, z-scaled world units;
    # the SWC is in those units already, so the tree layers keep scale 1, as the lines do
    assert tuple(image.scale) == (2.5, 2, 2)
    assert tuple(cable.scale) == tuple(lines.scale) == (1, 1, 1)


def test_swc_radii_flag_still_means_balls(monkeypatch):
    from neuroimaging import viz3d

    seen = {}
    monkeypatch.setattr(viz3d, "load_stack", lambda p: np.zeros((2, 3, 3)))
    monkeypatch.setattr(viz3d, "view", lambda *a, **k: seen.update(k))
    import napari

    monkeypatch.setattr(napari, "run", lambda: None)
    viz3d.main(["x.tif", "--swc", "a.swc", "--swc-radii"])
    assert seen["swc_style"] == "balls"
    viz3d.main(["x.tif", "--swc", "a.swc"])
    assert seen["swc_style"] is None and seen["tube_sides"] == viz3d.TUBE_SIDES
    viz3d.main(["x.tif", "--swc", "a.swc", "--swc-style", "lines", "--tube-sides", "6"])
    assert seen["swc_style"] == "lines" and seen["tube_sides"] == 6
    with pytest.raises(SystemExit):
        viz3d.main(["x.tif", "--tube-sides", "2"])
