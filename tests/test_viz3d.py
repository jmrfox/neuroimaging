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
