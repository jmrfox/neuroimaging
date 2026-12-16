"""Turn a binary neuron mask into a smooth surface mesh (.ply, .stl, .obj).

Run from the repo root, on the mask written by ``neuroimaging.segment``:
    uv run python -m neuroimaging.mesh outputs/mask.tif [--z-scale 1.0]

Steps:
  1. Blur the 0/1 mask slightly, so the surface follows a smooth outline instead of
     voxel staircases, and pad it with a border of zeros so every surface closes.
  2. Marching cubes (scikit-image) wraps the blurred mask in triangles at level 0.35,
     with ``spacing=(z_scale, 1, 1)`` so depth has the right proportion. The level is
     below the usual 0.5 so that branches joined by a one-voxel neck stay joined
     (at 0.5 the blur splits them off); the surface sits ~0.15 px further out.
  3. Taubin smoothing: relaxes the surface without shrinking thin branches (plain
     averaging would thin them).
  4. Quadric decimation: merges triangles where the surface is flat, down to
     ``--faces`` triangles, to keep the files a manageable size.
  5. Clean-up, so the result is one closed surface:
     - enclosed cavities are filled before meshing, so no inner surfaces appear;
     - only the largest connected piece is kept (``--keep-all-pieces`` to keep all).
       Extra pieces are bits of the mask touching the cell only at a corner, tips
       that decimation pinched off, and stray single triangles;
     - MeshFix (pymeshfix) closes the few open or tangled edges decimation leaves,
       and normals are made to point outwards.

Coordinates in the files are (x, y, z) in XY-pixel units (z multiplied by z_scale),
the order other 3D programs expect, and the same as SWC files. The napari viewer
(``viz3d --mesh``) converts them back to its (z, y, x) order.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import tifffile
import trimesh
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

DEFAULT_FACES = 300_000


def mask_to_mesh(mask: np.ndarray, z_scale: float = 1.0, blur: float = 0.7, level: float = 0.35,
                 smooth_iterations: int = 10,
                 target_faces: int | None = DEFAULT_FACES, keep_all: bool = False) -> trimesh.Trimesh:
    """Surface mesh of ``mask`` (Z, Y, X), vertices in (x, y, z) order, units of XY pixels.

    By default the result is the largest piece only, repaired to be closed (watertight).
    ``keep_all`` keeps every piece and skips the MeshFix repair (which keeps one piece).
    """
    if not mask.any():
        raise ValueError("mask is empty: nothing to mesh")
    vol = np.pad(mask.astype(np.float32), 1)  # zero border: surfaces close at the volume edge
    if blur > 0:
        vol = ndi.gaussian_filter(vol, blur)
    # Fill enclosed cavities (inside the surface level, but cut off from the outside),
    # so marching cubes draws no inner surfaces.
    inside = vol >= level
    cavities = ndi.binary_fill_holes(inside) & ~inside
    vol[cavities] = 1.0
    verts, faces, _, _ = marching_cubes(vol, level=level, spacing=(z_scale, 1.0, 1.0))
    verts -= np.array([z_scale, 1.0, 1.0])  # undo the padding offset
    # (z, y, x) -> (x, y, z). Reversing the axes mirrors the shape, so the triangle
    # winding is reversed too, to keep normals pointing outwards.
    mesh = trimesh.Trimesh(vertices=verts[:, ::-1], faces=faces[:, ::-1], process=True)
    if smooth_iterations > 0:
        trimesh.smoothing.filter_taubin(mesh, lamb=0.5, nu=0.53, iterations=smooth_iterations)
    if target_faces and len(mesh.faces) > target_faces:
        mesh = mesh.simplify_quadric_decimation(face_count=target_faces)
        # Decimation can leave duplicate or zero-area triangles; drop them. A handful
        # of edges (about 1 in 30,000 here) still end up open or shared by 3 faces.
        mesh.merge_vertices()
        mesh.update_faces(mesh.nondegenerate_faces())
        mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    if not keep_all:
        mesh = _largest_piece(mesh)
        if not mesh.is_watertight:
            mesh = _meshfix(mesh)
    trimesh.repair.fix_normals(mesh)
    if mesh.volume < 0:  # make sure normals point out
        mesh.invert()
    return mesh


def pieces(mesh: trimesh.Trimesh) -> list[trimesh.Trimesh]:
    """Pieces joined through shared edges, largest first."""
    return sorted(mesh.split(only_watertight=False), key=lambda m: -len(m.faces))


def _largest_piece(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    parts = pieces(mesh)
    return parts[0] if len(parts) > 1 else mesh


def _meshfix(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Close holes and untangle edges shared by 3+ triangles, with MeshFix.

    MeshFix may print "could not fix everything" while still returning a closed
    surface; the caller reports the final watertight status.
    """
    import pymeshfix

    v, f = pymeshfix.clean_from_arrays(np.asarray(mesh.vertices), np.asarray(mesh.faces))
    return trimesh.Trimesh(vertices=v, faces=f, process=True)


def save_mesh(mesh: trimesh.Trimesh, stem: Path, formats=("ply", "stl", "obj")) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        path = stem.with_suffix(f".{fmt}")
        mesh.export(path)
        paths.append(path)
    return paths


def load_mesh_zyx(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a mesh written by ``save_mesh``; return (vertices in z, y, x order, faces)."""
    mesh = trimesh.load_mesh(path, process=False)
    return np.asarray(mesh.vertices)[:, ::-1].copy(), np.asarray(mesh.faces)


def describe(mesh: trimesh.Trimesh) -> dict:
    """Size and closedness. ``bad_edges``: edges not shared by exactly 2 triangles (0 = closed)."""
    _, uses = np.unique(mesh.edges_sorted, axis=0, return_counts=True)
    return {"vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces)),
            "watertight": bool(mesh.is_watertight), "bad_edges": int((uses != 2).sum()),
            "edges": int(len(uses)), "pieces": len(pieces(mesh)),
            "surface_area_px2": float(mesh.area), "volume_px3": float(abs(mesh.volume))}


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--faces", type=int, default=DEFAULT_FACES,
                        help=f"reduce the mesh to about this many triangles (default {DEFAULT_FACES:,}; 0 = keep all)")
    parser.add_argument("--smooth", type=int, default=10, help="Taubin smoothing iterations (default 10)")
    parser.add_argument("--blur", type=float, default=0.7,
                        help="blur (voxels) applied to the mask before meshing (default 0.7)")
    parser.add_argument("--level", type=float, default=0.35,
                        help="surface level on the blurred 0..1 mask (default 0.35; 0.5 = exact edge)")
    parser.add_argument("--keep-all-pieces", action="store_true",
                        help="keep every separate piece of the surface (default: largest only, repaired to be closed)")


def run(mask_path: Path, out_stem: Path, z_scale: float = 1.0, faces: int = DEFAULT_FACES, smooth: int = 10,
        blur: float = 0.7, level: float = 0.35, keep_all: bool = False) -> dict:
    t0 = time.perf_counter()
    mask = tifffile.imread(mask_path).astype(bool)
    print(f"mask {mask.shape}, {int(mask.sum())} voxels; meshing ...")
    mesh = mask_to_mesh(mask, z_scale=z_scale, blur=blur, level=level, smooth_iterations=smooth,
                        target_faces=faces or None, keep_all=keep_all)
    info = describe(mesh)
    paths = save_mesh(mesh, out_stem)
    info["seconds"] = round(time.perf_counter() - t0, 1)
    info["z_scale"] = z_scale
    info["files"] = {p.suffix[1:]: {"path": str(p), "bytes": p.stat().st_size} for p in paths}
    print(f"mesh: {info['vertices']:,} vertices, {info['faces']:,} triangles, "
          f"{info['pieces']} piece(s), closed: {info['watertight']} "
          f"({info['bad_edges']} of {info['edges']:,} edges open or shared by 3+ triangles) ({info['seconds']} s)")
    for p in paths:
        print(f"wrote {p} ({p.stat().st_size / 1e6:.1f} MB)")
    out_stem.with_suffix(".json").write_text(json.dumps(info, indent=2))
    return info


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mask", type=Path)
    parser.add_argument("--z-scale", type=float, default=1.0, help="Z step / XY pixel size (default 1)")
    parser.add_argument("--out", type=Path, default=None,
                        help="output path without extension (default: neuron.* next to the mask)")
    add_arguments(parser)
    args = parser.parse_args(argv)
    stem = args.out if args.out else args.mask.with_name("neuron")
    return run(args.mask, stem, args.z_scale, args.faces, args.smooth, args.blur, args.level, args.keep_all_pieces)


if __name__ == "__main__":
    main()
