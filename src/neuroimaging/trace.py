"""Trace the neuron as a branching tree (SWC), two ways, then clean up, measure and compare.

Run from the repo root, after ``neuroimaging.segment`` (or ``neuroimaging.pipeline``):
    uv run --extra trace python -m neuroimaging.trace [--out outputs] [--z-scale 1.0]

Inputs, from ``--out``: cleaned.tif, mask.tif and segment.json (for the cell-body seed).

Two tracers:
  PyTube    (main) a Python version of the neuTube tracer. It follows bright tubes in
            ``cleaned.tif``, the background-flattened image, not the raw file: its
            automatic threshold would be thrown off by the zero padding. PyTube needs
            older numpy and scipy than this project, so it runs in its own isolated
            environment through ``uvx``, pinned to one commit (built on first use).
  kimimaro  (cross-check) skeletonizes ``mask.tif``: it finds the centre lines of the
            mask and links them into a tree.

Then, for each tracing (with navis):
  - keep only the tree touching the cell body (tracers also trace other cells' bits),
  - root it at the node nearest the seed,
  - prune tip branches shorter than ``--rel-prune`` (default 3) times the radius of the
    branch they leave, so bumps go on thick and thin dendrites alike; the removed tips
    are counted per remaining branch (a rough spine count, in trace.json),
  - smooth node positions along branches (``--smooth`` nodes, default 5),
  - write the kept SWC with node ids numbered from 1, parents before children,
  - measure cable length, branch points, tips, and a Sholl profile (branch crossings
    on spheres of growing radius around the seed).
Finally the two trees are compared: what share of each tree lies within ``--tol``
pixels of the other.

Units are XY pixels throughout; Z is multiplied by ``--z-scale``, as in the mesh.

Writes to ``--out``:
  pytube_raw.swc, kimimaro_raw.swc   straight from each tracer
  pytube.swc, kimimaro.swc           cleaned trees, rooted at the cell body
  neuron.swc                         a copy of the main one (``--main``, default kimimaro)
  sholl.png                          both Sholl profiles
  trace.json                         measurements, comparison and settings
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

PYTUBE_GIT = "git+https://github.com/YunZhixi98/PyTube@32d1c7bf67bf50a42171c4829a2332dabb6e072a"
PYTUBE_PYTHON = "3.12"
# kimimaro and clean-up defaults (chosen by the sweep in docs/design.md, section 5)
# scale 3, const 15: a side branch must reach about 3 radii + 15 px out of its parent to
# start a new path, so spines and surface lumps do not (scale 1.5, const 4 made a tip
# every few pixels). Soma handling off: on this cell it added straight jumps of up to
# 1,000 px from the cell body. Mask smoothing off: it erased thin branch ends.
TEASAR_SCALE, TEASAR_CONST, SOMA, MASK_SMOOTH = 3.0, 15.0, False, 0.0
REL_PRUNE, PRUNE_WITH_REL = 3.0, 0.0
SWC_HEADER = "# id type x y z radius parent  (x, y, z in XY pixels; z multiplied by z_scale)"


# --- tracers ------------------------------------------------------------------------


def run_pytube(cleaned_tif: Path, out_swc: Path, z_scale: float = 1.0, n_jobs: int = 8,
               timeout: float | None = None, verbose: int = 1) -> Path:
    """Trace ``cleaned_tif`` with PyTube (in its own environment) and write ``out_swc``.

    PyTube has no voxel-size setting, so for ``z_scale`` other than 1 the image is
    first stretched in Z to cubic voxels; its coordinates then come out in XY pixels.
    """
    src = Path(cleaned_tif)
    tmp = None
    if z_scale != 1.0:
        img = tifffile.imread(src)
        tmp = Path(tempfile.mkdtemp()) / "cleaned_cubic.tif"
        tifffile.imwrite(tmp, ndi.zoom(img, (z_scale, 1, 1), order=1))
        src = tmp
    # PyTube's own ``pyneutube-trace`` launcher exits with status 1 even on success
    # (its main() returns a result object), so call main() directly instead.
    args = [str(src), "--output-swc", str(out_swc), "--n-jobs", str(n_jobs), "--verbose", str(verbose),
            "--overwrite"]
    if timeout:
        args += ["--timeout", str(timeout)]
    cmd = ["uvx", "--python", PYTUBE_PYTHON, "--from", PYTUBE_GIT, "python", "-c",
           "import sys; from pyneutube.cli import main; main(sys.argv[1:])", *args]
    try:
        subprocess.run(cmd, check=True)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return Path(out_swc)


def smooth_mask(mask: np.ndarray, sigma: float, seed_zyx=None, z_scale: float = 1.0) -> np.ndarray:
    """Round off spine-sized bumps: Gaussian-blur the mask, re-threshold at half, and keep
    the piece containing ``seed_zyx`` (blurring can cut a very thin bridge)."""
    if sigma <= 0:
        return mask
    soft = ndi.gaussian_filter(mask.astype(np.float32), (sigma / z_scale, sigma, sigma))
    out = soft >= 0.5
    if seed_zyx is not None:
        lab, _ = ndi.label(out, structure=np.ones((3, 3, 3), bool))
        z, y, x = (int(round(v)) for v in seed_zyx)
        keep = lab[z, y, x]
        if keep == 0:  # seed fell just outside: take the label nearest to it
            near = lab[max(z - 5, 0):z + 6, max(y - 5, 0):y + 6, max(x - 5, 0):x + 6]
            keep = np.bincount(near[near > 0]).argmax() if near.any() else 0
        if keep:
            out = lab == keep
    return out


def run_kimimaro(mask: np.ndarray, out_swc: Path, z_scale: float = 1.0, scale: float = 1.5,
                 const: float = 4.0, dust: int = 100, parallel: int = 0, soma: bool = False,
                 soma_min_radius: float = 6.0, soma_scale: float = 1.5, soma_const: float = 3.0) -> Path:
    """Skeletonize a (Z, Y, X) mask with kimimaro (TEASAR) and write one SWC.

    TEASAR walks from a root along the mask's centre, and blanks a tube of radius
    ``scale * (distance to the edge) + const`` around each path so the next path
    starts in an untouched branch. Smaller values find more, shorter side branches.
    The mask is passed as (x, y, z) so the vertices come out in SWC order.

    ``soma=True`` turns on kimimaro's cell-body handling: if the thickest point of the
    mask is at least ``soma_min_radius`` px from the edge (dendrites here are at most
    about 5.5 px, the cell body about 8), the root goes there and a ball of radius
    ``soma_scale * that depth + soma_const`` is blanked once, so the cell body becomes
    one point instead of a thick trunk sprouting stubs.
    """
    import kimimaro

    labels = np.asfortranarray(mask.astype(np.uint8).transpose(2, 1, 0))
    skels = kimimaro.skeletonize(
        labels,
        teasar_params={"scale": scale, "const": const, "pdrf_scale": 100000, "pdrf_exponent": 4,
                       "soma_detection_threshold": soma_min_radius if soma else 1e9,
                       "soma_acceptance_threshold": soma_min_radius if soma else 1e9,
                       "soma_invalidation_scale": soma_scale, "soma_invalidation_const": soma_const},
        anisotropy=(1, 1, z_scale), dust_threshold=dust, progress=False, fix_branching=True,
        fix_borders=True, parallel=parallel or (os.cpu_count() or 1),
    )
    if 1 not in skels:
        raise RuntimeError("kimimaro returned no skeleton")
    Path(out_swc).write_text(skels[1].to_swc())
    return Path(out_swc)


# --- clean-up and measurement -------------------------------------------------------


def read_swc(path):
    import navis

    n = navis.read_swc(str(path))
    return n[0] if isinstance(n, navis.NeuronList) else n


def _tree_maps(neuron):
    nodes = neuron.nodes
    parent = dict(zip(nodes.node_id.astype(int), nodes.parent_id.astype(int)))
    xyz = dict(zip(nodes.node_id.astype(int), nodes[["x", "y", "z"]].to_numpy(float)))
    rad = nodes.radius.fillna(1.0).to_numpy(float) if "radius" in nodes else np.ones(len(nodes))
    radius = dict(zip(nodes.node_id.astype(int), rad))
    children = defaultdict(set)
    for n, p in parent.items():
        if p >= 0:
            children[p].add(n)
    return parent, xyz, radius, children


def _walk_to_junction(leaf, parent, xyz, children):
    """From a tip, go up to the first branch point (or the root).

    Returns (path nodes, not including the junction; junction; length including the
    last step into the junction). junction is None if the tip's path reaches the root
    with no branch point and the root has only this child (a tree that is one line)."""
    path, length, n = [leaf], 0.0, leaf
    while True:
        p = parent[n]
        length += float(np.linalg.norm(xyz[n] - xyz[p]))
        if len(children[p]) >= 2 or parent[p] < 0:
            return path, p, length
        path.append(p)
        n = p


def terminal_lengths(neuron) -> np.ndarray:
    """Length of each terminal branch (tip to its branch point), in px."""
    parent, xyz, _, children = _tree_maps(neuron)
    out = [_walk_to_junction(n, parent, xyz, children)[2]
           for n in parent if parent[n] >= 0 and not children[n]]
    return np.array(out)


def prune_relative(neuron, k: float, floor: float = 0.0, max_iter: int = 100):
    """Remove terminal branches shorter than ``k`` x the radius of the branch they leave.

    A bump on a thick dendrite gets a skeleton tip that starts at the dendrite's centre
    line, so its length is the dendrite's radius plus the bump. Measuring against the
    parent's radius treats thick and thin dendrites the same way. ``floor`` also removes
    anything shorter than that many pixels. Repeats until nothing changes; when every
    branch at a junction would go, the longest stays (that is where the dendrite ends).

    Returns (pruned neuron, Counter: node id -> number of removed tips that left there).
    The counts are a rough spine count, attached to the node on the surviving branch.
    """
    import navis

    parent, xyz, radius, children = _tree_maps(neuron)
    removed, spines = set(), Counter()
    for _ in range(max_iter):
        cands = defaultdict(list)
        for n in parent:
            if n in removed or parent[n] < 0 or children[n]:
                continue
            path, j, length = _walk_to_junction(n, parent, xyz, children)
            if length < max(k * radius[j], floor):
                cands[j].append((length, path))
        changed = False
        for j, lst in cands.items():
            if len(lst) >= len(children[j]):
                lst = sorted(lst, key=lambda t: t[0])[:-1]
            for _, path in lst:
                for n in path:
                    removed.add(n)
                    children[parent[n]].discard(n)
                    spines.pop(n, None)
                spines[j] += 1
                changed = True
        if not changed:
            break
    if removed:
        neuron = navis.subset_neuron(neuron, [n for n in parent if n not in removed])
    return neuron, spines


def branch_segments(rows, spines_new: dict) -> list[dict]:
    """Unbranched stretches of an SWC (rows from ``renumber``), each with its spine count.

    A segment runs from a branch point (or the root) down to the next branch point or
    tip; its id is its last node's SWC id. Spines found at a node count for the segment
    that ends at or passes through it; those at the root are reported as segment 0."""
    parent = {r[0]: r[6] for r in rows}
    xyz = {r[0]: np.array(r[2:5]) for r in rows}
    nchild = Counter(p for p in parent.values() if p > 0)
    segs, root_spines = [], spines_new.get(next(r[0] for r in rows if r[6] < 0), 0)
    for n in parent:
        if parent[n] < 0 or nchild[n] == 1:
            continue  # segments end at branch points and tips
        nodes, m = [n], n
        while parent[m] > 0 and nchild[parent[m]] == 1 and parent[parent[m]] > 0:
            m = parent[m]
            nodes.append(m)
        start = parent[m]
        length = sum(float(np.linalg.norm(xyz[a] - xyz[parent[a]])) for a in nodes)
        sp = sum(spines_new.get(a, 0) for a in nodes)
        segs.append({"id": n, "from_node": start, "to_node": n, "length_px": round(length, 1),
                     "spines": int(sp)})
    segs.sort(key=lambda d: d["id"])
    if root_spines:
        segs.insert(0, {"id": 0, "from_node": None, "to_node": None, "length_px": 0.0,
                        "spines": int(root_spines), "note": "removed stubs on the cell body"})
    return segs


def keep_rooted_tree(neuron, seed_xyz, prune: float = 20.0, smooth: int = 0, rel_prune: float = 0.0):
    """Keep the tree nearest ``seed_xyz``, root it at its node nearest the seed, prune spurs.

    ``rel_prune`` > 0 prunes relative to branch thickness (``prune_relative``, with
    ``prune`` as an absolute floor); otherwise spurs under ``prune`` px go.
    ``smooth`` > 0 then averages node positions along each branch over that many nodes,
    which takes out voxel-step zig-zags (they would add length that is not there).

    Returns (neuron, info), where info has the distance from seed to root and the share
    of the raw cable that is on the kept tree (before pruning and smoothing), and
    ``spines``: node id -> removed tips (only with ``rel_prune``).
    """
    import navis
    import networkx as nx

    nodes = neuron.nodes
    xyz = nodes[["x", "y", "z"]].to_numpy()
    dist, idx = cKDTree(xyz).query(seed_xyz)
    root = int(nodes.node_id.iloc[idx])
    graph = neuron.graph.to_undirected()
    keep = nx.node_connected_component(graph, root)
    n_trees = nx.number_connected_components(graph)
    total = float(neuron.cable_length)
    kept = navis.subset_neuron(neuron, list(keep))
    kept = navis.reroot_skeleton(kept, root)
    on_tree = float(kept.cable_length)  # before pruning and smoothing
    spines = Counter()
    if rel_prune > 0:
        kept, spines = prune_relative(kept, rel_prune, prune)
    elif prune > 0:
        kept = navis.prune_twigs(kept, prune)
    if smooth > 1:
        kept = navis.smooth_skeleton(kept, window=smooth)
    info = {"trees_before": int(n_trees), "seed_to_root_px": round(float(dist), 2),
            "cable_share_kept": round(on_tree / total, 3) if total else 0.0, "spines": spines}
    return kept, info


def renumber(neuron, return_map: bool = False):
    """SWC rows (id, type, x, y, z, r, parent), ids 1..N in depth-first order from the root."""
    import networkx as nx

    nodes = neuron.nodes.set_index("node_id")
    root = int(neuron.root[0])
    order = [root] + [v for _, v in nx.dfs_edges(neuron.graph.reverse(copy=False), root)]
    new = {old: i + 1 for i, old in enumerate(order)}
    rows = []
    for old in order:
        r = nodes.loc[old]
        parent = int(r.parent_id)
        radius = float(r.radius) if "radius" in nodes and np.isfinite(r.radius) else 1.0
        rows.append((new[old], 1 if old == root else 3, float(r.x), float(r.y), float(r.z),
                     radius, new.get(parent, -1)))
    return (rows, new) if return_map else rows


def write_swc(rows, path: Path, comment: str = "") -> Path:
    lines = [f"# {comment}"] if comment else []
    lines.append(SWC_HEADER)
    lines += [f"{i} {t} {x:.3f} {y:.3f} {z:.3f} {r:.3f} {p}" for i, t, x, y, z, r, p in rows]
    Path(path).write_text("\n".join(lines) + "\n")
    return Path(path)


def measure(neuron, seed_xyz, sholl_step: float = 10.0) -> dict:
    import navis

    radii = np.arange(sholl_step, _max_reach(neuron, seed_xyz) + sholl_step, sholl_step)
    sholl = navis.sholl_analysis(neuron, radii=list(radii), center=list(seed_xyz))
    return {
        "nodes": int(neuron.n_nodes),
        "cable_length_px": round(float(neuron.cable_length), 1),
        "branch_points": int(neuron.n_branches),
        "tips": int(neuron.n_leafs),
        **_leaf_stats(neuron),
        "sholl_radii_px": [float(r) for r in sholl.index],
        "sholl_crossings": [int(c) for c in sholl.intersections],
    }


def _leaf_stats(neuron) -> dict:
    t = terminal_lengths(neuron)
    if not len(t):
        return {"tip_branch_median_px": 0.0, "tip_branches_under_20px": 0.0}
    return {"tip_branch_median_px": round(float(np.median(t)), 1),
            "tip_branches_under_20px": round(float((t < 20).mean()), 3)}


def _max_reach(neuron, seed_xyz) -> float:
    xyz = neuron.nodes[["x", "y", "z"]].to_numpy()
    return float(np.linalg.norm(xyz - np.asarray(seed_xyz), axis=1).max())


def overlap(a, b, tol: float = 5.0) -> tuple[float, float]:
    """Share of each tree's cable lying within ``tol`` px of the other tree.

    Both trees are first resampled to points every 1 px, so long and short segments
    count by their length, not by how many nodes the tracer happened to place.
    """
    import navis

    pa = navis.resample_skeleton(a, 1).nodes[["x", "y", "z"]].to_numpy()
    pb = navis.resample_skeleton(b, 1).nodes[["x", "y", "z"]].to_numpy()
    a_in_b = float((cKDTree(pb).query(pa)[0] <= tol).mean())
    b_in_a = float((cKDTree(pa).query(pb)[0] <= tol).mean())
    return a_in_b, b_in_a


def plot_sholl(results: dict, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for name, m in results.items():
        ax.plot(m["sholl_radii_px"], m["sholl_crossings"], marker="o", ms=3, label=name)
    ax.set_xlabel("distance from the cell body (XY pixels)")
    ax.set_ylabel("branches crossing the sphere")
    ax.set_title("Sholl profile")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


# --- command line -------------------------------------------------------------------


def seed_xyz_from(segment_json: Path, z_scale: float) -> np.ndarray:
    z, y, x = json.loads(Path(segment_json).read_text())["stats"]["seed"]
    return np.array([x, y, z * z_scale], dtype=float)


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("outputs"), help="folder with segment outputs (default outputs)")
    parser.add_argument("--z-scale", type=float, default=1.0, help="Z step / XY pixel size (default 1)")
    parser.add_argument("--skip-pytube", action="store_true", help="do not run PyTube (reuse pytube_raw.swc if present)")
    parser.add_argument("--skip-kimimaro", action="store_true", help="do not run kimimaro (reuse kimimaro_raw.swc if present)")
    parser.add_argument("--n-jobs", type=int, default=min(8, os.cpu_count() or 1), help="CPU workers for PyTube")
    parser.add_argument("--timeout", type=float, default=None, help="PyTube time limit in seconds")
    parser.add_argument("--teasar-scale", type=float, default=TEASAR_SCALE,
                        help=f"kimimaro: after each path, blank a tube of scale x radius + const (default {TEASAR_SCALE})")
    parser.add_argument("--teasar-const", type=float, default=TEASAR_CONST,
                        help=f"kimimaro: see --teasar-scale, in pixels (default {TEASAR_CONST})")
    parser.add_argument("--soma", action=argparse.BooleanOptionalAction, default=SOMA,
                        help="kimimaro: treat the cell body as one ball, not a thick trunk (default %(default)s)")
    parser.add_argument("--soma-min-radius", type=float, default=6.0,
                        help="kimimaro: cell body if the mask is at least this deep (pixels, default 6)")
    parser.add_argument("--soma-scale", type=float, default=1.5, help="kimimaro: cell-body ball = scale x depth + const")
    parser.add_argument("--soma-const", type=float, default=3.0, help="kimimaro: see --soma-scale (pixels, default 3)")
    parser.add_argument("--mask-smooth", type=float, default=MASK_SMOOTH,
                        help=f"kimimaro: blur the mask by this sigma and re-threshold first (0 = off, default {MASK_SMOOTH})")
    parser.add_argument("--rel-prune", type=float, default=REL_PRUNE,
                        help=f"remove tip branches shorter than this x the parent branch's radius (0 = off, default {REL_PRUNE})")
    parser.add_argument("--prune", type=float, default=None,
                        help="also remove tip branches shorter than this many pixels "
                             f"(default {PRUNE_WITH_REL:g} with --rel-prune, 20 without)")
    parser.add_argument("--smooth", type=int, default=5, help="smooth along branches over this many nodes (0 = off)")
    parser.add_argument("--main", choices=("kimimaro", "pytube"), default="kimimaro",
                        help="which tracing to copy to neuron.swc (default kimimaro, see docs/design.md)")
    parser.add_argument("--tol", type=float, default=5.0, help="distance counted as agreeing, for the comparison (pixels)")
    parser.add_argument("--sholl-step", type=float, default=10.0, help="Sholl sphere spacing (pixels)")
    args = parser.parse_args(argv)
    if args.prune is None:
        args.prune = PRUNE_WITH_REL if args.rel_prune > 0 else 20.0
    out = args.out

    seed = seed_xyz_from(out / "segment.json", args.z_scale)
    print(f"cell body seed (x, y, z): {seed.round(1).tolist()}")
    timings = {}

    raw = {"pytube": out / "pytube_raw.swc", "kimimaro": out / "kimimaro_raw.swc"}
    if not args.skip_pytube:
        t0 = time.perf_counter()
        print("PyTube on cleaned.tif ... (first run builds PyTube, about a minute)")
        run_pytube(out / "cleaned.tif", raw["pytube"], args.z_scale, args.n_jobs, args.timeout)
        timings["pytube_s"] = round(time.perf_counter() - t0, 1)
    if not args.skip_kimimaro:
        t0 = time.perf_counter()
        print("kimimaro on mask.tif ...")
        mask = tifffile.imread(out / "mask.tif").astype(bool)
        if args.mask_smooth > 0:
            mask = smooth_mask(mask, args.mask_smooth, seed[::-1] / [args.z_scale, 1, 1], args.z_scale)
        run_kimimaro(mask, raw["kimimaro"], args.z_scale, args.teasar_scale, args.teasar_const,
                     soma=args.soma, soma_min_radius=args.soma_min_radius,
                     soma_scale=args.soma_scale, soma_const=args.soma_const)
        timings["kimimaro_s"] = round(time.perf_counter() - t0, 1)

    trees, report = {}, {"seed_xyz": seed.tolist(), "z_scale": args.z_scale, "timings": timings,
                         "settings": {k: v for k, v in vars(args).items() if k != "out"}, "tracings": {}}
    for name, path in raw.items():
        if not path.exists():
            print(f"{name}: no {path.name}, skipped")
            continue
        tree, info = keep_rooted_tree(read_swc(path), seed, args.prune, args.smooth, args.rel_prune)
        rows, new_ids = renumber(tree, return_map=True)
        how = (f"tip branches < {args.rel_prune:g} x parent radius (and < {args.prune:g} px) pruned"
               if args.rel_prune > 0 else f"spurs < {args.prune:g} px pruned")
        comment = f"{name}, rooted at the cell body, {how}, smoothed over {args.smooth}"
        write_swc(rows, out / f"{name}.swc", comment)
        if name == args.main:
            write_swc(rows, out / "neuron.swc", f"main tracing: {comment}")
            report["main"] = name
        trees[name] = tree
        m = measure(tree, seed, args.sholl_step)
        spines = info.pop("spines")
        m.update(info)
        if args.rel_prune > 0:
            m["removed_tips_total"] = int(sum(spines.values()))
            m["segments"] = branch_segments(rows, {new_ids[n]: c for n, c in spines.items() if n in new_ids})
        report["tracings"][name] = m
        print(f"{name}: {m['cable_length_px']:.0f} px of cable, {m['branch_points']} branch points, "
              f"{m['tips']} tips; {info['trees_before']} separate trees in the raw file, kept "
              f"{info['cable_share_kept']:.0%} of the cable; root {info['seed_to_root_px']} px from the seed")

    if len(trees) == 2:
        a_in_b, b_in_a = overlap(trees["pytube"], trees["kimimaro"], args.tol)
        report["agreement"] = {"tol_px": args.tol, "pytube_within_tol_of_kimimaro": round(a_in_b, 3),
                               "kimimaro_within_tol_of_pytube": round(b_in_a, 3)}
        print(f"agreement within {args.tol} px: {a_in_b:.0%} of PyTube's cable lies near kimimaro's, "
              f"{b_in_a:.0%} of kimimaro's near PyTube's")
    if trees:
        plot_sholl(report["tracings"], out / "sholl.png")
    (out / "trace.json").write_text(json.dumps(report, indent=2))
    main_note = f", neuron.swc (= {report['main']}.swc)" if "main" in report else ""
    print(f"wrote {', '.join(f'{n}.swc' for n in trees)}{main_note}, sholl.png, trace.json in {out}")
    return report


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
