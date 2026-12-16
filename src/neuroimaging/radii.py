"""Measure branch radii for an SWC tree from the image, for cable models.

Run from the repo root:
    uv run python -m neuroimaging.radii outputs/cleaned.tif outputs/neuron.swc [--out ...] [--psf-sigma 1.3]

Why: the radii from tracing (``neuroimaging.trace``, kimimaro) are the 3D distance from
the centre line to the nearest mask edge. The stack is shallow in Z, so the nearest edge
is often above or below the branch: thin branches came out about 1 px too thin and thick
ones about 1 px too thick. Membrane area and resistance in a cable model depend strongly
on the radius, so this measures it again, sideways in XY, from the image itself.

How, at each point of the tree:
  1. Direction of the branch in XY, from the points a few steps up and down the tree.
  2. A brightness profile across the branch, in focus: the brightest of the slices
     within ``--z-window`` (default 1) of the point, sampled along a line perpendicular
     to the branch, every 0.25 px. (Summing many slices was tried: out-of-focus light
     spreads sideways and widens the profile.)
  3. Only the part of the profile around the branch is used: from its peak outward to
     the first dip on each side. A neighbouring or crossing branch beyond that dip is
     ignored; if one side merges with a neighbour above half the peak, or stays bright
     to the end of the line (a branch crossing along it), only the clean side is used
     (mirrored); if both do, the point falls back (see 5).
  4. A model is fitted to it: a round branch of radius R seen through the microscope,
     plus a background level. R is the radius. The model (``--model``):
       round  (default) the half-circle profile sqrt(R^2 - x^2): each in-focus pixel
              collects light through the branch's whole depth, which holds when the
              blur along Z is much longer than the branch is thick (typical: Z blur is
              about 3x the sideways blur, here about 15 px against branches 4 to 8 px)
       flat   a flat top of width 2R: the opposite case, a thin in-focus cut
     both blurred sideways by a Gaussian of ``--psf-sigma`` px. Fitting the blur
     explicitly matters for thin branches, whose apparent width is mostly blur. The two
     models fit this stack about equally well; "flat" gives radii about 0.6x as large.
     Points within ``junction_gap`` (8 px) of a branch point are not fitted: there the
     line across also cuts the sister branch. They are filled in as in 5.
  5. Radii are smoothed along each unbranched stretch (running median over 15 points,
     about 15 px, then mean over 5; real changes in thickness happen over tens of px), and raised to at least ``--min-radius`` (default 1 px): a branch
     whose profile is no wider than the blur itself cannot be measured below about that
     (the share of such points is reported). Points whose fit failed, and points inside the cell body, take
     the value interpolated from their stretch; if the whole stretch failed, they keep
     the old radius. The share of each is reported.
  6. The cell body (root) gets the radius of a disc with the cell body's area in XY,
     measured on the in-focus image: the bright region around the root above half its
     peak, after cutting off the dendrite bases (``soma_radius``).

Assumptions to check when the microscope details are known: the sideways blur
(``--psf-sigma``, default 2.3 px, estimated from the softness of branch edges in this
stack; see docs/design.md), the profile model, and that branches are round. Units stay
XY pixels.

Writes ``--out`` (default: ``<input>_radii.swc``; never the input itself) with the same
points and new radii, and a JSON report beside it (radius distributions, membrane area
and volume before and after, fallback shares).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares

from neuroimaging.swc_edit import SwcEditor, Tree, branches, children_of

STEP = 0.25  # profile sampling step (px)
PSF_SIGMA = 2.3  # default sideways blur (px), estimated from this stack: see docs/design.md


# --- the model ---------------------------------------------------------------------


def cylinder_profile(x: np.ndarray, radius: float, sigma: float, model: str = "round") -> np.ndarray:
    """Brightness across a branch of radius R, blurred sideways by a Gaussian of
    ``sigma``: for ``model`` "round" the half-circle sqrt(R^2 - x^2) (light collected
    through the branch's whole depth), for "flat" a flat top of width 2R. Both peak at R
    before blurring."""
    fine = np.arange(-radius - 4 * sigma - 1, radius + 4 * sigma + 1 + STEP / 4, STEP / 2)
    if model == "flat":
        h = STEP / 2  # edge pixels partly covered, so the profile changes smoothly with R
        chord = np.clip((radius - np.abs(fine)) / h + 0.5, 0, 1) * radius
    else:
        chord = np.sqrt(np.clip(radius**2 - fine**2, 0, None))
    if sigma > 0.05:
        k = np.arange(-4 * sigma, 4 * sigma + STEP / 4, STEP / 2)
        g = np.exp(-0.5 * (k / sigma) ** 2)
        chord = np.convolve(chord, g / g.sum(), mode="same")
    return np.interp(x, fine, chord, left=0.0, right=0.0)


def fit_radius(x: np.ndarray, prof: np.ndarray, sigma: float, r0: float = 2.0, model: str = "round"):
    """Fit A * cylinder_profile(x - x0, R, sigma) + B. Returns (R, x0, ok)."""
    lo, hi = float(prof.min()), float(prof.max())
    if hi <= lo:
        return np.nan, 0.0, False

    def resid(p):
        r, x0, a, b = p
        return a * cylinder_profile(x - x0, r, sigma, model) + b - prof

    p0 = [max(r0, 0.6), 0.0, (hi - lo) / max(r0, 0.6), lo]
    try:
        res = least_squares(resid, p0, bounds=([0.2, -3, 0, -np.inf], [25, 3, np.inf, np.inf]),
                            x_scale=[1, 1, p0[2] or 1, (hi - lo) or 1], diff_step=1e-3, max_nfev=200)
    except ValueError:
        return np.nan, 0.0, False
    r, x0, a, b = res.x
    ok = res.success and a > 0 and 0.2 < r < 25
    return float(r), float(x0), bool(ok)


# --- profiles from the image -----------------------------------------------------------


def directions(tree: Tree, alive, root: int, reach: int = 3) -> dict[int, np.ndarray]:
    """Unit XY direction of the branch at each node, from the nodes ``reach`` steps up
    and down the tree (down: along the child, stopping at branch points)."""
    ch = children_of(tree.parent, alive)
    out = {}
    for n in alive:
        up, k = n, 0
        while k < reach and tree.parent[up] in alive and tree.parent[up] >= 0:
            up, k = tree.parent[up], k + 1
        dn, k = n, 0
        while k < reach and len(ch[dn]) == 1:
            dn, k = ch[dn][0], k + 1
        if dn == n and len(ch[n]) > 1:  # at a branch point: follow the longest-lived child
            dn = ch[n][0]
        d = tree.xyz[dn][:2] - tree.xyz[up][:2]
        nd = np.linalg.norm(d)
        out[n] = d / nd if nd > 1e-6 else None
    return out


def sample_profile(plane_at, z_index, xy, perp, half_len: float):
    """Profile across the branch: ``plane_at`` is a callable z -> 2D image (``ZMax``)."""
    x = np.arange(-half_len, half_len + STEP / 2, STEP)
    pts_x = xy[0] + x * perp[0]
    pts_y = xy[1] + x * perp[1]
    img = plane_at(z_index)
    prof = ndi.map_coordinates(img, [pts_y, pts_x], order=1, mode="nearest")
    return x, prof


def clean_window(x, prof):
    """Cut the profile to the branch at its centre: from the central peak out to the first
    dip on each side. Returns (x, prof, note) or None if both sides merge with a
    neighbour above half the peak. note is 'both', 'left' or 'right' (the clean side)."""
    c = len(x) // 2
    w = int(round(3 / STEP))
    i = c - w + int(np.argmax(prof[c - w:c + w + 1]))
    pk = prof[i]
    floor = np.percentile(prof, 10)
    if pk - floor <= 0:
        return None
    half = floor + 0.5 * (pk - floor)
    sm = ndi.uniform_filter1d(prof, 5)

    def walk(step):
        """Go outward from the peak; stop at the lowest point before the profile rises
        again by 10% of the peak height (a neighbour), or at the end."""
        j = lo = i
        while 0 <= j + step < len(x):
            j += step
            if sm[j] < sm[lo]:
                lo = j
            elif sm[j] > sm[lo] + 0.1 * (pk - floor):
                return lo, sm[lo] > half
        # reached the end of the line: if still above half the peak, something bright
        # runs along the profile (a crossing branch) and this side cannot be trusted
        return lo, sm[lo] > half

    left, lmerge = walk(-1)
    right, rmerge = walk(+1)
    if lmerge and rmerge:
        return None
    if lmerge or rmerge:  # mirror the clean side about the peak
        if rmerge:
            side = prof[left:i + 1]
            xs = x[left:i + 1] - x[i]
            return np.concatenate([xs, -xs[-2::-1]]) + x[i], np.concatenate([side, side[-2::-1]]), "left"
        side = prof[i:right + 1]
        xs = x[i:right + 1] - x[i]
        return np.concatenate([-xs[:0:-1], xs]) + x[i], np.concatenate([side[:0:-1], side]), "right"
    return x[left:right + 1], prof[left:right + 1], "both"


class ZMax:
    """The brightest value over the slices within ``half_window`` of a centre slice
    (the in-focus plane, allowing the traced z to be a slice off), cached per slice."""

    def __init__(self, img: np.ndarray, half_window: int):
        self.img, self.hw, self.cache = img, half_window, {}

    def __call__(self, z: int) -> np.ndarray:
        if z not in self.cache:
            z0, z1 = max(z - self.hw, 0), min(z + self.hw + 1, self.img.shape[0])
            self.cache[z] = self.img[z0:z1].max(0)
        return self.cache[z]


# --- the whole tree ---------------------------------------------------------------------


def _running(values: np.ndarray, size: int, fn) -> np.ndarray:
    if len(values) < 2:
        return values
    pad = size // 2
    v = np.pad(values, pad, mode="edge")
    return np.array([fn(v[k:k + size]) for k in range(len(values))])


def soma_radius(img_sum: np.ndarray, root_xy, open_fraction: float = 0.7) -> float:
    """Radius of a disc with the cell body's area in XY, on the in-focus image.

    The bright region around the root (above half its peak) also holds the bases of the
    dendrites; an opening with a disc of ``open_fraction`` x the region's inscribed
    radius near the root cuts off anything narrower than that, keeping the cell body."""
    x, y = (int(round(v)) for v in root_xy)
    win = img_sum[max(y - 60, 0):y + 61, max(x - 60, 0):x + 61]
    cy, cx = y - max(y - 60, 0), x - max(x - 60, 0)
    bg = np.percentile(win, 20)
    pk = np.percentile(win[max(cy - 3, 0):cy + 4, max(cx - 3, 0):cx + 4], 90)
    region = win > bg + 0.5 * (pk - bg)
    lab, _ = ndi.label(region)
    if lab[cy, cx] == 0:
        return float("nan")
    region = lab == lab[cy, cx]
    depth = ndi.distance_transform_edt(region)
    inscribed = depth[max(cy - 10, 0):cy + 11, max(cx - 10, 0):cx + 11].max()
    rr = max(int(round(open_fraction * inscribed)), 1)
    disk = np.hypot(*np.mgrid[-rr:rr + 1, -rr:rr + 1]) <= rr
    lab, _ = ndi.label(ndi.binary_opening(region, structure=disk))
    if lab[cy, cx] == 0:
        return float(inscribed)
    return float(np.sqrt((lab == lab[cy, cx]).sum() / np.pi))


def measure_radii(img: np.ndarray, tree: Tree, z_scale: float = 1.0, psf_sigma: float = PSF_SIGMA,
                  z_window: int = 1, keep_profiles: list[int] | None = None, log=print, model: str = "round",
                  min_radius: float = 1.0, junction_gap: float = 8.0):
    """New radius for every node of ``tree`` (see the module docstring).

    Returns (radii: dict node -> radius, info dict, profiles dict for ``keep_profiles``)."""
    ed = SwcEditor(tree)
    alive, root = ed.alive, ed.root
    zs = ZMax(img.astype(np.float32), z_window)
    dirs = directions(tree, alive, root)
    zmax = img.shape[0] - 1
    old = {n: float(tree.radius[n]) for n in alive}
    root_z = int(np.clip(round(tree.xyz[root][2] / z_scale), 0, zmax))
    r_soma = soma_radius(zs(root_z), tree.xyz[root][:2])
    if not np.isfinite(r_soma):
        r_soma = old[root]
    ch = children_of(tree.parent, alive)
    junctions = np.array([tree.xyz[n] for n in alive if len(ch[n]) >= 2 and n != root]).reshape(-1, 3)
    from scipy.spatial import cKDTree

    near_junction = cKDTree(junctions) if len(junctions) else None
    fitted, how = {}, {}
    keep = set(keep_profiles or [])
    profiles = {}
    nodes = [n for n in alive if n != root]
    for k, n in enumerate(nodes):
        if k and k % 4000 == 0:
            log(f"  {k:,} of {len(nodes):,} points")
        if np.linalg.norm(tree.xyz[n] - tree.xyz[root]) < r_soma:
            how[n] = "cell body"
            continue
        if near_junction is not None and near_junction.query(tree.xyz[n])[0] < junction_gap:
            how[n] = "near a branch point"  # the line across would cut the sister branch
            continue
        d = dirs[n]
        if d is None:
            how[n] = "no direction"
            continue
        perp = np.array([-d[1], d[0]])
        half_len = max(12.0, 4 * old[n] + 4 * psf_sigma)
        z = int(np.clip(round(tree.xyz[n][2] / z_scale), 0, zmax))
        x, prof = sample_profile(zs, z, tree.xyz[n][:2], perp, half_len)
        win = clean_window(x, prof)
        if win is None or len(win[0]) < 7:
            how[n] = "neighbour"
            continue
        r, x0, ok = fit_radius(win[0], win[1], psf_sigma, r0=max(old[n], 1.0), model=model)
        if not ok:
            how[n] = "fit failed"
            continue
        fitted[n], how[n] = r, "fitted" if win[2] == "both" else "fitted, one side"
        if n in keep:
            profiles[n] = {"x": x.tolist(), "profile": prof.tolist(), "used_x": win[0].tolist(),
                           "used": win[1].tolist(), "radius": r, "x0": x0, "old": old[n]}

    # smooth along each unbranched stretch; fill gaps from the stretch
    new = {root: r_soma}
    filled = kept_old = 0
    for _, seg in branches(tree.parent, alive, root).items():
        vals = np.array([fitted.get(n, np.nan) for n in seg])
        good = np.isfinite(vals)
        if not good.any():
            for n in seg:
                new[n] = old[n]
            kept_old += len(seg)
            continue
        idx = np.arange(len(seg))
        v = np.interp(idx, idx[good], vals[good])
        filled += int((~good).sum())
        v = _running(v, 15, np.median)
        v = _running(v, 5, np.mean)
        for n, r in zip(seg, v):
            new[n] = float(max(r, min_radius))
    counts = {}
    for n in nodes:
        counts[how.get(n, "?")] = counts.get(how.get(n, "?"), 0) + 1
    info = {"psf_sigma_px": psf_sigma, "model": model, "z_window_slices": 2 * z_window + 1, "soma_radius_px": round(r_soma, 2),
            "points": len(nodes), "outcome": counts,
            "share_fitted": round(sum(v for k, v in counts.items() if k.startswith("fitted")) / max(len(nodes), 1), 3),
            "share_filled_from_branch": round(filled / max(len(nodes), 1), 3),
            "share_kept_old_radius": round(kept_old / max(len(nodes), 1), 3),
            "min_radius_px": min_radius,
            "share_fitted_below_min_radius": round(sum(1 for r in fitted.values() if r < min_radius) / max(len(nodes), 1), 3),
            "share_at_min_radius_after_smoothing": round(sum(1 for n in nodes if new.get(n, 0) <= min_radius + 1e-9)
                                                         / max(len(nodes), 1), 3)}
    return new, info, profiles


def area_volume(tree: Tree, radius: dict, alive, root: int, soma: bool = True) -> tuple[float, float]:
    """Membrane area and volume of the tree as truncated cones between linked points,
    plus the cell body as a sphere (``soma``; without it, the dendrites alone). Tree parts
    inside the cell body's sphere are always left out, so links start at its surface."""
    area = vol = 0.0
    r_soma = radius[root]
    for n in alive:
        p = tree.parent[n]
        if p < 0 or p not in alive:
            continue
        a, b = tree.xyz[p], tree.xyz[n]
        h = float(np.linalg.norm(b - a))
        da = float(np.linalg.norm(a - tree.xyz[root]))
        db = float(np.linalg.norm(b - tree.xyz[root]))
        if max(da, db) <= r_soma:
            continue  # inside the cell body
        if min(da, db) < r_soma:  # the link leaves the cell body: keep the part outside
            h *= (max(da, db) - r_soma) / max(abs(db - da), 1e-9)
        r1, r2 = (radius[p] if da >= r_soma else radius[n]), radius[n]
        area += np.pi * (r1 + r2) * np.sqrt(h**2 + (r1 - r2) ** 2)
        vol += np.pi * h / 3 * (r1**2 + r1 * r2 + r2**2)
    if soma:
        area += 4 * np.pi * r_soma**2
        vol += 4 / 3 * np.pi * r_soma**3
    return float(area), float(vol)


def write_swc_radii(tree: Tree, radius: dict, out: Path, comment: str) -> Path:
    ed = SwcEditor(tree)
    rows = ed.rows()
    # rows() renumbers; map back by walking the same order
    ch = ed.children()
    order, stack = [], [ed.root]
    while stack:
        n = stack.pop()
        order.append(n)
        stack.extend(sorted(ch[n], reverse=True))
    lines = [f"# {comment}", "# id type x y z radius parent"]
    for (i, ty, x, y, z, _, p), n in zip(rows, order):
        lines.append(f"{i} {ty} {x:.3f} {y:.3f} {z:.3f} {radius[n]:.3f} {p}")
    Path(out).write_text("\n".join(lines) + "\n")
    return Path(out)


def path_distance(tree: Tree, alive, root: int) -> dict[int, float]:
    """Distance from the root along the tree."""
    ch = children_of(tree.parent, alive)
    dist, stack = {root: 0.0}, [root]
    while stack:
        n = stack.pop()
        for c in ch[n]:
            dist[c] = dist[n] + float(np.linalg.norm(tree.xyz[c] - tree.xyz[n]))
            stack.append(c)
    return dist


def plot_radius_vs_distance(tree, old, new, alive, root, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dist = path_distance(tree, alive, root)
    nodes = [n for n in alive if n != root]
    d = np.array([dist[n] for n in nodes])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    edges = np.arange(0, d.max() + 50, 50)
    for vals, label, color in ((old, "before (from the mask)", "#999999"), (new, "after (fitted to the image)", "#1f6fb4")):
        r = np.array([vals[n] for n in nodes])
        ax.scatter(d, r, s=1, alpha=0.08, color=color, rasterized=True)
        mid, med = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (d >= a) & (d < b)
            if m.sum() >= 50:
                mid.append((a + b) / 2)
                med.append(np.median(r[m]))
        ax.plot(mid, med, color=color, lw=2.2, label=label + ", median")
    ax.set_xlabel("distance from the cell body along the tree (px)")
    ax.set_ylabel("radius (px)")
    ax.set_ylim(0, 7)
    ax.set_title("Branch radius against distance from the cell body")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("image", type=Path, help="background-flattened image, outputs/cleaned.tif")
    parser.add_argument("swc", type=Path, help="tree, e.g. outputs/neuron.swc or outputs/neuron_cleaned.swc")
    parser.add_argument("--out", type=Path, help="output SWC (default <input>_radii.swc)")
    parser.add_argument("--z-scale", type=float, default=1.0, help="the Z scale the SWC was traced with")
    parser.add_argument("--psf-sigma", type=float, default=PSF_SIGMA,
                        help=f"microscope blur sideways, as a Gaussian sigma in px (default {PSF_SIGMA})")
    parser.add_argument("--z-window", type=int, default=1,
                        help="take the brightest of the slices this far above and below each point (default 1)")
    parser.add_argument("--min-radius", type=float, default=1.0,
                        help="smallest radius reported (px, default 1): narrower profiles are at the blur limit")
    parser.add_argument("--model", choices=("round", "flat"), default="round",
                        help="profile across a branch: round (default; long Z blur) or flat (thin in-focus cut)")
    args = parser.parse_args(argv)
    out = args.out or args.swc.with_name(args.swc.stem + "_radii.swc")
    if out.resolve() == args.swc.resolve():
        parser.error("--out must differ from the input SWC")

    import tifffile

    img = tifffile.imread(args.image).astype(np.float32)
    tree = Tree.read(args.swc)
    ed = SwcEditor(tree)
    print(f"{args.swc.name}: {len(ed.alive):,} points; measuring radii on {args.image.name} "
          f"(blur sigma {args.psf_sigma} px, {args.model} model, brightest of {2 * args.z_window + 1} slices)")
    old = {n: float(tree.radius[n]) for n in ed.alive}
    new, info, _ = measure_radii(img, tree, args.z_scale, args.psf_sigma, args.z_window, model=args.model,
                                 min_radius=args.min_radius)
    write_swc_radii(tree, new, out, f"radii fitted to {args.image.name} by neuroimaging.radii "
                    f"(blur sigma {args.psf_sigma} px, {args.model} model); points as in {args.swc.name}")
    a0, v0 = area_volume(tree, old, ed.alive, ed.root)
    a1, v1 = area_volume(tree, new, ed.alive, ed.root)
    d0 = area_volume(tree, old, ed.alive, ed.root, soma=False)
    d1 = area_volume(tree, new, ed.alive, ed.root, soma=False)
    dend = [n for n in ed.alive if n != ed.root]
    q = lambda r: np.percentile([r[n] for n in dend], [10, 25, 50, 75, 90]).round(2).tolist()  # noqa: E731
    report = {"input": str(args.swc), "output": str(out), **info,
              "radius_percentiles_10_25_50_75_90": {"before": q(old), "after": q(new)},
              "cell_body_radius_px": {"before": round(old[ed.root], 2), "after": round(new[ed.root], 2)},
              "membrane_area_px2": {"before": round(a0), "after": round(a1)},
              "volume_px3": {"before": round(v0), "after": round(v1)},
              "dendrites_only": {"membrane_area_px2": {"before": round(d0[0]), "after": round(d1[0])},
                                 "volume_px3": {"before": round(d0[1]), "after": round(d1[1])}}}
    out.with_suffix(".json").write_text(json.dumps(report, indent=1))
    plot_radius_vs_distance(tree, old, new, ed.alive, ed.root, out.with_name(out.stem + "_vs_distance.png"))
    print(f"fitted {info['share_fitted']:.0%} of points; filled from their branch {info['share_filled_from_branch']:.0%};"
          f" kept the old radius {info['share_kept_old_radius']:.0%}")
    print(f"median radius {report['radius_percentiles_10_25_50_75_90']['before'][2]} -> "
          f"{report['radius_percentiles_10_25_50_75_90']['after'][2]} px; cell body {old[ed.root]:.1f} -> {new[ed.root]:.1f} px")
    print(f"membrane area {a0:,.0f} -> {a1:,.0f} px^2, volume {v0:,.0f} -> {v1:,.0f} px^3 "
          f"(dendrites only: {d0[0]:,.0f} -> {d1[0]:,.0f} px^2, {d0[1]:,.0f} -> {d1[1]:,.0f} px^3)")
    print(f"{info['share_at_min_radius_after_smoothing']:.0%} of points at the {args.min_radius:g} px floor (blur limit)")
    print(f"wrote {out}, {out.with_suffix('.json').name}, {out.stem}_vs_distance.png")
    return report


if __name__ == "__main__":
    main()
