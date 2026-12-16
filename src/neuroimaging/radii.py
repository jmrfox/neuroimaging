"""Measure branch radii for an SWC tree from the image, for cable models.

Run from the repo root:
    uv run python -m neuroimaging.radii outputs/cleaned.tif outputs/neuron_cleaned.swc \
        --raw data/preprocessed_stitched.tif [--out ...] [--psf-sigma 2.3]

Why: the radii from tracing (``neuroimaging.trace``, kimimaro) are the 3D distance from
the centre line to the nearest mask edge. The stack is shallow in Z, so the nearest edge
is often above or below the branch rather than beside it. Membrane area and resistance in
a cable model depend strongly on the radius, so this measures it again, sideways in XY,
from the image itself.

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
     Where the top of the profile is clipped (the camera saturated: ``--raw`` gives the
     source stack, whose maximum value marks it; or the top is flat and a clipped model
     fits much better), the model is cut off at the observed ceiling, so only the flanks
     below it set the radius. A plain fit reads a clipped top as a wider branch.
     Points within ``junction_gap`` (8 px) of a branch point are not fitted: there the
     line across also cuts the sister branch. Nor are points within 1.5 x the cell body's
     radius of the root: there the line across a trunk also crosses the cell body.
  5. Radii are smoothed along each unbranched stretch (running median over 15 points,
     about 15 px, then mean over 5; real changes in thickness happen over tens of px).
     Points not fitted take the value interpolated along their stretch (at a branch's
     start: the branch's own first values); if the whole stretch failed, the old radius.
     Around each branch point no radius may exceed the parent's own radius just upstream
     (``cap_at_junctions``): sister branches that part at a shallow angle stay within
     the blur of each other for a while and would read as one wide branch.
     Radii below the resolution limit (``resolution_limit``: about 0.75 x the blur, where
     a branch's profile becomes 10% wider than the blur alone) are not measurements; they
     are flagged and reported at the limit (``--min-radius`` overrides). All shares are
     reported, and per-point flags written to ``<out>_points.csv``.
  6. The cell body (root) gets the radius of a disc with the cell body's area in XY, on
     the in-focus image: its edge along 72 rays from the root, at half-way between the
     background and the cell body's own brightness; rays that run out along a dendrite
     (over 1.25 x the median ray) are cut back to the median (``soma_rays``).

Assumptions to check when the microscope details are known: the sideways blur
(``--psf-sigma``, default 2.3 px, estimated from the softness of branch edges in this
stack; see docs/design.md), the profile model, and that branches are round. Units stay
XY pixels.

Writes ``--out`` (default: ``<input>_radii.swc``; never the input itself) with the same
points and new radii, a JSON report beside it (radius distributions, membrane area and
volume before and after, and again at the ends of ``--blur-range``; fallback shares), the
per-point flags as CSV and a plot of radius against distance from the cell body.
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


def fit_radius(x: np.ndarray, prof: np.ndarray, sigma: float, r0: float = 2.0, model: str = "round",
               ceiling: float | None = None, full: bool = False):
    """Fit A * cylinder_profile(x - x0, R, sigma) + B, cut off at ``ceiling`` if given (a
    clipped model: the top of the profile is flat because the camera saturated, so only
    the flanks below the ceiling carry the shape). Returns (R, x0, ok), plus the fit's
    cost (half the sum of squared residuals) with ``full``."""
    lo, hi = float(prof.min()), float(prof.max())
    if hi <= lo:
        return (np.nan, 0.0, False, np.inf) if full else (np.nan, 0.0, False)

    def resid(p):
        r, x0, a, b = p
        m = a * cylinder_profile(x - x0, r, sigma, model) + b
        return (np.minimum(m, ceiling) if ceiling is not None else m) - prof

    p0 = [max(r0, 0.6), 0.0, (hi - lo) / max(r0, 0.6), lo]
    try:
        res = least_squares(resid, p0, bounds=([0.2, -3, 0, -np.inf], [25, 3, np.inf, np.inf]),
                            x_scale=[1, 1, p0[2] or 1, (hi - lo) or 1], diff_step=1e-3, max_nfev=200)
    except ValueError:
        return (np.nan, 0.0, False, np.inf) if full else (np.nan, 0.0, False)
    r, x0, a, b = res.x
    ok = res.success and a > 0 and 0.2 < r < 25
    return (float(r), float(x0), bool(ok), float(res.cost)) if full else (float(r), float(x0), bool(ok))


def fit_point(x: np.ndarray, prof: np.ndarray, sigma: float, r0: float, model: str = "round",
              saturated: bool = False, flat_gain: float = 0.7):
    """Fit one profile, allowing for a clipped top. Returns (R, x0, ok, note), where note is
    "" (plain fit), "saturated" (the source image hit its maximum here: clipped model) or
    "flat top" (the clipped model fits much better, cost below ``flat_gain`` x the plain
    one, and gives a smaller radius: a plateau the round model would read as too wide)."""
    r, x0, ok, cost = fit_radius(x, prof, sigma, r0, model, full=True)
    floor, pk = float(prof.min()), float(prof.max())
    top = prof >= floor + 0.9 * (pk - floor)
    ceiling = float(np.median(prof[top]))
    if ok and not saturated:  # only try the clipped model where the plain one overshoots the top
        a_b = least_squares(lambda q: q[0] * cylinder_profile(x - x0, r, sigma, model) + q[1] - prof,
                            [pk - floor, floor]).x
        if a_b[0] * cylinder_profile(np.array([0.0]), r, sigma, model)[0] + a_b[1] < ceiling + 0.03 * (ceiling - floor):
            return r, x0, ok, ""
    rc, x0c, okc, costc = fit_radius(x, prof, sigma, r0, model, ceiling=ceiling, full=True)
    if okc and saturated:
        return rc, x0c, True, "saturated"
    if okc and ok and costc < flat_gain * cost and rc < r:
        return rc, x0c, True, "flat top"
    return r, x0, ok, ""


def resolution_limit(sigma: float, model: str = "round", gain: float = 1.10) -> float:
    """Smallest radius the image can resolve under blur ``sigma``: the radius at which the
    profile's width at half brightness is ``gain`` (10%) wider than that of an infinitely
    thin line, which is the blur alone. Below it, profiles of different radii differ by
    less than the noise, so a fitted radius there is not a measurement. About 0.75 x sigma."""
    if sigma <= 0.05:
        return 0.0
    x = np.arange(-6 * sigma - 12, 6 * sigma + 12, 0.01)
    target = gain * np.sqrt(2 * np.log(2)) * sigma

    def half_width(r):
        p = cylinder_profile(x, r, sigma, model)
        return x[np.nonzero(p >= 0.5 * p.max())[0][-1]]

    lo, hi = 0.3, 10.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if half_width(mid) < target else (lo, mid)
    return round(0.5 * (lo + hi), 2)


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


def soma_rays(plane: np.ndarray, root_xy, n_rays: int = 72, max_r: float = 60.0, cut: float = 1.25):
    """The cell body's outline in the in-focus XY image, along ``n_rays`` rays from the root.

    Along each ray, the edge is where brightness falls below half-way between the
    background and the cell body's own brightness (median within 5 px of the root). Rays
    that run out along a dendrite (longer than ``cut`` x the median ray) are cut back to
    the median: those directions are dendrite bases, not cell body. Returns a dict with
    the angles, the ray lengths before and after the cut, the level, and the radius of a
    disc with the area of the cut outline."""
    x, y = float(root_xy[0]), float(root_xy[1])
    xi, yi = int(round(x)), int(round(y))
    y0, x0 = max(yi - 80, 0), max(xi - 80, 0)
    win = ndi.gaussian_filter(plane[y0:yi + 81, x0:xi + 81].astype(np.float32), 1.0)
    cx, cy = x - x0, y - y0
    yy, xx = np.mgrid[:win.shape[0], :win.shape[1]]
    near = np.hypot(xx - cx, yy - cy) <= 5
    bg = float(np.percentile(win, 20))
    body = float(np.median(win[near]))
    level = bg + 0.5 * (body - bg)
    angles = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
    steps = np.arange(0, max_r, 0.5)
    rays = np.full(n_rays, max_r)
    for k, a in enumerate(angles):
        v = ndi.map_coordinates(win, [cy + steps * np.sin(a), cx + steps * np.cos(a)], order=1, mode="nearest")
        below = np.nonzero(v < level)[0]
        if len(below):
            rays[k] = steps[below[0]]
    med = float(np.median(rays))
    cut_rays = np.minimum(rays, cut * med)
    cut_rays[rays > cut * med] = med
    return {"angles": angles, "rays": rays, "rays_cut": cut_rays, "level": level, "body_level": body,
            "background": bg, "n_cut": int((rays > cut * med).sum()),
            "radius": float(np.sqrt(np.mean(cut_rays**2)))}


def soma_radius(plane: np.ndarray, root_xy) -> float:
    """Radius of a disc with the cell body's area in XY, dendrite bases cut off (``soma_rays``)."""
    return soma_rays(plane, root_xy)["radius"]


def cap_at_junctions(tree: Tree, alive, root: int, radius: dict, zone: float = 20.0,
                     upstream: tuple[float, float] = (10.0, 30.0)) -> set:
    """Keep branch points from swelling: around each branch point, no radius may exceed
    the parent branch's own radius there (the median over 10 to 30 px upstream). Applies
    to the parent's last 10 px and to everything within ``zone`` px downstream. Near a
    branch point the line across a branch also cuts its sister, and sister branches that
    part at a shallow angle stay within the blur of each other for a while, so widths
    there read too large. Changes ``radius`` in place; returns the nodes capped."""
    ch = children_of(tree.parent, alive)
    order, stack = [], [root]
    while stack:  # from the root outward, so a capped parent feeds its children
        n = stack.pop()
        order.append(n)
        stack.extend(ch[n])
    capped = set()
    for j in order:
        if j == root or len(ch[j]) < 2:
            continue
        vals, near, n, d = [], [j], j, 0.0
        while True:
            p = tree.parent[n]
            if p < 0 or p not in alive or p == root:
                break
            d += float(np.linalg.norm(tree.xyz[n] - tree.xyz[p]))
            n = p
            if d > upstream[1]:
                break
            (vals if d >= upstream[0] else near).append(n)
        if not vals:
            continue
        rp = float(np.median([radius[v] for v in vals]))
        todo = [(c, float(np.linalg.norm(tree.xyz[c] - tree.xyz[j]))) for c in ch[j]]
        while todo:
            c, dc = todo.pop()
            if dc > zone:
                continue
            near.append(c)
            todo.extend((g, dc + float(np.linalg.norm(tree.xyz[g] - tree.xyz[c]))) for g in ch[c])
        for v in near:
            if radius[v] > rp:
                radius[v] = rp
                capped.add(v)
    return capped


def measure_radii(img: np.ndarray, tree: Tree, z_scale: float = 1.0, psf_sigma: float = PSF_SIGMA,
                  z_window: int = 1, keep_profiles: list[int] | None = None, log=print, model: str = "round",
                  min_radius: float | None = None, junction_gap: float = 8.0, junction_zone: float = 20.0,
                  saturated: np.ndarray | None = None, cache: dict | None = None):
    """New radius for every node of ``tree`` (see the module docstring).

    ``saturated``: optional boolean stack, True where the source image hit its maximum.
    ``min_radius``: floor for radii; default the resolution limit for ``psf_sigma``.
    ``cache``: a dict reused between calls on the same image and tree (profiles are
    sampled once; only the fits change), for running several blur values.

    Returns (radii: dict node -> radius, info dict, profiles dict for ``keep_profiles``)."""
    ed = SwcEditor(tree)
    alive, root = ed.alive, ed.root
    res_limit = resolution_limit(psf_sigma, model)
    if min_radius is None:
        min_radius = max(res_limit, 0.5)
    cache = {} if cache is None else cache
    if "samples" not in cache:
        cache["samples"] = _sample_all(img, tree, ed, z_scale, z_window, junction_gap, saturated, log)
    samples, r_soma = cache["samples"]["points"], cache["samples"]["soma_radius"]
    old = {n: float(tree.radius[n]) for n in alive}
    fitted, how = {}, {}
    keep = set(keep_profiles or [])
    profiles = {}
    nodes = [n for n in alive if n != root]
    for n in nodes:
        smp = samples[n]
        if isinstance(smp, str):
            how[n] = smp
            continue
        x, prof, wx, wp, side, sat = smp
        r, x0, ok, note = fit_point(wx, wp, psf_sigma, r0=max(old[n], 1.0), model=model, saturated=sat)
        if not ok:
            how[n] = "fit failed"
            continue
        fitted[n] = r
        how[n] = ("fitted" if side == "both" else "fitted, one side") + (f", clipped top ({note})" if note else "")
        if n in keep:
            profiles[n] = {"x": x.tolist(), "profile": prof.tolist(), "used_x": wx.tolist(),
                           "used": wp.tolist(), "radius": r, "x0": x0, "old": old[n], "note": note}

    # smooth along each unbranched stretch; fill gaps from the stretch (at a branch's
    # start that is the child branch's own first values)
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
            new[n] = float(r)
    capped = cap_at_junctions(tree, alive, root, new, zone=junction_zone)
    below = {n for n in nodes if new[n] < res_limit}
    for n in nodes:
        new[n] = max(new[n], min_radius)
    counts = {}
    for n in nodes:
        counts[how.get(n, "?")] = counts.get(how.get(n, "?"), 0) + 1
    share = lambda k: round(k / max(len(nodes), 1), 3)  # noqa: E731
    info = {"psf_sigma_px": psf_sigma, "model": model, "z_window_slices": 2 * z_window + 1,
            "soma_radius_px": round(r_soma, 2), "soma": cache["samples"]["soma"],
            "points": len(nodes), "outcome": counts,
            "share_fitted": share(sum(v for k, v in counts.items() if k.startswith("fitted"))),
            "share_clipped_top": share(sum(v for k, v in counts.items() if "clipped" in k)),
            "share_filled_from_branch": share(filled), "share_kept_old_radius": share(kept_old),
            "share_capped_at_branch_points": share(len(capped)),
            "resolution_limit_px": res_limit, "min_radius_px": round(min_radius, 2),
            "share_below_resolution_limit": share(len(below)),
            "flags": {"below_resolution_limit": below, "capped_at_branch_point": capped, "how": how}}
    return new, info, profiles


def _sample_all(img, tree, ed, z_scale, z_window, junction_gap, saturated, log, soma_gap: float = 1.5):
    """Profiles across every point (the part fitted, see ``clean_window``), the cell body,
    and which points are skipped and why. Independent of the blur, so sampled once."""
    from scipy.spatial import cKDTree

    alive, root = ed.alive, ed.root
    zs = ZMax(img.astype(np.float32), z_window)
    zsat = ZMax(saturated.astype(np.float32), z_window) if saturated is not None else None
    dirs = directions(tree, alive, root)
    zmax = img.shape[0] - 1
    root_z = int(np.clip(round(tree.xyz[root][2] / z_scale), 0, zmax))
    soma = soma_rays(zs(root_z), tree.xyz[root][:2])
    r_soma = soma["radius"] if np.isfinite(soma["radius"]) else float(tree.radius[root])
    ch = children_of(tree.parent, alive)
    junctions = np.array([tree.xyz[n] for n in alive if len(ch[n]) >= 2 and n != root]).reshape(-1, 3)
    near_junction = cKDTree(junctions) if len(junctions) else None
    out = {}
    nodes = [n for n in alive if n != root]
    for k, n in enumerate(nodes):
        if k and k % 4000 == 0:
            log(f"  sampled {k:,} of {len(nodes):,} points")
        d_root = np.linalg.norm(tree.xyz[n] - tree.xyz[root])
        if d_root < r_soma:
            out[n] = "cell body"
            continue
        if d_root < soma_gap * r_soma:  # the line across the trunk would also cross the cell body
            out[n] = "next to the cell body"
            continue
        if near_junction is not None and near_junction.query(tree.xyz[n])[0] < junction_gap:
            out[n] = "near a branch point"  # the line across would cut the sister branch
            continue
        d = dirs[n]
        if d is None:
            out[n] = "no direction"
            continue
        perp = np.array([-d[1], d[0]])
        half_len = max(12.0, 4 * float(tree.radius[n]) + 12)
        z = int(np.clip(round(tree.xyz[n][2] / z_scale), 0, zmax))
        x, prof = sample_profile(zs, z, tree.xyz[n][:2], perp, half_len)
        win = clean_window(x, prof)
        if win is None or len(win[0]) < 7:
            out[n] = "neighbour"
            continue
        sat = False
        if zsat is not None:
            _, sp = sample_profile(zsat, z, tree.xyz[n][:2], perp, half_len)
            sat = bool((sp[(x >= win[0].min()) & (x <= win[0].max())] > 0).any())
        out[n] = (x, prof, win[0], win[1], win[2], sat)
    soma_info = {"radius_px": round(r_soma, 2), "directions": len(soma["rays"]),
                 "directions_cut_as_dendrite_bases": soma["n_cut"],
                 "median_ray_px": round(float(np.median(soma["rays"])), 2),
                 "shortest_ray_px": round(float(soma["rays"].min()), 2)}
    return {"points": out, "soma_radius": r_soma, "soma": soma_info}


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


def write_swc_radii(tree: Tree, radius: dict, out: Path, comment: str, ids: dict | None = None) -> Path:
    """Write the tree with new radii (points renumbered as ``SwcEditor.rows``); fills
    ``ids`` (node -> id in the file) if given."""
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
        if ids is not None:
            ids[n] = i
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
    parser.add_argument("--raw", type=Path,
                        help="the source stack before background flattening (data/preprocessed_stitched.tif), to "
                             "find where the camera saturated; recommended")
    parser.add_argument("--saturation", type=float, default=None,
                        help="value at which the source stack saturates (default: its dtype maximum, 65535)")
    parser.add_argument("--z-scale", type=float, default=1.0, help="the Z scale the SWC was traced with")
    parser.add_argument("--psf-sigma", type=float, default=PSF_SIGMA,
                        help=f"microscope blur sideways, as a Gaussian sigma in px (default {PSF_SIGMA})")
    parser.add_argument("--blur-range", type=float, nargs=2, default=[1.8, 2.8], metavar=("LOW", "HIGH"),
                        help="also measure at these blur values and report totals as a range (default 1.8 2.8)")
    parser.add_argument("--no-range", action="store_true", help="skip the blur range (3x faster)")
    parser.add_argument("--z-window", type=int, default=1,
                        help="take the brightest of the slices this far above and below each point (default 1)")
    parser.add_argument("--min-radius", type=float, default=None,
                        help="smallest radius reported (px); default the resolution limit for the blur "
                             "(about 0.75 x psf-sigma)")
    parser.add_argument("--model", choices=("round", "flat"), default="round",
                        help="profile across a branch: round (default; long Z blur) or flat (thin in-focus cut)")
    args = parser.parse_args(argv)
    out = args.out or args.swc.with_name(args.swc.stem + "_radii.swc")
    if out.resolve() == args.swc.resolve():
        parser.error("--out must differ from the input SWC")

    import tifffile

    img = tifffile.imread(args.image).astype(np.float32)
    saturated = None
    if args.raw:
        raw = tifffile.imread(args.raw)
        level = args.saturation if args.saturation is not None else (
            np.iinfo(raw.dtype).max if np.issubdtype(raw.dtype, np.integer) else float(raw.max()))
        saturated = raw >= level
        del raw
    tree = Tree.read(args.swc)
    ed = SwcEditor(tree)
    print(f"{args.swc.name}: {len(ed.alive):,} points; measuring radii on {args.image.name} "
          f"(blur sigma {args.psf_sigma} px, {args.model} model, brightest of {2 * args.z_window + 1} slices"
          + (f", saturation from {args.raw.name}" if args.raw else ", no source stack: saturation from flat tops only")
          + ")")
    old = {n: float(tree.radius[n]) for n in ed.alive}
    cache: dict = {}
    new, info, _ = measure_radii(img, tree, args.z_scale, args.psf_sigma, args.z_window, model=args.model,
                                 min_radius=args.min_radius, saturated=saturated, cache=cache)
    flags = info.pop("flags")
    ids: dict = {}
    write_swc_radii(tree, new, out, f"radii fitted to {args.image.name} by neuroimaging.radii "
                    f"(blur sigma {args.psf_sigma} px, {args.model} model, radii at least {info['min_radius_px']} px: "
                    f"the resolution limit); points as in {args.swc.name}; flags in {out.stem}_points.csv", ids)
    with open(out.with_name(out.stem + "_points.csv"), "w", encoding="utf-8") as f:
        f.write("id,x,y,z,old_radius,new_radius,how,below_resolution_limit,capped_at_branch_point\n")
        for n in sorted(ids, key=ids.get):
            x, y, z = tree.xyz[n]
            f.write(f"{ids[n]},{x:.3f},{y:.3f},{z:.3f},{old[n]:.3f},{new[n]:.3f},"
                    f"\"{flags['how'].get(n, 'cell body (root)')}\",{int(n in flags['below_resolution_limit'])},"
                    f"{int(n in flags['capped_at_branch_point'])}\n")
    dend = [n for n in ed.alive if n != ed.root]
    q = lambda r: np.percentile([r[n] for n in dend], [10, 25, 50, 75, 90]).round(2).tolist()  # noqa: E731

    def totals(r):
        a, v = area_volume(tree, r, ed.alive, ed.root)
        da, dv = area_volume(tree, r, ed.alive, ed.root, soma=False)
        return {"membrane_area_px2": round(a), "volume_px3": round(v),
                "dendrites_only": {"membrane_area_px2": round(da), "volume_px3": round(dv)}}

    before, after = totals(old), totals(new)
    report = {"input": str(args.swc), "output": str(out), **info,
              "radius_percentiles_10_25_50_75_90": {"before": q(old), "after": q(new)},
              "cell_body_radius_px": {"before": round(old[ed.root], 2), "after": round(new[ed.root], 2)},
              "membrane_area_px2": {"before": before["membrane_area_px2"], "after": after["membrane_area_px2"]},
              "volume_px3": {"before": before["volume_px3"], "after": after["volume_px3"]},
              "dendrites_only": {k: {"before": before["dendrites_only"][k], "after": after["dendrites_only"][k]}
                                 for k in ("membrane_area_px2", "volume_px3")}}
    if not args.no_range:
        rng = {}
        for sig in args.blur_range:
            print(f"  again at blur sigma {sig} px for the range")
            r2, i2, _ = measure_radii(img, tree, args.z_scale, sig, args.z_window, model=args.model,
                                      min_radius=args.min_radius, saturated=saturated, cache=cache, log=lambda *_: None)
            rng[f"blur {sig}"] = {"radius_percentiles_10_25_50_75_90": q(r2), **totals(r2),
                                  "resolution_limit_px": i2["resolution_limit_px"],
                                  "share_below_resolution_limit": i2["share_below_resolution_limit"]}
        report["blur_range"] = rng
    out.with_suffix(".json").write_text(json.dumps(report, indent=1))
    plot_radius_vs_distance(tree, old, new, ed.alive, ed.root, out.with_name(out.stem + "_vs_distance.png"))
    pa = report["radius_percentiles_10_25_50_75_90"]
    print(f"fitted {info['share_fitted']:.0%} of points ({info['share_clipped_top']:.0%} with a clipped top); "
          f"filled from their branch {info['share_filled_from_branch']:.0%}; kept the old radius "
          f"{info['share_kept_old_radius']:.0%}; capped at branch points {info['share_capped_at_branch_points']:.0%}")
    print(f"median radius {pa['before'][2]} -> {pa['after'][2]} px, 90th percentile {pa['before'][4]} -> {pa['after'][4]}; "
          f"cell body {old[ed.root]:.1f} -> {new[ed.root]:.1f} px")
    print(f"{info['share_below_resolution_limit']:.0%} of points below the resolution limit "
          f"({info['resolution_limit_px']} px for blur {args.psf_sigma}), reported at it")
    da, dv = report["dendrites_only"]["membrane_area_px2"], report["dendrites_only"]["volume_px3"]
    line = f"dendrites: membrane area {da['before']:,} -> {da['after']:,} px^2, volume {dv['before']:,} -> {dv['after']:,} px^3"
    if "blur_range" in report:
        lo, hi = (report["blur_range"][f"blur {s}"]["dendrites_only"] for s in args.blur_range)
        line += (f"; over blur {args.blur_range[0]} to {args.blur_range[1]}: area {lo['membrane_area_px2']:,} to "
                 f"{hi['membrane_area_px2']:,}, volume {lo['volume_px3']:,} to {hi['volume_px3']:,}")
    print(line)
    print(f"wrote {out}, {out.with_suffix('.json').name}, {out.stem}_points.csv, {out.stem}_vs_distance.png")
    return report


if __name__ == "__main__":
    main()
