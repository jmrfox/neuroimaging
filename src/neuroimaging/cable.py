"""An SWC tree as a cable model: one tube (truncated cone) per parent-child link.

Pure numpy, so it can be tested without napari; ``neuroimaging.viz3d`` draws the result
as a napari surface. Positions are used as given: (z, y, x) in world units, which for
our SWC files means XY pixels with z already multiplied by the tracing z-scale, so a
tube of radius r is round in the viewer.

How the mesh is built:

- Every non-soma point gets a ring of ``sides`` vertices, perpendicular to the path
  there (the mean of the directions in and out) and as wide as its radius. Along an
  unbranched run, consecutive links share these rings, so the tube is one closed sleeve.
- A link that starts at a branch point or at the soma starts with its own ring, at the
  parent's position and along the link. From a branch point that ring has the branch
  point's radius; from the soma it has the child's radius (starting inside the soma
  ball, rather than as a cone from the soma's full width).
- Ring frames are carried from parent to child by parallel transport (the smallest
  rotation that follows the path), so vertex j of one ring lies beside vertex j of the
  next and the tube does not twist.
- Balls of the point's radius cover the joints the rings cannot: branch points, tips
  and an open root (``caps``). Soma points (type 1) are drawn as balls of their radius.
"""

from __future__ import annotations

import numpy as np

SOMA = 1
SMOOTH = 4  # passes of ring-direction smoothing along unbranched runs
_EPS = 1e-9


def parent_index(ids: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """Row of each point's parent (-1 for a root, or a parent id not in the file)."""
    index = {int(i): k for k, i in enumerate(ids)}
    return np.array([index.get(int(p), -1) for p in parents], dtype=int)


def has_radii(radius: np.ndarray, types: np.ndarray | None = None) -> bool:
    """True if the radii say something: positive and not all equal (soma points aside)."""
    r = np.asarray(radius, float)
    if types is not None:
        r = r[np.asarray(types) != SOMA]
    return r.size > 0 and bool(np.all(r > 0)) and bool(np.ptp(r) > 0)


def _unit(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors along the rows of ``v``, and which rows had a length at all."""
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    ok = n[..., 0] > _EPS
    return np.where(ok[..., None], v / np.where(n > _EPS, n, 1.0), 0.0), ok


def _perpendicular(t: np.ndarray) -> np.ndarray:
    """Any unit vector perpendicular to each (unit) row of ``t``."""
    a = np.where((np.abs(t[:, 2]) < 0.9)[:, None], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0])
    return _unit(np.cross(t, a))[0]


def _transport(u_ref: np.ndarray, t: np.ndarray) -> np.ndarray:
    """``u_ref`` turned into the plane perpendicular to ``t`` (falls back to any perpendicular)."""
    u, ok = _unit(u_ref - (u_ref * t).sum(1, keepdims=True) * t)
    if not ok.all():
        u[~ok] = _perpendicular(t[~ok])
    return u


def _depths(parent: np.ndarray) -> np.ndarray:
    """Number of links from each point up to its root, by pointer jumping."""
    n = len(parent)
    depth = (parent >= 0).astype(np.int64)
    anc = parent.copy()
    for _ in range(64):
        live = anc >= 0
        if not live.any():
            return depth
        new_depth = depth.copy()
        new_depth[live] += depth[anc[live]]
        new_anc = anc.copy()
        new_anc[live] = anc[anc[live]]
        depth, anc = new_depth, new_anc
    raise ValueError(f"the tree has a cycle (no root above some of its {n} points)")


def _ball_template(sides: int) -> tuple[np.ndarray, np.ndarray]:
    """A unit UV sphere: ``sides`` around, poles along z; equator included."""
    rows = max(4, sides // 2 + sides // 2 % 2)  # even, so there is an equator
    phi = np.pi * np.arange(1, rows) / rows
    theta = 2 * np.pi * np.arange(sides) / sides
    ring = np.stack([np.repeat(np.cos(phi), sides),
                     np.outer(np.sin(phi), np.sin(theta)).ravel(),
                     np.outer(np.sin(phi), np.cos(theta)).ravel()], axis=1)
    verts = np.vstack([ring, [[1.0, 0, 0], [-1.0, 0, 0]]])
    top, bottom = len(ring), len(ring) + 1
    j = np.arange(sides)
    jn = (j + 1) % sides
    faces = [np.stack([np.full(sides, top), jn, j], 1)]
    for i in range(rows - 2):
        a, b = i * sides, (i + 1) * sides
        faces += [np.stack([a + j, a + jn, b + jn], 1), np.stack([a + j, b + jn, b + j], 1)]
    last = (rows - 2) * sides
    faces.append(np.stack([np.full(sides, bottom), last + j, last + jn], 1))
    return verts, np.vstack(faces)


def _balls(centres, radii, sides):
    tv, tf = _ball_template(sides)
    v = (centres[:, None, :] + radii[:, None, None] * tv[None]).reshape(-1, 3)
    f = (tf[None] + len(tv) * np.arange(len(centres))[:, None, None]).reshape(-1, 3)
    return v, f, np.repeat(radii, len(tv))


def _smooth_tangents(t: np.ndarray, prev: np.ndarray, nxt: np.ndarray, times: int) -> np.ndarray:
    """Average each ring direction with its neighbours' along unbranched runs, ``times`` times.

    Traced points are about 1 px apart, but a dendrite near the soma can be 15 px wide:
    there, a few degrees of wobble in the path tilts consecutive rings enough to cut
    through each other, which shows as ridges. Averaging over a few neighbours removes
    the wobble and keeps real bends. It also gives a zero-length link a direction.
    """
    t = t.copy()
    has_prev, has_next = prev >= 0, nxt >= 0
    for _ in range(times):
        s = t.copy()
        s[has_prev] += 0.5 * t[prev[has_prev]]
        s[has_next] += 0.5 * t[nxt[has_next]]
        t = _unit(s)[0]
    for _ in range(64):  # points still without a direction take one from a neighbour
        lost = np.linalg.norm(t, axis=1) < 0.5
        if not lost.any():
            break
        s = np.zeros_like(t)
        lp, ln = lost & has_prev, lost & has_next
        s[lp] += t[prev[lp]]
        s[ln] += t[nxt[ln]]
        t[lost] = _unit(s[lost])[0]
    return t


def cable_mesh(zyx, radius, parent, types=None, sides: int = 10, caps: bool = True,
               soma_sides: int | None = None, smooth: int = SMOOTH) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tube mesh of an SWC tree; returns (vertices (z, y, x), triangles, radius at each vertex).

    ``parent`` holds each point's parent row (-1 for a root; see ``parent_index``),
    ``types`` the SWC types (1 = soma, drawn as a ball; default: no soma). ``sides`` is
    the number of vertices around each ring; ``caps`` adds balls at branch points, tips
    and an open root; ``soma_sides`` sets the soma ball's resolution (default 2 x sides).
    ``smooth`` is how many times each ring's direction is averaged with its neighbours'
    along an unbranched run (0: none); see ``_smooth_tangents``.
    """
    if sides < 3:
        raise ValueError(f"sides must be at least 3, got {sides}")
    zyx = np.asarray(zyx, float).reshape(-1, 3)
    radius = np.asarray(radius, float).ravel()
    parent = np.asarray(parent, int).ravel()
    n = len(zyx)
    soma = np.zeros(n, bool) if types is None else np.asarray(types).ravel() == SOMA
    if n == 0:
        return np.empty((0, 3)), np.empty((0, 3), int), np.empty(0)

    # links: every non-soma point with a parent; its start ring is shared or fresh
    seg = (parent >= 0) & ~soma
    nchild = np.bincount(parent[seg], minlength=n)
    only_child = np.full(n, -1)
    single = seg & (nchild[np.maximum(parent, 0)] == 1)
    only_child[parent[single]] = np.flatnonzero(single)
    d_in = np.where(seg[:, None], zyx - zyx[np.maximum(parent, 0)], 0.0)
    d_out = np.where((only_child >= 0)[:, None], zyx[np.maximum(only_child, 0)] - zyx, 0.0)
    u_in, ok_in = _unit(d_in)
    u_out = _unit(d_out)[0]
    t_mean, ok_mean = _unit(u_in + u_out)
    fresh = seg & (soma[np.maximum(parent, 0)] | (nchild[np.maximum(parent, 0)] != 1))
    t0 = np.where(ok_mean[:, None], t_mean, np.where(ok_in[:, None], u_in, u_out))
    prev = np.where(seg & ~fresh, parent, -1)  # the point whose ring this one's link starts from
    tangent = _smooth_tangents(t0, prev, only_child, smooth)
    tangent[np.linalg.norm(tangent, axis=1) < 0.5] = [0.0, 0.0, 1.0]  # a lone point: any way

    u_node = np.zeros((n, 3))
    t_fresh = np.zeros((n, 3))
    u_fresh = np.zeros((n, 3))
    depth = _depths(parent)
    order = np.argsort(depth, kind="stable")
    bounds = np.flatnonzero(np.diff(depth[order])) + 1
    for level in np.split(order, bounds):
        c = level[~soma[level]]
        if not len(c):
            continue
        p = np.maximum(parent[c], 0)
        has_p = parent[c] >= 0
        p_ok = has_p & ~soma[p]  # parent has a ring of its own, already done
        t = tangent[c]
        # the frame this point's ring is turned from: its link's start ring
        u_ref = np.where(p_ok[:, None], u_node[p], 0.0)
        f = fresh[c]
        if f.any():
            cf = c[f]
            tf = np.where(ok_in[cf, None], u_in[cf], t[f])
            t_fresh[cf] = tf
            uf = _transport(u_ref[f], tf)
            u_fresh[cf] = uf
            u_ref[f] = uf
        u_node[c] = _transport(np.where(has_p[:, None], u_ref, 0.0), t)

    # rings: one per non-soma point (in point order), then one per fresh link start
    node_pts = np.flatnonzero(~soma)
    fresh_pts = np.flatnonzero(fresh)
    ring_of = np.full(n, -1)
    ring_of[node_pts] = np.arange(len(node_pts))
    fresh_ring = np.full(n, -1)
    fresh_ring[fresh_pts] = len(node_pts) + np.arange(len(fresh_pts))
    fp = parent[fresh_pts]
    centre = np.vstack([zyx[node_pts], zyx[fp]])
    rr = np.concatenate([radius[node_pts], np.where(soma[fp], radius[fresh_pts], radius[fp])])
    tt = np.vstack([tangent[node_pts], t_fresh[fresh_pts]])
    uu = np.vstack([u_node[node_pts], u_fresh[fresh_pts]])
    ww = np.cross(tt, uu)
    theta = 2 * np.pi * np.arange(sides) / sides
    ring_v = (centre[:, None] + rr[:, None, None] * (np.cos(theta)[None, :, None] * uu[:, None]
                                                    + np.sin(theta)[None, :, None] * ww[:, None]))
    verts = [ring_v.reshape(-1, 3)]
    values = [np.repeat(rr, sides)]

    links = np.flatnonzero(seg)
    start = np.where(fresh[links], fresh_ring[links], ring_of[np.maximum(parent[links], 0)])
    end = ring_of[links]
    j = np.arange(sides)
    jn = (j + 1) % sides
    a = start[:, None] * sides
    b = end[:, None] * sides
    tri1 = np.stack([a + j, a + jn, b + jn], -1)
    tri2 = np.stack([a + j, b + jn, b + j], -1)
    faces = [np.stack([tri1, tri2], 1).reshape(-1, 3)]
    count = len(verts[0])

    ball_at = []
    if caps:
        degree = nchild + seg
        ball_at.append(np.flatnonzero(~soma & (degree != 2)))
    for pts, k in ((np.concatenate(ball_at) if ball_at else np.empty(0, int), sides),
                   (np.flatnonzero(soma), soma_sides or 2 * sides)):
        if len(pts):
            bv, bf, bval = _balls(zyx[pts], radius[pts], k)
            verts.append(bv)
            faces.append(bf + count)
            values.append(bval)
            count += len(bv)
    return np.vstack(verts), np.vstack(faces).astype(np.int64), np.concatenate(values)
