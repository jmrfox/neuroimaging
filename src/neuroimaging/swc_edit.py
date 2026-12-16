"""Editing an SWC tree by hand: the logic behind ``neuroimaging.cleanup``, with no napari.

An SWC tree is a set of points (nodes), each with a position, a radius and a parent; one
node, the root, has none. A *branch* here is an unbranched stretch of the tree: it runs
from a branch point (or the root) down to the next branch point or tip. Branches are
named by their last node's id.

``SwcEditor`` keeps the original tree and a list of edits:
  - delete a branch, which also removes everything downstream of it (further from the
    root), because that part would be cut off;
  - add a branch from a guide tree (for example PyTube's tracing), attached at the
    nearest point of the tree;
  - undo, any number of steps;
  - save: a valid SWC (ids 1..N, root first, parents before children) and a JSON log.

Positions are (x, y, z) as in the SWC file.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SWC_HEADER = "# id type x y z radius parent"


@dataclass
class Tree:
    """Nodes by id: position (x, y, z), radius, type and parent (-1 for the root)."""

    xyz: dict[int, np.ndarray]
    radius: dict[int, float]
    type: dict[int, int]
    parent: dict[int, int]

    @classmethod
    def read(cls, path) -> "Tree":
        rows = np.loadtxt(path, comments="#", ndmin=2)
        if rows.size == 0:
            raise ValueError(f"{path}: no nodes")
        ids = [int(i) for i in rows[:, 0]]
        return cls(xyz={i: r[2:5].astype(float) for i, r in zip(ids, rows)},
                   radius={i: float(r[5]) for i, r in zip(ids, rows)},
                   type={i: int(r[1]) for i, r in zip(ids, rows)},
                   parent={i: int(r[6]) for i, r in zip(ids, rows)})


def children_of(parent: dict[int, int], alive) -> dict[int, list[int]]:
    ch = defaultdict(list)
    for n in alive:
        p = parent[n]
        if p >= 0 and p in alive:
            ch[p].append(n)
    return ch


def branches(parent: dict[int, int], alive, root: int) -> dict[int, list[int]]:
    """Branches of the tree: last node id -> its nodes from the top down.

    The node it hangs from (a branch point or the root) is not included."""
    ch = children_of(parent, alive)
    out = {}
    for n in alive:
        if n == root or len(ch[n]) == 1:
            continue  # branches end at tips and branch points
        nodes = [n]
        while parent[nodes[-1]] != root and len(ch[parent[nodes[-1]]]) == 1:
            nodes.append(parent[nodes[-1]])
        out[n] = nodes[::-1]
    return out


def downstream(start: int, ch: dict[int, list[int]]) -> list[int]:
    """``start`` and every node below it."""
    out, stack = [], [start]
    while stack:
        n = stack.pop()
        out.append(n)
        stack.extend(ch[n])
    return out


def cable(nodes, xyz, parent, alive) -> float:
    """Length of the links from each of ``nodes`` up to its parent (if alive)."""
    return float(sum(np.linalg.norm(xyz[n] - xyz[parent[n]]) for n in nodes
                     if parent[n] >= 0 and parent[n] in alive))


def nearest_to_ray(points: np.ndarray, origin, direction, tol: float):
    """Index of the point closest to a line (a click's ray), or None if none is within
    ``tol``. Among points about equally close (within 1 px), the one nearest the viewer
    (smallest distance along the ray) wins, so a click picks the front branch."""
    if len(points) == 0:
        return None
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    rel = points - np.asarray(origin, float)
    along = rel @ d
    perp = np.linalg.norm(rel - np.outer(along, d), axis=1)
    best = perp.min()
    if best > tol:
        return None
    close = np.flatnonzero(perp <= best + 1.0)
    return int(close[np.argmin(along[close])])


@dataclass
class SwcEditor:
    tree: Tree
    guide: Tree | None = None
    alive: set[int] = field(default_factory=set)
    edits: list[dict] = field(default_factory=list)

    def __post_init__(self):
        roots = [n for n, p in self.tree.parent.items() if p < 0]
        if len(roots) != 1:
            raise ValueError(f"the SWC must have exactly one root, it has {len(roots)}")
        self.root = roots[0]
        if not self.alive:
            self.alive = set(self.tree.parent)
        self._next_id = max(self.tree.parent) + 1
        self.start = self.summary()

    # --- reading the current tree ---------------------------------------------------

    def children(self):
        return children_of(self.tree.parent, self.alive)

    def branches(self) -> dict[int, list[int]]:
        return branches(self.tree.parent, self.alive, self.root)

    def branch_of(self, node: int) -> int | None:
        """The branch (its last node id) that ``node`` lies on; None for the root."""
        if node == self.root or node not in self.alive:
            return None
        ch = self.children()
        n = node
        while len(ch[n]) == 1:
            n = ch[n][0]
        return n

    def preview_delete(self, branch: int) -> dict:
        """What deleting ``branch`` would remove: its nodes and all below it."""
        nodes = self.branches()[branch]
        gone = downstream(nodes[0], self.children())
        ch = self.children()
        return {"branch": branch, "nodes": gone, "branch_cable_px": cable(nodes, self.tree.xyz, self.tree.parent, self.alive),
                "cable_px": cable(gone, self.tree.xyz, self.tree.parent, self.alive),
                "tips": sum(1 for n in gone if not ch[n])}

    def summary(self) -> dict:
        ch = self.children()
        nodes = list(self.alive)
        return {"nodes": len(nodes),
                "tips": sum(1 for n in nodes if not ch[n] and n != self.root),
                # as navis counts them: the cell body (root) is not a branch point
                "branch_points": sum(1 for n in nodes if len(ch[n]) >= 2 and n != self.root),
                "cable_px": round(cable(nodes, self.tree.xyz, self.tree.parent, self.alive), 1),
                "edits": len(self.edits)}

    # --- edits ------------------------------------------------------------------

    def delete(self, branch: int) -> dict:
        """Remove ``branch`` and everything downstream of it. The root is never removed."""
        if branch not in self.branches():
            raise KeyError(f"{branch} is not the end of a branch")
        p = self.preview_delete(branch)
        self.alive.difference_update(p["nodes"])
        edit = {"action": "delete", "branch": branch, "nodes": p["nodes"],
                "cable_px": round(p["cable_px"], 1), "tips": p["tips"]}
        self.edits.append(edit)
        return edit

    def guide_branches(self) -> dict[int, list[int]]:
        if self.guide is None:
            return {}
        roots = [n for n, p in self.guide.parent.items() if p < 0 or p not in self.guide.parent]
        out = {}
        for r in roots:
            out.update(branches(self.guide.parent, set(self.guide.parent), r))
        return out

    def plan_add(self, guide_branch: int, overlap: float = 4.0, max_gap: float = 15.0) -> dict:
        """How a guide branch would be attached, without changing anything.

        The guide branch is turned so it starts at its end nearest the tree. Its points
        that lie on the tree already (within ``overlap`` px) are skipped; the rest is
        attached at the tree point nearest to where it leaves the tree. Refused if the
        branch adds nothing new or does not come within ``max_gap`` px of the tree."""
        g = self.guide
        pts = np.array([g.xyz[n] for n in self.guide_branches()[guide_branch]])
        alive = np.array(sorted(self.alive))
        tree_xyz = np.array([self.tree.xyz[n] for n in alive])
        from scipy.spatial import cKDTree

        kd = cKDTree(tree_xyz)
        dist, idx = kd.query(pts)
        if dist[-1] < dist[0]:  # start from the end nearest the tree
            pts, dist, idx = pts[::-1], dist[::-1], idx[::-1]
            gids = self.guide_branches()[guide_branch][::-1]
        else:
            gids = self.guide_branches()[guide_branch]
        new = np.flatnonzero(dist > overlap)
        if not len(new):
            return {"ok": False, "why": "it lies along the tree already"}
        k = int(new[0])
        if k == 0 and dist[0] > max_gap:
            return {"ok": False, "why": f"its nearest end is {dist[0]:.0f} px from the tree (limit {max_gap:g})"}
        anchor = int(alive[idx[max(k - 1, 0)]])
        take = gids[k:]
        seg = np.vstack([self.tree.xyz[anchor], pts[k:]])
        return {"ok": True, "guide_branch": guide_branch, "anchor": anchor, "guide_nodes": take,
                "cable_px": float(np.linalg.norm(np.diff(seg, axis=0), axis=1).sum()),
                "gap_px": float(np.linalg.norm(self.tree.xyz[anchor] - pts[k]))}

    def add_from_guide(self, guide_branch: int, **kw) -> dict:
        plan = self.plan_add(guide_branch, **kw)
        if not plan["ok"]:
            raise ValueError(f"cannot add this branch: {plan['why']}")
        prev, ids = plan["anchor"], []
        for gn in plan["guide_nodes"]:
            n = self._next_id
            self._next_id += 1
            self.tree.xyz[n] = self.guide.xyz[gn].copy()
            self.tree.radius[n] = self.guide.radius[gn]
            self.tree.type[n] = 3
            self.tree.parent[n] = prev
            self.alive.add(n)
            ids.append(n)
            prev = n
        edit = {"action": "add", "guide_branch": guide_branch, "anchor": plan["anchor"], "nodes": ids,
                "cable_px": round(plan["cable_px"], 1), "gap_px": round(plan["gap_px"], 1)}
        self.edits.append(edit)
        return edit

    def undo(self) -> dict | None:
        if not self.edits:
            return None
        edit = self.edits.pop()
        if edit["action"] == "delete":
            self.alive.update(edit["nodes"])
        else:
            for n in edit["nodes"]:
                self.alive.discard(n)
                for d in (self.tree.xyz, self.tree.radius, self.tree.type, self.tree.parent):
                    d.pop(n, None)
            self._next_id = max(self.tree.parent) + 1
        return edit

    # --- saving -----------------------------------------------------------------

    def rows(self) -> list[tuple]:
        """SWC rows (id, type, x, y, z, radius, parent), ids 1..N depth-first from the root."""
        ch = self.children()
        order, stack = [], [self.root]
        while stack:
            n = stack.pop()
            order.append(n)
            stack.extend(sorted(ch[n], reverse=True))
        new = {old: i + 1 for i, old in enumerate(order)}
        t = self.tree
        return [(new[n], 1 if n == self.root else (t.type[n] if t.type[n] != 1 else 3), *t.xyz[n].tolist(),
                 t.radius[n], new.get(t.parent[n], -1)) for n in order]

    def save(self, out: Path, source: Path | None = None, guide_path: Path | None = None) -> tuple[Path, Path]:
        out = Path(out)
        if source is not None and out.resolve() == Path(source).resolve():
            raise ValueError("refusing to overwrite the input SWC; choose another --out")
        rows = self.rows()
        lines = [f"# hand-checked with neuroimaging.cleanup from {Path(source).name if source else 'an SWC'}, "
                 f"{len(self.edits)} edits", SWC_HEADER]
        lines += [f"{i} {ty} {x:.3f} {y:.3f} {z:.3f} {r:.3f} {p}" for i, ty, x, y, z, r, p in rows]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + "\n")
        log = out.with_suffix(".json")
        log.write_text(json.dumps({
            "input": str(source) if source else None, "guide": str(guide_path) if guide_path else None,
            "output": str(out), "before": self.start, "after": self.summary(),
            "node_ids": "deleted nodes use the input file's ids; added nodes use new ids above them",
            "edits": [{k: v for k, v in e.items() if k != "nodes"} | {"n_nodes": len(e["nodes"])}
                      | ({"node_ids": e["nodes"]} if e["action"] == "delete" else {}) for e in self.edits],
        }, indent=1))
        return out, log
