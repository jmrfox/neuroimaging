"""Lower-resolution copies of an SWC tree, for cable models.

The fitted trees have a point about every pixel, far more compartments than a cable
model needs. This keeps the tree's shape and topology and thins the points out:

  - the root (cell body), every branch point and every tip stay where they are, with
    their radii, and so does each point where the point type changes (say dendrite to
    axon, not counting the root's own type);
  - each *section* (the unbranched stretch between two of those) is resampled at even
    steps along its length, no step longer than the target spacing: a section of
    length L gets ceil(L / spacing) steps, so one shorter than the spacing keeps just
    its two end points;
  - a new point's position is on the original path (interpolated along its length) and
    its radius is the length-weighted mean of the original radius over the stretch it
    stands for (half a step either side). That keeps the integral of the radius along
    the section, which sets the membrane area, and smooths single-point noise.

Resampling replaces each stretch of path by straight chords, so a wiggly path gets
shorter (and so does its area); ``summary`` and the report give length, area, volume and
how far the new path strays from the old (``max_deviation``) for every copy.

Two ways to set the spacing:
  --spacing PX       a fixed step in the file's units (XY pixels here);
  --d-lambda F       NEURON's d_lambda rule: each section's step is F times its AC length
                     constant at --freq Hz (from its mean diameter, Ra, Cm). That needs
                     physical units: --um-per-px is required, and it assumes the file's
                     coordinates are isotropic (Z already scaled to XY pixels).

Usage:
  python -m neuroimaging.simplify outputs/<stem>/neuron_radii.swc --spacing 5 10 20 \
      --out-dir outputs/<stem>/simplified
      -> neuron_radii_5px.swc, _10px.swc, _20px.swc and neuron_radii_simplified.json
  python -m neuroimaging.simplify in.swc --spacing 5 --out in_5px.swc   (+ in_5px.json)
  python -m neuroimaging.simplify in.swc --d-lambda 0.1 --um-per-px 0.4 [--freq 100 --ra 100 --cm 1]
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SWC_HEADER = "# id type x y z radius parent"


@dataclass
class Morphology:
    """An SWC tree as arrays. ``parent`` holds row indices (-1 for the root), not ids."""

    ids: np.ndarray
    type: np.ndarray
    xyz: np.ndarray
    radius: np.ndarray
    parent: np.ndarray

    def __len__(self) -> int:
        return len(self.ids)

    def __post_init__(self):
        roots = np.flatnonzero(self.parent < 0)
        if len(roots) != 1:
            raise ValueError(f"the SWC must have exactly one root, it has {len(roots)}")
        self.root = int(roots[0])
        self.children: list[list[int]] = [[] for _ in range(len(self))]
        for i, p in enumerate(self.parent):
            if p >= 0:
                self.children[p].append(i)
        # every point must hang from the root (no loops)
        seen, stack = 0, [self.root]
        while stack:
            seen += 1
            stack.extend(self.children[stack.pop()])
        if seen != len(self):
            raise ValueError("the SWC is not one connected tree (a loop or a piece not under the root)")

    @classmethod
    def read(cls, path) -> "Morphology":
        rows = np.loadtxt(path, comments="#", ndmin=2)
        if rows.size == 0:
            raise ValueError(f"{path}: no points")
        ids = rows[:, 0].astype(int)
        index = {int(i): k for k, i in enumerate(ids)}
        if len(index) != len(ids):
            raise ValueError(f"{path}: repeated point ids")
        pid = rows[:, 6].astype(int)
        missing = sorted({int(p) for p in pid if p >= 0 and p not in index})
        if missing:
            raise ValueError(f"{path}: parent ids not in the file: {missing[:5]}")
        parent = np.array([index[int(p)] if p >= 0 else -1 for p in pid])
        return cls(ids=ids, type=rows[:, 1].astype(int), xyz=rows[:, 2:5].astype(float),
                   radius=rows[:, 5].astype(float), parent=parent)

    def write(self, path, comment: str = "") -> Path:
        lines = [f"# {line}" for line in comment.splitlines()] if comment else []
        lines.append(SWC_HEADER)
        for i in range(len(self)):
            x, y, z = self.xyz[i]
            p = self.parent[i]
            lines.append(f"{self.ids[i]} {self.type[i]} {x:.3f} {y:.3f} {z:.3f} {self.radius[i]:.3f} "
                         f"{self.ids[p] if p >= 0 else -1}")
        Path(path).write_text("\n".join(lines) + "\n")
        return Path(path)

    def is_key(self, i: int) -> bool:
        """Kept by every resampling: root, branch points, tips, and type changes."""
        if i == self.root or len(self.children[i]) != 1:
            return True
        p = self.parent[i]
        c = self.children[i][0]
        return (p != self.root and self.type[i] != self.type[p]) or self.type[c] != self.type[i]

    def key_points(self) -> list[int]:
        return [i for i in range(len(self)) if self.is_key(i)]

    def sections(self) -> list[np.ndarray]:
        """Unbranched stretches as row indices, from a key point down to the next one
        (both included); in depth-first order, so a section's start is always the end
        of an earlier one (or the root)."""
        out, stack = [], [self.root]
        while stack:
            k = stack.pop()
            mine = []
            for c in sorted(self.children[k], key=lambda j: self.ids[j]):
                path = [k, c]
                while not self.is_key(path[-1]):
                    path.append(self.children[path[-1]][0])
                mine.append(np.array(path))
            out += mine
            stack.extend(int(s[-1]) for s in reversed(mine))  # the lowest id is popped first
        return out


# --- resampling ---------------------------------------------------------------------


@dataclass
class DLambda:
    """NEURON's d_lambda rule: step = fraction x the AC length constant at ``freq_hz``.
    ``um_per_px`` converts the file's units (assumed isotropic) to micrometres."""

    fraction: float = 0.1
    um_per_px: float = 1.0
    freq_hz: float = 100.0
    ra_ohm_cm: float = 100.0
    cm_uf_cm2: float = 1.0


def lambda_f_um(diam_um: float, freq_hz: float, ra_ohm_cm: float, cm_uf_cm2: float) -> float:
    """AC length constant (um) of a cylinder of diameter ``diam_um``, as in NEURON's
    ``lambda_f``: 1e5 * sqrt(d / (4 pi f Ra Cm))."""
    return 1e5 * math.sqrt(diam_um / (4 * math.pi * freq_hz * ra_ohm_cm * cm_uf_cm2))


def _arc(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return seg, np.concatenate([[0.0], np.cumsum(seg)])


def _radius_integral(s: np.ndarray, r: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Integral of the piecewise-linear radius r(s) from 0 to each of ``at``."""
    seg = np.diff(s)
    cum = np.concatenate([[0.0], np.cumsum(seg * (r[:-1] + r[1:]) / 2)])
    at = np.clip(at, 0.0, s[-1])
    j = np.clip(np.searchsorted(s, at, side="right") - 1, 0, len(seg) - 1)
    t = np.divide(at - s[j], seg[j], out=np.zeros_like(at), where=seg[j] > 0)
    return cum[j] + seg[j] * (r[j] * t + (r[j + 1] - r[j]) * t**2 / 2)


def resample_section(xyz: np.ndarray, radius: np.ndarray, types: np.ndarray, step: float):
    """New interior points of one section (end points excluded): positions, radii, types."""
    seg, s = _arc(xyz)
    length = s[-1]
    n = max(1, math.ceil(length / step - 1e-9)) if length > 0 else 1
    if n == 1:
        return np.empty((0, 3)), np.empty(0), np.empty(0, int)
    h = length / n
    at = h * np.arange(1, n)
    pos = np.column_stack([np.interp(at, s, xyz[:, d]) for d in range(3)])
    rad = (_radius_integral(s, radius, at + h / 2) - _radius_integral(s, radius, at - h / 2)) / h
    nearest = np.clip(np.searchsorted(s, at), 0, len(s) - 1)
    return pos, rad, types[nearest]


def section_step(m: Morphology, sec: np.ndarray, spacing: float | None, d_lambda: DLambda | None) -> float:
    if d_lambda is None:
        return float(spacing)
    seg, s = _arc(m.xyz[sec])
    r = m.radius[sec]
    mean_r = float(np.sum(seg * (r[:-1] + r[1:]) / 2) / s[-1]) if s[-1] > 0 else float(r.mean())
    lam = lambda_f_um(2 * mean_r * d_lambda.um_per_px, d_lambda.freq_hz, d_lambda.ra_ohm_cm, d_lambda.cm_uf_cm2)
    return d_lambda.fraction * lam / d_lambda.um_per_px


def resample(m: Morphology, spacing: float | None = None, d_lambda: DLambda | None = None) -> Morphology:
    """A coarser copy of ``m``: key points kept, each section resampled (see module doc).
    Points are numbered 1..N depth-first, parents before children."""
    if (spacing is None) == (d_lambda is None):
        raise ValueError("give exactly one of spacing and d_lambda")
    if spacing is not None and not spacing > 0:
        raise ValueError(f"spacing must be positive, got {spacing}")
    if d_lambda is not None and not (d_lambda.fraction > 0 and d_lambda.um_per_px > 0):
        raise ValueError("d_lambda fraction and um_per_px must be positive")
    xyz, rad, typ, par = [m.xyz[m.root]], [m.radius[m.root]], [m.type[m.root]], [-1]
    new_index = {m.root: 0}
    for sec in m.sections():
        pos, r, t = resample_section(m.xyz[sec], m.radius[sec], m.type[sec], section_step(m, sec, spacing, d_lambda))
        last = new_index[sec[0]]
        for k in range(len(pos)):
            xyz.append(pos[k]), rad.append(r[k]), typ.append(t[k]), par.append(last)
            last = len(xyz) - 1
        end = sec[-1]
        xyz.append(m.xyz[end]), rad.append(m.radius[end]), typ.append(m.type[end]), par.append(last)
        new_index[end] = len(xyz) - 1
    return Morphology(ids=np.arange(1, len(xyz) + 1), type=np.array(typ, int), xyz=np.array(xyz, float),
                      radius=np.array(rad, float), parent=np.array(par, int))


# --- measuring ----------------------------------------------------------------------


def _dist_to_polyline(points: np.ndarray, line: np.ndarray) -> np.ndarray:
    if len(line) == 1:
        return np.linalg.norm(points - line[0], axis=1)
    a, b = line[:-1], line[1:]
    ab = b - a
    ll = np.einsum("ij,ij->i", ab, ab)
    rel = points[:, None, :] - a[None, :, :]
    t = np.clip(np.divide(np.einsum("pij,ij->pi", rel, ab), ll, out=np.zeros(rel.shape[:2]), where=ll > 0), 0, 1)
    closest = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(points[:, None, :] - closest, axis=2).min(axis=1)


def deviations(original: Morphology, simple: Morphology) -> np.ndarray:
    """Distance (file units) from each original point to the simplified path of its own
    section. ``simple`` must come from ``resample(original)`` (also after a round trip
    through a file): both list their sections in the same order, with the same ends."""
    a_secs, b_secs = original.sections(), simple.sections()
    if len(a_secs) != len(b_secs):
        raise ValueError("the trees do not have the same sections")
    out = [np.zeros(1)]
    for a, b in zip(a_secs, b_secs):
        if not (np.allclose(original.xyz[a[[0, -1]]], simple.xyz[b[[0, -1]]], atol=1e-3)):
            raise ValueError("the trees do not have the same sections")
        out.append(_dist_to_polyline(original.xyz[a], simple.xyz[b]))
    return np.concatenate(out)


def max_deviation(original: Morphology, simple: Morphology) -> float:
    return float(deviations(original, simple).max())


def summary(m: Morphology) -> dict:
    """Points, sections, branch points (not counting the root), tips, stems from the root,
    total length, and the dendrites' membrane area and volume as truncated cones (as
    ``neuroimaging.radii`` reports them: links inside the cell body's sphere left out,
    the cell body itself not counted, since resampling never changes it)."""
    from neuroimaging.radii import area_volume
    from neuroimaging.swc_edit import Tree

    nch = np.array([len(c) for c in m.children])
    nonroot = np.arange(len(m)) != m.root
    links = m.parent >= 0
    length = float(np.linalg.norm(m.xyz[links] - m.xyz[m.parent[links]], axis=1).sum())
    tree = Tree(xyz={i: m.xyz[i] for i in range(len(m))}, radius={i: float(m.radius[i]) for i in range(len(m))},
                type={i: int(m.type[i]) for i in range(len(m))}, parent={i: int(m.parent[i]) for i in range(len(m))})
    area, vol = area_volume(tree, tree.radius, set(range(len(m))), m.root, soma=False)
    return {"points": int(len(m)), "sections": int(len(m.sections())),
            "branch_points": int(((nch >= 2) & nonroot).sum()), "tips": int(((nch == 0) & nonroot).sum()),
            "stems": int(nch[m.root]), "total_length_px": round(length, 2),
            "area_px2": round(area, 1), "volume_px3": round(vol, 1)}


def compare(original: Morphology, simple: Morphology, base: dict | None = None) -> dict:
    """``summary(simple)`` plus % change from the original and the path deviation."""
    a = base or summary(original)
    b = summary(simple)
    dev = deviations(original, simple)
    pct = lambda k: round(100 * (b[k] - a[k]) / a[k], 2) if a[k] else 0.0  # noqa: E731
    b["change_pct"] = {k: pct(k) for k in ("points", "total_length_px", "area_px2", "volume_px3")}
    b["max_deviation_px"] = round(float(dev.max()), 2)
    b["mean_deviation_px"] = round(float(dev.mean()), 3)
    return b


# --- command line -------------------------------------------------------------------


def _level_name(stem: str, spacing: float | None, dl: DLambda | None) -> str:
    return f"{stem}_{spacing:g}px.swc" if dl is None else f"{stem}_dlambda{dl.fraction:g}.swc"


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(prog="python -m neuroimaging.simplify", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("swc", type=Path)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--spacing", type=float, nargs="+", metavar="PX",
                      help="target step along each section, in the file's units (XY px); several for several copies")
    mode.add_argument("--d-lambda", type=float, nargs="+", metavar="F",
                      help="step = F x the AC length constant (NEURON's d_lambda, e.g. 0.1); needs --um-per-px")
    ap.add_argument("--um-per-px", type=float, help="micrometres per file unit (for --d-lambda; coordinates isotropic)")
    ap.add_argument("--freq", type=float, default=100.0, help="frequency for the length constant, Hz (default 100)")
    ap.add_argument("--ra", type=float, default=100.0, help="axial resistivity, ohm cm (default 100)")
    ap.add_argument("--cm", type=float, default=1.0, help="membrane capacitance, uF/cm2 (default 1)")
    ap.add_argument("--out", type=Path, help="output SWC (one level only); report next to it as .json")
    ap.add_argument("--out-dir", type=Path, help="folder for the copies (default: next to the input)")
    args = ap.parse_args(argv)

    levels = [(s, None) for s in args.spacing] if args.spacing else []
    if args.d_lambda:
        if args.um_per_px is None:
            ap.error("--d-lambda needs --um-per-px (the voxel size): the length constant is in micrometres")
        levels = [(None, DLambda(f, args.um_per_px, args.freq, args.ra, args.cm)) for f in args.d_lambda]
    if args.out and len(levels) != 1:
        ap.error("--out takes one level; use --out-dir for several")

    m = Morphology.read(args.swc)
    base = summary(m)
    out_dir = args.out.parent if args.out else (args.out_dir or args.swc.parent)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"input": str(args.swc), "original": base,
              "method": "root, branch points, tips and type changes kept; each unbranched section resampled at even "
                        "steps no longer than the spacing; new radii = length-weighted mean of the original radius "
                        "over half a step either side; area and volume of the dendrites (cell body left out)",
              "levels": []}
    for spacing, dl in levels:
        out = args.out or out_dir / _level_name(args.swc.stem, spacing, dl)
        simple = resample(m, spacing=spacing, d_lambda=dl)
        how = (f"steps of at most {spacing:g} px" if dl is None else
               f"steps of {dl.fraction:g} x the AC length constant at {dl.freq_hz:g} Hz "
               f"(Ra {dl.ra_ohm_cm:g} ohm cm, Cm {dl.cm_uf_cm2:g} uF/cm2, {dl.um_per_px:g} um per px)")
        simple.write(out, comment=f"{args.swc.name} resampled by neuroimaging.simplify: {how} along each unbranched "
                                  "section; root, branch points and tips kept; radii = length-weighted mean over each "
                                  "point's stretch; coordinates as the input")
        level = {"file": out.name, "spacing_px": spacing,
                 **({} if dl is None else {"d_lambda": dl.__dict__}), **compare(m, simple, base)}
        report["levels"].append(level)
        c = level["change_pct"]
        print(f"{out.name}: {level['points']:,} points ({c['points']:+.0f}%), length {c['total_length_px']:+.1f}%, "
              f"area {c['area_px2']:+.1f}%, volume {c['volume_px3']:+.1f}%, max deviation {level['max_deviation_px']} px")
        if level["points"] > base["points"]:
            print("  note: more points than the input: its points are already further apart than this spacing")
    rpath = args.out.with_suffix(".json") if args.out else out_dir / f"{args.swc.stem}_simplified.json"
    rpath.write_text(json.dumps(report, indent=1))
    print(f"wrote {rpath}")
    return report


if __name__ == "__main__":
    main()
