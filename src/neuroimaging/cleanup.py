"""Clean up a traced neuron (SWC) by hand in napari: delete wrong branches, add missed ones.

Needs the optional ``viz3d`` extra. Run from the repo root:
    uv run --extra viz3d python -m neuroimaging.cleanup data/preprocessed_stitched.tif outputs/neuron.swc \\
        --guide outputs/pytube.swc [--mask outputs/mask.tif] [--out outputs/neuron_cleaned.swc]

The tree is drawn in yellow over the image, the guide tracing (optional) in thin cyan.
A *branch* is an unbranched stretch of the tree, from one branch point (or the cell
body) to the next branch point or tip.

    click            select the tree branch under the mouse. It turns red, with everything
                     beyond it (further from the cell body), and the panel says how much
                     a delete would remove
    shift + click    select a guide branch (green), with the link it would get to the tree
    D or Delete      delete the selected tree branch and everything beyond it
    A                add the selected guide branch to the tree (orange), attached at the
                     tree point nearest to where it leaves the tree. Only a branch that
                     comes within ``--max-gap`` px (default 15) of the tree can be added;
                     to follow a long missed branch, add its pieces one by one outward
    U or Ctrl+Z      undo the last edit (any number of times)
    S                save the corrected tree and a log of the edits
    Escape           clear the selection
If the keys stop working, click the "tree" layer in the layer list: the selected layer's
own keys come first in napari. Drag to rotate and scroll to zoom as usual; a click that moves is a rotation, not a pick.
The panel on the right shows the same keys as buttons, and the tree's tips, branch
points, total length and number of edits, updated after every edit.

Saving writes ``--out`` (default: the input's folder, ``neuron_cleaned.swc``), a valid SWC
rooted at the cell body with ids 1..N and parents before children, plus a JSON log of
the edits beside it. The input file is never overwritten. The cell body (root) cannot be
deleted.

``--z-scale`` must be the one the SWC was traced with (``neuroimaging.trace``, default 1).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from neuroimaging.swc_edit import SwcEditor, Tree, nearest_to_ray
from neuroimaging.viz import load_stack

TREE, ADDED, SELECTED, GUIDE, GUIDE_SELECTED = "yellow", "orange", "red", "cyan", "lime"
KEYS = ("click: select a branch    shift+click: select a guide branch\n"
        "D / Delete: delete branch and all beyond it    A: add guide branch\n"
        "U / Ctrl+Z: undo    S: save    Esc: clear selection")


def _links(nodes, parent, xyz, alive=None) -> np.ndarray:
    """(n, 2, 3) napari vectors (start, direction) in (z, y, x), one per node-to-parent link."""
    out = []
    for n in nodes:
        p = parent.get(n, -1)
        if p < 0 or (alive is not None and p not in alive):
            continue
        a, b = xyz[p][::-1], xyz[n][::-1]
        out.append((a, b - a))
    return np.array(out, float).reshape(-1, 2, 3)


class CleanupApp:
    """The napari side: layers, clicks, keys and the panel. All edits go through ``SwcEditor``."""

    def __init__(self, viewer, editor: SwcEditor, out: Path, source: Path, guide_path: Path | None = None,
                 pick_tol: float = 6.0, max_gap: float = 15.0):
        self.max_gap = max_gap
        self.viewer, self.ed, self.out, self.source, self.guide_path = viewer, editor, out, source, guide_path
        self.pick_tol = pick_tol
        self.sel: int | None = None  # selected tree branch (its last node id)
        self.gsel: int | None = None  # selected guide branch
        self.saved_at_edits: int | None = None
        self.original = set(editor.tree.parent)
        empty = np.zeros((0, 2, 3))
        if editor.guide is not None:
            g = editor.guide
            self.guide_layer = viewer.add_vectors(_links(g.parent, g.parent, g.xyz), name="guide", edge_color=GUIDE,
                                                  edge_width=1.5, opacity=0.7, vector_style="line")
            self.gsel_layer = viewer.add_vectors(empty, name="guide selected", edge_color=GUIDE_SELECTED,
                                                 edge_width=5, vector_style="line")
        self.tree_layer = viewer.add_vectors(empty, name="tree", edge_color=TREE, edge_width=3, vector_style="line")
        self.added_layer = viewer.add_vectors(empty, name="added", edge_color=ADDED, edge_width=3, vector_style="line")
        self.sel_layer = viewer.add_vectors(empty, name="selected", edge_color=SELECTED, edge_width=6,
                                            vector_style="line")
        viewer.mouse_drag_callbacks.append(self._on_click)
        for keys, fn in ((("d", "Delete", "Backspace"), self.delete), (("a",), self.add),
                         (("u", "Control-z"), self.undo), (("s",), self.save), (("Escape",), self.clear)):
            for k in keys:
                viewer.bind_key(k, lambda _v, fn=fn: fn(), overwrite=True)
        viewer.text_overlay.visible = True
        viewer.text_overlay.color = "white"
        viewer.text_overlay.font_size = 11
        # the active layer's own keys win over the window's: start on the tree layer
        # (the mask layer, if switched on and selected, takes Ctrl+Z for its own undo)
        viewer.layers.selection.active = self.tree_layer
        self.panel = None
        self._make_panel()
        self.redraw("Click a branch to select it. " + KEYS.splitlines()[0])

    # --- drawing -------------------------------------------------------------------

    def _make_panel(self):
        try:
            from qtpy.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget
        except Exception:  # no Qt (headless model): keyboard and text overlay only
            return
        if not hasattr(self.viewer, "window"):
            return
        w = QWidget()
        lay = QVBoxLayout(w)
        self.panel = QLabel()
        self.panel.setWordWrap(True)
        lay.addWidget(self.panel)
        for text, fn in (("Delete branch and all beyond it (D)", self.delete), ("Add guide branch (A)", self.add),
                         ("Undo (U)", self.undo), ("Save (S)", self.save), ("Clear selection (Esc)", self.clear)):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, fn=fn: fn())
            lay.addWidget(b)
        help_ = QLabel("Keys\n" + KEYS.replace("    ", "\n"))
        help_.setWordWrap(True)
        lay.addWidget(help_)
        lay.addStretch()
        self.viewer.window.add_dock_widget(w, name="SWC clean-up", area="right")

    def redraw(self, message: str = ""):
        ed, t = self.ed, self.ed.tree
        alive = ed.alive
        orig = [n for n in alive if n in self.original]
        new = [n for n in alive if n not in self.original]
        self.tree_layer.data = _links(orig, t.parent, t.xyz, alive)
        self.added_layer.data = _links(new, t.parent, t.xyz, alive)
        if self.sel is not None and self.sel not in ed.branches():
            self.sel = None
        info = ""
        if self.sel is not None:
            p = ed.preview_delete(self.sel)
            self.sel_layer.data = _links(p["nodes"], t.parent, t.xyz, alive)
            info = (f"Selected (red): a branch of {p['branch_cable_px']:.0f} px. Deleting it removes "
                    f"{p['cable_px']:.0f} px in all, with {p['tips']} tip(s). Press D to delete.")
        else:
            self.sel_layer.data = np.zeros((0, 2, 3))
        if ed.guide is not None:
            if self.gsel is not None:
                g = ed.guide
                nodes = ed.guide_branches()[self.gsel]
                vec = _links(nodes, g.parent, g.xyz, set(nodes))
                plan = ed.plan_add(self.gsel, max_gap=self.max_gap)
                if plan["ok"]:
                    a, b = t.xyz[plan["anchor"]][::-1], g.xyz[plan["guide_nodes"][0]][::-1]
                    vec = np.concatenate([vec, [[a, b - a]]])
                    info += (f"\nGuide branch (green): adds {plan['cable_px']:.0f} px, joined to the tree across "
                             f"{plan['gap_px']:.0f} px. Press A to add.")
                else:
                    info += f"\nGuide branch (green): cannot be added, {plan['why']}."
                self.gsel_layer.data = vec
            else:
                self.gsel_layer.data = np.zeros((0, 2, 3))
        s = ed.summary()
        unsaved = s["edits"] and self.saved_at_edits != len(ed.edits)
        status = (f"Tips {s['tips']} (start {ed.start['tips']}), branch points {s['branch_points']} "
                  f"(start {ed.start['branch_points']}), total length {s['cable_px']:,.0f} px "
                  f"(start {ed.start['cable_px']:,.0f}), edits {s['edits']}"
                  + ("  - not saved" if unsaved else ""))
        lines = [m for m in (message, info, status) if m]
        self.viewer.text_overlay.text = "\n".join(lines)
        if self.panel is not None:
            self.panel.setText("\n\n".join(lines))

    # --- actions ---------------------------------------------------------------------

    def pick(self, position, view_direction, guide: bool = False):
        """Select the branch nearest to the click's ray (``position`` and ``view_direction``
        in world (z, y, x)). Returns the selected branch id or None."""
        ed = self.ed
        if guide:
            if ed.guide is None:
                return None
            ids = list(ed.guide.parent)
            pts = np.array([ed.guide.xyz[n][::-1] for n in ids])
        else:
            ids = [n for n in ed.alive if n != ed.root]
            pts = np.array([ed.tree.xyz[n][::-1] for n in ids]).reshape(-1, 3)
        k = nearest_to_ray(pts, position, view_direction, self.pick_tol)
        if k is None:
            self.redraw("Nothing within reach of the click; zoom in or click closer to a line.")
            return None
        if guide:
            gb = ed.guide_branches()
            n = ids[k]
            ch = {}
            for c, p in ed.guide.parent.items():
                ch.setdefault(p, []).append(c)
            while len(ch.get(n, [])) == 1 and n not in gb:
                n = ch[n][0]
            self.gsel = n if n in gb else None
            self.redraw()
            return self.gsel
        self.sel = ed.branch_of(ids[k])
        self.redraw()
        return self.sel

    def delete(self):
        if self.sel is None:
            return self.redraw("Select a branch first (click it).")
        e = self.ed.delete(self.sel)
        self.sel = None
        self.redraw(f"Deleted {e['cable_px']:.0f} px ({e['tips']} tip(s)). U undoes.")

    def add(self):
        if self.gsel is None:
            return self.redraw("Select a guide branch first (shift + click a cyan line).")
        plan = self.ed.plan_add(self.gsel, max_gap=self.max_gap)
        if not plan["ok"]:
            return self.redraw(f"Cannot add it: {plan['why']}.")
        e = self.ed.add_from_guide(self.gsel, max_gap=self.max_gap)
        self.gsel = None
        self.redraw(f"Added {e['cable_px']:.0f} px from the guide. U undoes.")

    def undo(self):
        e = self.ed.undo()
        if e is None:
            return self.redraw("Nothing to undo.")
        what = "deletion" if e["action"] == "delete" else "addition"
        self.redraw(f"Undid the {what} of {e['cable_px']:.0f} px.")

    def save(self):
        try:
            out, log = self.ed.save(self.out, source=self.source, guide_path=self.guide_path)
        except ValueError as err:
            return self.redraw(str(err))
        self.saved_at_edits = len(self.ed.edits)
        self.redraw(f"Saved {out.name} and {log.name} in {out.parent}.")
        print(f"saved {out} and {log}")

    def clear(self):
        self.sel = self.gsel = None
        self.redraw()

    def _on_click(self, viewer, event):
        if event.button != 1:
            return
        moved = False
        yield
        while event.type == "mouse_move":
            moved = True
            yield
        if moved:
            return
        direction = event.view_direction
        if direction is None or viewer.dims.ndisplay == 2:
            direction = np.zeros(len(event.position))
            for d in range(len(direction)):
                if d not in viewer.dims.displayed:
                    direction[d] = 1.0
        self.pick(np.asarray(event.position, float)[-3:], np.asarray(direction, float)[-3:],
                  guide="Shift" in event.modifiers)


def open_cleanup(stack: np.ndarray, swc: Path, guide: Path | None = None, mask: np.ndarray | None = None,
                 z_scale: float = 1.0, downsample: int = 1, out: Path | None = None, show: bool = True,
                 pick_tol: float = 6.0, max_gap: float = 15.0):
    """Open the clean-up window; return (viewer, app)."""
    import napari

    from neuroimaging.viz3d import add_mask, add_stack

    editor = SwcEditor(Tree.read(swc), guide=Tree.read(guide) if guide else None)
    viewer = napari.Viewer(title=f"neuroimaging cleanup: {Path(swc).name}", ndisplay=3, show=show)
    add_stack(viewer, stack, z_scale=z_scale, downsample=downsample)
    if mask is not None:
        add_mask(viewer, mask, z_scale=z_scale, downsample=downsample).visible = False
    out = Path(out) if out else Path(swc).with_name("neuron_cleaned.swc")
    app = CleanupApp(viewer, editor, out, Path(swc), guide, pick_tol, max_gap)
    viewer.reset_view()
    return viewer, app


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tif", type=Path, help="image stack (Z, Y, X)")
    parser.add_argument("swc", type=Path, help="tree to clean up, e.g. outputs/neuron.swc")
    parser.add_argument("--guide", type=Path, help="second tracing to take missed branches from, e.g. outputs/pytube.swc")
    parser.add_argument("--mask", type=Path, help="neuron mask TIFF, as a hidden layer to switch on")
    parser.add_argument("--out", type=Path, help="where to save (default: neuron_cleaned.swc beside the input)")
    parser.add_argument("--z-scale", type=float, default=1.0, help="the Z scale the SWC was traced with")
    parser.add_argument("--downsample", type=int, default=1, help="keep every Nth image pixel in X and Y")
    parser.add_argument("--pick-tol", type=float, default=6.0, help="how close a click must be to a line (px)")
    parser.add_argument("--max-gap", type=float, default=15.0,
                        help="a guide branch can be added only if it comes this close to the tree (px, default 15)")
    args = parser.parse_args(argv)
    out = args.out or args.swc.with_name("neuron_cleaned.swc")
    if out.resolve() == args.swc.resolve():
        parser.error("--out must differ from the input SWC; the input is never overwritten")

    import napari

    stack = load_stack(args.tif)
    mask = load_stack(args.mask).astype(bool) if args.mask else None
    viewer, app = open_cleanup(stack, args.swc, args.guide, mask, args.z_scale, args.downsample, out,
                               pick_tol=args.pick_tol, max_gap=args.max_gap)
    s = app.ed.summary()
    print(f"{args.swc}: {s['tips']} tips, {s['branch_points']} branch points, {s['cable_px']:,.0f} px; "
          f"saving to {out}")
    napari.run()


if __name__ == "__main__":
    main()
