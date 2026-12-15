"""First-look visualizations for a 3D (Z, Y, X) fluorescence image stack.

Run from the repo root:
    uv run python -m neuroimaging.viz data/preprocessed_stitched.tif
Figures are written to ``outputs/``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tifffile  # noqa: E402
from matplotlib.colors import hsv_to_rgb  # noqa: E402


def load_stack(path: str | Path) -> np.ndarray:
    """Load a TIFF stack as a (Z, Y, X) array."""
    stack = tifffile.imread(path)
    if stack.ndim != 3:
        raise ValueError(f"Expected a 3D (Z, Y, X) stack, got shape {stack.shape}")
    return stack


def contrast_limits(stack: np.ndarray, low: float = 0.5, high: float = 99.8) -> tuple[float, float]:
    """Percentile display range, computed on non-zero voxels only.

    Zeros here are padding from stitching (areas no tile covered), so including
    them would drag the low percentile to 0 and wash out the real background.
    """
    sample = stack[stack > 0]
    if sample.size > 5_000_000:  # subsample for speed; percentiles barely change
        sample = np.random.default_rng(0).choice(sample, 5_000_000, replace=False)
    lo, hi = np.percentile(sample, [low, high])
    return float(lo), float(hi)


def normalize(img: np.ndarray, lo: float, hi: float, gamma: float = 0.6) -> np.ndarray:
    """Map [lo, hi] to [0, 1] and apply a gamma (<1 lifts faint processes)."""
    out = np.clip((img.astype(np.float32) - lo) / (hi - lo), 0, 1)
    return out**gamma


def plot_orthogonal_mips(stack, lo, hi, out: Path, z_scale: float = 1.0) -> None:
    """Max-intensity projections along each axis, laid out as orthogonal views.

    ``z_scale`` is the Z step divided by the XY pixel size. The file carries no
    voxel size, so it defaults to 1 (cubic voxels) and the side views may look
    squashed or stretched until the true value is known.
    """
    xy = normalize(stack.max(axis=0), lo, hi)
    xz = normalize(stack.max(axis=1), lo, hi)  # (Z, X)
    yz = normalize(stack.max(axis=2), lo, hi).T  # (Y, Z)
    nz, ny, nx = stack.shape
    dz = nz * z_scale

    fig = plt.figure(figsize=(16, 16 * (ny + dz) / (nx + dz)), facecolor="black")
    W, H = nx + dz, ny + dz
    ax_xy = fig.add_axes([0, dz / H, nx / W, ny / H])
    ax_xz = fig.add_axes([0, 0, nx / W, dz / H])
    ax_yz = fig.add_axes([nx / W, dz / H, dz / W, ny / H])
    ax_xy.imshow(xy, cmap="gray", interpolation="nearest")
    ax_xz.imshow(xz, cmap="gray", aspect=z_scale, interpolation="nearest")
    ax_yz.imshow(yz, cmap="gray", aspect=1 / z_scale, interpolation="nearest")
    for ax, label in [(ax_xy, "XY (top view)"), (ax_xz, "XZ (front)"), (ax_yz, "YZ (side)")]:
        ax.set_axis_off()
        ax.text(8, 20, label, color="yellow", fontsize=11, va="top")
    fig.savefig(out, dpi=150, facecolor="black")
    plt.close(fig)


def plot_depth_coded_mip(stack, lo, hi, out: Path) -> None:
    """Top-view projection where colour encodes depth (which Z slice was brightest).

    This separates processes that overlap in the flat projection but sit at
    different depths, which a grey MIP hides.
    """
    zmax = stack.argmax(axis=0)
    brightness = normalize(stack.max(axis=0), lo, hi)
    hue = 0.75 * zmax / max(stack.shape[0] - 1, 1)  # blue/purple = top, red = bottom
    rgb = hsv_to_rgb(np.stack([hue, np.ones_like(hue), brightness], axis=-1))

    fig, ax = plt.subplots(figsize=(16, 16 * stack.shape[1] / stack.shape[2] + 0.8), facecolor="black")
    ax.imshow(rgb, interpolation="nearest")
    ax.set_axis_off()
    sm = plt.cm.ScalarMappable(cmap=matplotlib.colors.ListedColormap(
        hsv_to_rgb(np.stack([np.linspace(0, 0.75, 256), np.ones(256), np.ones(256)], -1))))
    sm.set_clim(0, stack.shape[0] - 1)
    cb = fig.colorbar(sm, ax=ax, orientation="horizontal", fraction=0.04, pad=0.02)
    cb.set_label("Z slice of brightest voxel", color="white")
    cb.ax.tick_params(colors="white")
    fig.savefig(out, dpi=150, facecolor="black", bbox_inches="tight")
    plt.close(fig)


def plot_montage(stack, lo, hi, out: Path, n: int = 16) -> None:
    """Grid of individual slices spread evenly through the stack."""
    idx = np.linspace(0, stack.shape[0] - 1, n).round().astype(int)
    cols = 4
    rows = int(np.ceil(n / cols))
    aspect = stack.shape[1] / stack.shape[2]
    fig, axes = plt.subplots(rows, cols, figsize=(20, 20 * aspect * rows / cols + 0.5), facecolor="black")
    for ax, z in zip(axes.flat, idx):
        ax.imshow(normalize(stack[z], lo, hi), cmap="gray", interpolation="nearest")
        ax.set_title(f"z = {z}", color="white", fontsize=10)
        ax.set_axis_off()
    for ax in axes.flat[len(idx):]:
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(out, dpi=110, facecolor="black")
    plt.close(fig)


def plot_diagnostics(stack, lo, hi, out: Path) -> None:
    """Intensity histogram, brightness by depth, and stitching coverage map."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))

    nonzero = stack[stack > 0]
    axes[0].hist(nonzero, bins=256, log=True, color="steelblue")
    axes[0].axvline(lo, color="k", ls="--", lw=1)
    axes[0].axvline(hi, color="k", ls="--", lw=1, label="display range")
    sat = (stack == np.iinfo(stack.dtype).max).mean() * 100
    axes[0].set_title(f"Intensity histogram (non-zero voxels)\n{sat:.2f}% of voxels saturated")
    axes[0].set_xlabel("pixel value")
    axes[0].legend()

    covered = stack > 0
    per_z_mean = np.array([s[c].mean() if c.any() else 0 for s, c in zip(stack, covered)])
    axes[1].plot(per_z_mean, label="mean of covered pixels")
    axes[1].plot(np.percentile(stack.reshape(stack.shape[0], -1), 99, axis=1), label="99th percentile")
    axes[1].set_xlabel("Z slice")
    axes[1].set_ylabel("pixel value")
    axes[1].set_title("Brightness by depth")
    axes[1].legend()

    im = axes[2].imshow(covered.sum(axis=0), cmap="viridis", interpolation="nearest")
    axes[2].set_title("Coverage: number of Z slices with data\n(reveals stitched tile layout)")
    axes[2].set_axis_off()
    fig.colorbar(im, ax=axes[2], fraction=0.025)

    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tif", type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--z-scale", type=float, default=1.0,
                        help="Z step / XY pixel size, for correct side-view proportions")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    stack = load_stack(args.tif)
    lo, hi = contrast_limits(stack)
    print(f"stack {stack.shape} {stack.dtype}; display range {lo:.0f}-{hi:.0f}")

    plot_orthogonal_mips(stack, lo, hi, args.out / "01_orthogonal_mips.png", z_scale=args.z_scale)
    plot_depth_coded_mip(stack, lo, hi, args.out / "02_depth_coded_mip.png")
    plot_montage(stack, lo, hi, args.out / "03_slice_montage.png")
    plot_diagnostics(stack, lo, hi, args.out / "04_diagnostics.png")
    print(f"wrote figures to {args.out.resolve()}")


if __name__ == "__main__":
    main()
