"""
make_cluster_preview.py — Render a PNG preview of CPR, DOP, and the
ice-candidate mask around a specific cluster's pixel location, so you
can visually inspect the shape/extent of a candidate region instead of
just reading summary numbers.

Usage:
  python make_cluster_preview.py --cpr-dop-dir <window_N dir> --lines L --samples S \
      --center-row R --center-col C --pad 300 --out preview.png
"""
import argparse
import numpy as np

def load_envi(path_no_ext, lines, samples):
    return np.fromfile(path_no_ext + '.bin', dtype='<f4').reshape(lines, samples)

def run(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cpr = load_envi(args.cpr_dop_dir + '/cpr', args.lines, args.samples)
    dop = load_envi(args.cpr_dop_dir + '/dop', args.lines, args.samples)

    r0 = max(0, args.center_row - args.pad)
    r1 = min(args.lines, args.center_row + args.pad)
    c0 = max(0, args.center_col - args.pad)
    c1 = min(args.samples, args.center_col + args.pad)

    cpr_crop = cpr[r0:r1, c0:c1]
    dop_crop = dop[r0:r1, c0:c1]
    mask_crop = (cpr_crop > args.cpr_thresh) & (dop_crop < args.dop_thresh)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    im0 = axes[0].imshow(np.clip(cpr_crop, 0, 2), cmap='viridis')
    axes[0].set_title(f'CPR (clipped 0-2)')
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(np.clip(dop_crop, 0, 1), cmap='magma')
    axes[1].set_title(f'DOP')
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    axes[2].imshow(mask_crop, cmap='gray')
    axes[2].set_title(f'Ice candidate mask (CPR>{args.cpr_thresh}, DOP<{args.dop_thresh})')

    for ax in axes:
        ax.set_xlabel('col (samples)')
        ax.set_ylabel('row (lines)')

    plt.tight_layout()
    plt.savefig(args.out, dpi=120)
    print(f"[+] Saved preview to {args.out}")
    print(f"    Crop region: rows {r0}-{r1}, cols {c0}-{c1}")
    print(f"    Flagged pixels in crop: {mask_crop.sum()} / {mask_crop.size}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cpr-dop-dir', required=True)
    parser.add_argument('--lines', type=int, required=True)
    parser.add_argument('--samples', type=int, required=True)
    parser.add_argument('--center-row', type=int, required=True)
    parser.add_argument('--center-col', type=int, required=True)
    parser.add_argument('--pad', type=int, default=300, help='pixels of context around center')
    parser.add_argument('--cpr-thresh', type=float, default=1.0)
    parser.add_argument('--dop-thresh', type=float, default=0.13)
    parser.add_argument('--out', default='cluster_preview.png')
    args = parser.parse_args()
    run(args)