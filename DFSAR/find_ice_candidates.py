"""
find_ice_candidates.py — Apply PS-8's ice-detection criterion (CPR > 1
AND DOP < 0.13) to a CPR/DOP map produced by run_validation.py, report
summary statistics, and geolocate flagged pixels using the SLI pass's
XML corner coordinates (GCP-based, same approach validated in
dfsar_georef.py for the trapezoidal swath geometry).

Usage:
  python find_ice_candidates.py --cpr-dop-dir C:\\...\\our_output\\window_21 \
                                 --lines 279415 --samples 256 \
                                 --xml path\\to\\..._sli_xx_fp_xx_d18.xml \
                                 --out C:\\...\\ice_candidates

Outputs:
  - ice_mask.bin / .hdr     : uint8 binary mask (1 = candidate, 0 = not), same grid as input
  - ice_candidates.csv      : ranked list of candidate CLUSTERS (not every
                              single pixel -- individual flagged pixels are
                              grouped into connected regions first, since a
                              single isolated pixel is not a credible ice
                              detection on its own) with lat/lon, cluster
                              size, and mean CPR/DOP for that cluster.
  - summary printed to stdout: % of scene flagged, cluster count, etc.

IMPORTANT CAVEATS (state these in any report/judging documentation):
  1. CPR/DOP here are SLANT-RANGE pixel coordinates (row, col), NOT yet
     ground-range or map-projected. The lat/lon geolocation uses a
     bilinear blend of the 4 XML corner coordinates, which is the same
     approximation tier used elsewhere in this pipeline (adequate for
     "where roughly is this candidate", not for sub-pixel placement).
  2. This is S-band (ncxs) full-pol data. PS-8 asks specifically about
     'doubly shadowed craters' in the south polar PSRs -- verify this
     pass's corner coordinates actually fall in/near your target crater
     before treating any flagged cluster as scientifically meaningful.
     (This pass's corners, per the XML, are around lat 8-14 N -- NOT
     south polar. If your actual target crater is elsewhere, you need
     to run this on the correct geographic pass, not this one.)
  3. CPR>1 AND DOP<0.13 is a NECESSARY but not SUFFICIENT condition for
     ice per the literature -- PS-8 itself notes CPR alone cannot
     confirm ice; cross-reference with OHRC-derived PSR/shadow maps
     (your existing CraterX pipeline) before any ice claim.
"""

import os
import sys
import argparse
import csv
import numpy as np
from scipy.ndimage import label, find_objects

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dfsar_polarimetry import ice_candidate_mask
from dfsar_georef import parse_dfsar_xml


def load_envi(path_no_ext: str, lines: int, samples: int) -> np.ndarray:
    return np.fromfile(path_no_ext + '.bin', dtype='<f4').reshape(lines, samples)


def write_envi_u8(arr: np.ndarray, path_no_ext: str, lines: int, samples: int):
    arr.astype(np.uint8).tofile(path_no_ext + '.bin')
    with open(path_no_ext + '.hdr', 'w') as f:
        f.write(f"""ENVI
description = {{ice candidate mask, 1=candidate 0=not}}
samples = {samples}
lines   = {lines}
bands   = 1
header offset = 0
file type = ENVI Standard
data type = 1
interleave = bsq
byte order = 0
""")


def pixel_to_latlon(row: float, col: float, meta: dict, lines: int, samples: int):
    """
    Geolocate a (row, col) pixel using bilinear interpolation in
    POLAR-STEREOGRAPHIC PROJECTED (x, y) SPACE, then convert the
    result back to lat/lon -- NOT a naive bilinear blend directly in
    lat/lon space.

    WHY THIS MATTERS: longitude is a degenerate/non-linear coordinate
    near the poles (lines of longitude converge to a point at +-90 deg
    latitude). For swaths that pass close to or over a pole -- as
    south-polar DFSAR passes commonly do -- naively averaging raw
    longitude values produces badly wrong results. Verified directly:
    for one real south-polar swath (corners spanning lon -112 to -110
    on one edge, +46 to +40 on the other -- a ~155 degree jump), the
    naive lat/lon blend at the swath midpoint gave lat=-87.69 lon=-34.0,
    while the correct polar-stereo-based interpolation gives
    lat=-88.71 lon=-100.0 -- over 1 degree of latitude and 66 degrees
    of longitude apart. For non-polar passes (e.g. the 8-14N equatorial
    pass used earlier in this pipeline) the two methods agree closely,
    since there's no pole-proximity distortion to correct for.

    Method: project all 4 corners into MOON_SP_SOUTH (polar
    stereographic, the same CRS used throughout dfsar_georef.py),
    bilinear-interpolate in that flat Cartesian (x,y) space, then
    convert the interpolated point back to lat/lon.
    """
    from pyproj import Transformer
    from dfsar_georef import MOON_GEO, MOON_SP_SOUTH

    t_fwd = Transformer.from_crs(MOON_GEO, MOON_SP_SOUTH, always_xy=True)
    t_inv = Transformer.from_crs(MOON_SP_SOUTH, MOON_GEO, always_xy=True)

    corners_ll = {
        'ul': (meta['ul_lon'], meta['ul_lat']),
        'ur': (meta['ur_lon'], meta['ur_lat']),
        'll': (meta['ll_lon'], meta['ll_lat']),
        'lr': (meta['lr_lon'], meta['lr_lat']),
    }
    xy = {name: t_fwd.transform(lon, lat) for name, (lon, lat) in corners_ll.items()}

    u = col / max(samples - 1, 1)
    v = row / max(lines - 1, 1)

    top_x = xy['ul'][0] * (1 - u) + xy['ur'][0] * u
    bot_x = xy['ll'][0] * (1 - u) + xy['lr'][0] * u
    x = top_x * (1 - v) + bot_x * v

    top_y = xy['ul'][1] * (1 - u) + xy['ur'][1] * u
    bot_y = xy['ll'][1] * (1 - u) + xy['lr'][1] * u
    y = top_y * (1 - v) + bot_y * v

    lon, lat = t_inv.transform(x, y)
    return lat, lon


def run(args):
    print(f"[*] Loading CPR/DOP from {args.cpr_dop_dir} ...")
    cpr = load_envi(os.path.join(args.cpr_dop_dir, 'cpr'), args.lines, args.samples)
    dop = load_envi(os.path.join(args.cpr_dop_dir, 'dop'), args.lines, args.samples)
    print(f"    Shape: {cpr.shape}")

    print(f"[*] Applying PS-8 criterion: CPR > {args.cpr_thresh} AND DOP < {args.dop_thresh} ...")
    mask = ice_candidate_mask(cpr, dop, cpr_thresh=args.cpr_thresh, dop_thresh=args.dop_thresh)

    n_total = mask.size
    n_flagged = int(mask.sum())
    pct_flagged = 100.0 * n_flagged / n_total
    print(f"\n[*] SUMMARY:")
    print(f"    Total pixels       : {n_total:,}")
    print(f"    Flagged pixels     : {n_flagged:,}  ({pct_flagged:.4f}% of scene)")

    if n_flagged == 0:
        print(f"\n[!] No pixels meet the criterion at these thresholds. "
              f"This could mean: (a) genuinely no ice signature in this pass "
              f"(plausible -- this pass is NOT south polar, see module docstring), "
              f"(b) thresholds too strict for this window size's noise floor, "
              f"or (c) wrong pass/location entirely. Check (b) by trying "
              f"--cpr-thresh 0.9 or loosening --dop-thresh to see if ANY "
              f"candidates appear -- if still zero, suspect (a) or (c).")
        return

    out_mask_path = os.path.join(args.out, 'ice_mask')
    os.makedirs(args.out, exist_ok=True)
    write_envi_u8(mask, out_mask_path, args.lines, args.samples)
    print(f"    Mask written to    : {out_mask_path}.bin/.hdr")

    print(f"\n[*] Clustering connected candidate regions (min size = {args.min_cluster_px} px) ...")
    structure = np.ones((3, 3), dtype=bool)
    labeled, n_clusters_raw = label(mask, structure=structure)

    rows = []
    meta = None
    if args.xml:
        meta = parse_dfsar_xml(args.xml)

    slices = find_objects(labeled)
    kept = 0
    for cluster_id, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        region_mask = (labeled[sl] == cluster_id)
        size_px = int(region_mask.sum())
        if size_px < args.min_cluster_px:
            continue
        kept += 1

        row0, row1 = sl[0].start, sl[0].stop
        col0, col1 = sl[1].start, sl[1].stop
        center_row = (row0 + row1) / 2.0
        center_col = (col0 + col1) / 2.0

        cpr_region = cpr[sl][region_mask]
        dop_region = dop[sl][region_mask]

        entry = {
            'cluster_id': kept,
            'size_px': size_px,
            'center_row': round(center_row, 1),
            'center_col': round(center_col, 1),
            'mean_cpr': round(float(cpr_region.mean()), 4),
            'mean_dop': round(float(dop_region.mean()), 4),
            'max_cpr': round(float(cpr_region.max()), 4),
        }

        if meta:
            lat, lon = pixel_to_latlon(center_row, center_col, meta, args.lines, args.samples)
            entry['lat_deg'] = round(lat, 5)
            entry['lon_deg'] = round(lon, 5)

        rows.append(entry)

    rows.sort(key=lambda r: -r['size_px'])

    print(f"    Raw connected components : {n_clusters_raw}")
    print(f"    Kept (size >= {args.min_cluster_px}px)    : {kept}")

    csv_path = os.path.join(args.out, 'ice_candidates.csv')
    if rows:
        fieldnames = list(rows[0].keys())
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n[+] Wrote {len(rows)} candidate clusters to {csv_path}")
        print(f"\n    Top 5 largest clusters:")
        for r in rows[:5]:
            loc = f"lat={r.get('lat_deg','?')} lon={r.get('lon_deg','?')}" if meta else \
                  f"row={r['center_row']} col={r['center_col']}"
            print(f"      #{r['cluster_id']:3d}  size={r['size_px']:6d}px  "
                  f"CPR={r['mean_cpr']:.3f}  DOP={r['mean_dop']:.3f}  {loc}")
    else:
        print(f"\n[!] No clusters survived the min-size filter. "
              f"Try lowering --min-cluster-px (currently {args.min_cluster_px}).")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Apply PS-8 ice criterion to CPR/DOP maps')
    parser.add_argument('--cpr-dop-dir', required=True,
                         help='Folder containing cpr.bin/cpr.hdr and dop.bin/dop.hdr')
    parser.add_argument('--lines', type=int, required=True, help='Image lines (rows)')
    parser.add_argument('--samples', type=int, required=True, help='Image samples (cols)')
    parser.add_argument('--xml', default=None,
                         help='Path to the SLI XML label, for geolocating candidates. '
                              'Omit to get row/col only (no lat/lon).')
    parser.add_argument('--cpr-thresh', type=float, default=1.0)
    parser.add_argument('--dop-thresh', type=float, default=0.13)
    parser.add_argument('--min-cluster-px', type=int, default=20,
                         help='Minimum connected-pixel cluster size to report '
                              '(filters out isolated single/few-pixel false positives)')
    parser.add_argument('--out', default='/tmp/ice_candidates_output')
    args = parser.parse_args()
    run(args)