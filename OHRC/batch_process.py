"""
batch_process.py — Run GPU analysis across all 121 OHRC south polar images.

Features:
  - Auto-discovers all .img files under OHRC_ROOT
  - Skips already-processed images (resume-safe)
  - Parallel image discovery, sequential GPU processing (VRAM constraint)
  - Writes a manifest CSV with per-image stats for mosaic planning
  - Estimated time remaining shown live

Usage:
  python batch_process.py                      # process everything
  python batch_process.py --lat-limit -85      # only images south of -85°
  python batch_process.py --limit 5            # process first 5 (for testing)
  python batch_process.py --dry-run            # show what would be processed
"""

import os
import sys
import time
import json
import glob
import argparse
import csv
import re
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(__file__))
from process_image import process_ohrc_image, find_geo_csv, DEVICE

# ---------------------------------------------------------------------------
# Paths — adjust OHRC_ROOT to match your Y: drive mount
# ---------------------------------------------------------------------------
OHRC_ROOT  = r"Y:\extracted\ohrc"
PROC_ROOT  = r"Y:\extracted\ohrc\processed"
MANIFEST   = r"Y:\extracted\ohrc\processed\manifest.csv"


# ---------------------------------------------------------------------------
# Image discovery
# ---------------------------------------------------------------------------

def parse_xml_lat(xml_path: str) -> float | None:
    """Extract upper_left_latitude from OHRC PDS4 XML."""
    try:
        with open(xml_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        # Simple regex — avoids full XML parse of large PDS4 files
        m = re.search(r'upper_left_latitude[^>]*>\s*([+-]?\d+\.\d+)', content)
        if m:
            return float(m.group(1))
    except Exception:
        pass
    return None


def discover_images(ohrc_root: str, lat_limit: float = -83.0) -> list[dict]:
    """
    Find all .img files under data/calibrated/, optionally filtered by latitude.
    Returns list of dicts: {img_path, xml_path, geo_csv, date, lat}
    """
    pattern = os.path.join(ohrc_root, "data", "calibrated", "*", "*.img")
    all_imgs = sorted(glob.glob(pattern))

    records = []
    for img_path in all_imgs:
        xml_path = img_path.replace('.img', '.xml')
        date = os.path.basename(os.path.dirname(img_path))
        geo_csv = find_geo_csv(img_path)

        # Check latitude (from XML or accept all if no XML)
        lat = parse_xml_lat(xml_path) if os.path.exists(xml_path) else None
        if lat is not None and lat > lat_limit:
            continue   # skip northern images

        records.append({
            'img_path': img_path,
            'xml_path': xml_path if os.path.exists(xml_path) else None,
            'geo_csv':  geo_csv,
            'date':     date,
            'lat':      lat,
        })

    return records


def is_already_processed(img_path: str, proc_root: str) -> bool:
    """Check if the landing_score.tif already exists for this image."""
    img_name = os.path.splitext(os.path.basename(img_path))[0]
    date     = os.path.basename(os.path.dirname(img_path))
    score_tif = os.path.join(proc_root, date, f"{img_name}__landing_score.tif")
    return os.path.exists(score_tif)


# ---------------------------------------------------------------------------
# Manifest writer
# ---------------------------------------------------------------------------

MANIFEST_COLS = [
    'img', 'date', 'lat', 'elapsed_s', 'psr_fraction',
    'mean_slope_dn_px', 'mean_score', 'boulder_count_px', 'out_dir'
]


def append_manifest(record: dict, manifest_path: str):
    is_new = not os.path.exists(manifest_path)
    with open(manifest_path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_COLS, extrasaction='ignore')
        if is_new:
            w.writeheader()
        w.writerow(record)


# ---------------------------------------------------------------------------
# Main batch loop
# ---------------------------------------------------------------------------

def run_batch(args):
    print(f"\n{'='*60}")
    print(f"  CraterX OHRC Batch Processor")
    print(f"  Device  : {DEVICE.upper()}")
    print(f"  Root    : {OHRC_ROOT}")
    print(f"  Lat cut : south of {args.lat_limit}°")
    print(f"{'='*60}\n")

    print("[*] Discovering images...")
    images = discover_images(OHRC_ROOT, lat_limit=args.lat_limit)
    print(f"    Found {len(images)} images south of {args.lat_limit}°")

    # Apply limit
    if args.limit:
        images = images[:args.limit]
        print(f"    Limited to first {args.limit}")

    # Filter already done
    todo = [r for r in images if not is_already_processed(r['img_path'], PROC_ROOT)]
    done_count = len(images) - len(todo)
    print(f"    Already processed: {done_count}")
    print(f"    To process       : {len(todo)}\n")

    if args.dry_run:
        print("[dry-run] Would process:")
        for r in todo:
            print(f"  {r['date']}  lat={r['lat']}  {os.path.basename(r['img_path'])}")
        return

    if not todo:
        print("[*] Nothing to do — all images already processed.")
        return

    # Estimate time (roughly 60s per image on RTX 3050 from LAN)
    est_mins = len(todo) * 60 / 60
    print(f"[*] Estimated time: ~{est_mins:.0f} minutes on RTX 3050 via LAN\n")

    total_t0 = time.perf_counter()
    completed = 0
    failed    = []

    for i, rec in enumerate(todo):
        img_path = rec['img_path']
        img_name = os.path.basename(img_path)
        date     = rec['date']
        out_dir  = os.path.join(PROC_ROOT, date)

        elapsed_total = time.perf_counter() - total_t0
        if completed > 0:
            avg_s = elapsed_total / completed
            remaining = (len(todo) - i) * avg_s
            eta_str = f"ETA {remaining/60:.1f}m"
        else:
            eta_str = "ETA ?"

        print(f"\n[{i+1}/{len(todo)}] {eta_str}")
        print(f"  Date  : {date}  |  Lat: {rec['lat']}")
        print(f"  Image : {img_name}")
        print(f"  GeoCSV: {os.path.basename(rec['geo_csv']) if rec['geo_csv'] else 'NOT FOUND'}")

        try:
            stats, _ = process_ohrc_image(
                img_path  = img_path,
                geo_csv_path = rec['geo_csv'],
                out_dir   = out_dir,
                device    = DEVICE,
                verbose   = True,
            )
            # Augment stats with discovery metadata
            stats['date'] = date
            stats['lat']  = rec['lat']
            append_manifest(stats, MANIFEST)
            completed += 1

        except Exception as e:
            print(f"  [ERROR] {e}")
            failed.append({'img': img_name, 'error': str(e)})

    # Summary
    wall = time.perf_counter() - total_t0
    print(f"\n{'='*60}")
    print(f"  Batch complete")
    print(f"  Processed : {completed} / {len(todo)}")
    print(f"  Failed    : {len(failed)}")
    print(f"  Wall time : {wall/60:.1f} minutes")
    print(f"  Manifest  : {MANIFEST}")
    if failed:
        print(f"\n  Failed images:")
        for f in failed:
            print(f"    {f['img']}: {f['error']}")
    print(f"{'='*60}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Batch process all OHRC south polar images')
    parser.add_argument('--lat-limit', type=float, default=-83.0,
                        help='Only process images whose upper-left lat is below this value')
    parser.add_argument('--limit', type=int, default=None,
                        help='Cap total images (for testing)')
    parser.add_argument('--dry-run', action='store_true',
                        help='Show what would be processed without running')
    args = parser.parse_args()
    run_batch(args)
