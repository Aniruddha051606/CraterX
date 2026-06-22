r"""
craterx_daemon.py — Continuous south-pole-only DFSAR CPR/DOP processing daemon.

WHAT THIS DOES, END TO END, PER PASS
======================================
  1. Discover candidate pass folders under --root (Y:\extracted\sorted\sar).
     One full directory walk per cycle; new folders arriving on disk are
     picked up automatically on the next cycle.  Filesystem-event watches
     (inotify, ReadDirectoryChangesW) are deliberately avoided — they are
     unreliable over SMB/CIFS network drives and add no meaningful latency
     benefit given the size of these SLI files.

  2. SOUTH-POLE GATE (hard requirement, checked BEFORE any pixel I/O or
     file deletion):  parse the pass's SLI XML corner coordinates.
     Only continue if at least one corner latitude is <= --lat-gate
     (default -80.0 deg).  Non-qualifying passes are logged and left
     completely untouched on disk — not deleted, not even partially read.

  3. Determine polarimetric mode from filenames:
       fp  — full-pol:    requires hh + hv + vv complex SLI TIFs
       cp  — compact-pol: requires lh + lv complex SLI TIFs
     (All passes in the current Y: dataset are fp; cp branch is
     future-proof for any compact-pol acquisitions that arrive later.)

  4. Run the VALIDATED (non-experimental) pipeline:
       fp  → dfsar_c3.sinclair_to_c3
           → dfsar_polarimetry.compute_stokes_from_c3
           → dfsar_polarimetry.compute_cpr_dop
       cp  → dfsar_hybrid.lhlv_to_c2
           → dfsar_hybrid.compute_stokes_hybrid_from_c2
           → dfsar_hybrid.compute_cpr_dop_delta

  5. Apply PS-8 ice criterion (CPR > cpr_thresh AND DOP < dop_thresh),
     cluster connected regions (8-connectivity), geolocate cluster centers
     via polar-stereographic bilinear interpolation (not naïve lat/lon
     blend — mandatory for south-polar passes, see find_ice_candidates.py
     for the full derivation of why this matters).

  6. APPEND one row per surviving cluster to a single master CSV
     (--master-csv).  A sidecar lock file guards against concurrent
     writers; the file is fsync'd before the lock is released.

  7. SAFETY CHECK BEFORE DELETION:
       a. Re-open the master CSV and confirm the rows just written are
          actually present (by pass_id match + count) before touching
          any source file.
       b. Write a manifest entry (JSON-Lines, --manifest) recording:
          pass folder path, every file about to be deleted (path + size +
          first-1MB SHA1), timestamp, CSV row range.  This entry is
          fsync'd BEFORE deletion, so a mid-delete crash leaves a clear
          audit trail.

  8. DELETE everything in the pass folder (including the XML).
     Only ice_mask.bin/.hdr survive, written to
     --mask-dir/<pass_id>/ OUTSIDE the pass folder before deletion.

WHAT IS NEVER TOUCHED
======================
  - Passes whose XML corners don't reach --lat-gate.
  - GRI/SRI-only passes (no SLI complex data → can't compute CPR/DOP).
  - Anything that fails the post-write CSV verification — those pass
    folders are left intact and logged as "verify_failed".

USAGE
=====
  # Dry run — does everything EXCEPT actual deletion.  Run this first.
  python craterx_daemon.py --root Y:\extracted\sorted\sar --once --dry-run

  # Single scan, real deletions
  python craterx_daemon.py --root Y:\extracted\sorted\sar --once

  # Continuous daemon, rescan every 5 minutes
  python craterx_daemon.py --root Y:\extracted\sorted\sar --interval 300

KEY DEFAULTS
============
  --lat-gate     -80.0    (process passes with any corner lat <= -80 deg)
  --window       21       (validated on the S-band 279415×256 run)
  --cpr-thresh   1.0
  --dop-thresh   0.13
  --min-cluster-px 20

FILES PRODUCED
==============
  --master-csv   craterx_master_ice_candidates.csv  (one row per cluster)
  --mask-dir     craterx_masks/<pass_id>/ice_mask.bin + .hdr
  --manifest     craterx_deletion_manifest.jsonl
  --log          craterx_daemon.log
"""

import os
import sys
import csv
import json
import time
import shutil
import hashlib
import argparse
import traceback
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

# ── make sure the co-located pipeline modules are importable ─────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from dfsar_georef import parse_dfsar_xml, MOON_GEO, MOON_SP_SOUTH
from dfsar_c3 import sinclair_to_c3
from dfsar_polarimetry import compute_stokes_from_c3, compute_cpr_dop, ice_candidate_mask
from dfsar_hybrid import lhlv_to_c2, compute_stokes_hybrid_from_c2, compute_cpr_dop_delta

import rasterio
from scipy.ndimage import label, find_objects
from pyproj import Transformer


# ── CSV schema ───────────────────────────────────────────────────────────────

MASTER_CSV_FIELDS = [
    "pass_id", "processed_at_utc", "pol_mode", "band",
    "cluster_id", "size_px", "center_row", "center_col",
    "mean_cpr", "mean_dop", "max_cpr", "lat_deg", "lon_deg",
    "window",
]


# ════════════════════════════════════════════════════════════════════════════
# DISCOVERY
# Mirrors dfsar_extract.discover_passes() — SLI files only.
# ════════════════════════════════════════════════════════════════════════════

def discover_sli_passes(root_dir: str) -> dict:
    """
    Walk root_dir, group SLI TIFs + their matching XML into passes.

    Filename convention (Chandrayaan-2 DFSAR):
        ch2_sar_nc{xl|xs}_<timestamp>_d_sli_{qualifier}_fp_{pol}_d{nn}.tif
        ch2_sar_nc{xl|xs}_<timestamp>_d_sli_xx_fp_xx_d{nn}.xml

    - qualifier  : 'xx' = data channel, 'in' = incidence-angle map, 'ma' = mask
    - pol (fp)   : 'hh', 'hv', 'vv'  (we need all three)
    - pol (cp)   : 'lh', 'lv'        (we need both)
    - band token : 'ncxl' = L-band, 'ncxs' = S-band

    Joint acquisition folders (folder name contains 'ncls') hold both L-band
    (ncxl) and S-band (ncxs) files; they get separate pass_keys because the
    band token differs, so the fp/cp completeness check runs independently.

    Returns:
        dict: pass_key → {
            'xml'      : str path (must be present),
            'tifs'     : {pol_key: str path},  # hh/hv/vv or lh/lv
            'pol_mode' : 'fp' or 'cp',
            'band'     : 'L-band' or 'S-band' or None,
            'pass_dir' : str — directory containing the pass files,
        }
    Only passes with all required channels AND an XML are returned.
    """
    passes: dict = {}

    for f in Path(root_dir).rglob("*"):
        if not f.is_file():
            continue
        name = f.name.lower()

        # Must be DFSAR and SLI (not GRI/SRI)
        if "ch2_sar_" not in name:
            continue
        if not (name.endswith(".tif") or name.endswith(".xml")):
            continue
        if "_sli_" not in name:
            continue

        parts = name.rsplit(".", 1)[0].split("_")

        # Polarimetric mode: 'fp' (full-pol) or 'cp' (compact-pol)
        mode_idx, pol_mode = None, None
        for tag in ("fp", "cp"):
            try:
                mode_idx = parts.index(tag)
                pol_mode = tag
                break
            except ValueError:
                continue
        if mode_idx is None:
            continue  # unrecognised filename — skip safely

        pol = parts[mode_idx + 1] if mode_idx + 1 < len(parts) else "xx"

        # Product-type qualifier slot (sli → qualifier is the token after 'sli')
        try:
            sli_idx = next(i for i, p in enumerate(parts) if p == "sli")
            qualifier_idx = sli_idx + 1
        except StopIteration:
            qualifier_idx = None

        qualifier = parts[qualifier_idx] if qualifier_idx is not None else "xx"

        # tif_key: aux files get their own keys so they don't
        # collide with the real data channels under 'xx'.
        tif_key = qualifier if qualifier in ("in", "ma") else pol

        # Build the pass_key by removing the per-channel variable parts
        # (the pol/qualifier slot after mode and after sli-type) so that
        # HH/HV/VV/LH/LV files for the same pass share one key.
        key_parts = parts.copy()
        strip = sorted(
            [i for i in (mode_idx + 1, qualifier_idx) if i is not None],
            reverse=True,
        )
        for i in strip:
            del key_parts[i]
        pass_key = "_".join(key_parts)

        band = (
            "L-band" if "ncxl" in parts
            else "S-band" if "ncxs" in parts
            else None
        )

        entry = passes.setdefault(
            pass_key,
            {"xml": None, "tifs": {}, "pol_mode": pol_mode, "band": band, "pass_dir": None},
        )

        # Always update pass_dir; prefer the directory of a TIF over the XML
        # (they're always in the same folder, but belt-and-suspenders).
        if name.endswith(".xml"):
            if entry["xml"] is None:
                entry["xml"] = str(f)
            if entry["pass_dir"] is None:
                entry["pass_dir"] = str(f.parent)
        else:
            entry["tifs"][tif_key] = str(f)
            entry["pass_dir"] = str(f.parent)  # TIF wins for pass_dir

        # Fill band if it was missing from an earlier iteration
        if entry["band"] is None and band is not None:
            entry["band"] = band

    # Keep only passes that have an XML and all required data channels
    complete: dict = {}
    for key, info in passes.items():
        if info["xml"] is None:
            continue
        if info["pass_dir"] is None:
            continue
        need = ("hh", "hv", "vv") if info["pol_mode"] == "fp" else ("lh", "lv")
        if all(k in info["tifs"] for k in need):
            complete[key] = info

    return complete


# ════════════════════════════════════════════════════════════════════════════
# SOUTH-POLE GATE
# ════════════════════════════════════════════════════════════════════════════

def passes_south_pole_gate(xml_path: str, lat_gate: float):
    """
    Parse XML corner lats; return (is_polar, min_lat, meta).
    is_polar = True  iff min(corner lats) <= lat_gate (e.g. -80.0).
    This is the ONLY check that decides whether heavy pixel I/O begins.
    """
    meta = parse_dfsar_xml(xml_path)
    lats = [meta.get(k) for k in ("ul_lat", "ur_lat", "ll_lat", "lr_lat")]
    lats = [l for l in lats if l is not None]
    if not lats:
        return False, None, meta
    min_lat = min(lats)
    return (min_lat <= lat_gate), min_lat, meta


# ════════════════════════════════════════════════════════════════════════════
# SLI COMPLEX READER
# ════════════════════════════════════════════════════════════════════════════

def read_sli_complex(path: str) -> tuple:
    """
    Return (array: complex64, shape: (lines, samples)).
    Handles two real-world layouts:
      A: 1-band native complex64
      B: 2-band float32 (band1=Real, band2=Imag) — what GDAL on Windows
         reports for ComplexLSB8 data in some GDAL versions.
    """
    with rasterio.open(path) as src:
        if src.count == 1 and "complex" in src.dtypes[0]:
            arr = src.read(1)
            return arr, src.shape
        elif src.count == 2 and all(d == "float32" for d in src.dtypes):
            real = src.read(1)
            imag = src.read(2)
            arr = (real + 1j * imag).astype(np.complex64)
            return arr, src.shape
        else:
            raise ValueError(
                f"Unrecognised SLI layout: count={src.count}, "
                f"dtypes={src.dtypes} in {path}"
            )


# ════════════════════════════════════════════════════════════════════════════
# GEOLOCATION — polar-stereo bilinear (same as find_ice_candidates.py)
# ════════════════════════════════════════════════════════════════════════════

def pixel_to_latlon(
    row: float, col: float, meta: dict, lines: int, samples: int
) -> tuple:
    """
    Geolocate (row, col) via bilinear interpolation in the polar-stereo
    projected plane, then convert back to lat/lon.

    Critical for south-polar passes: naïve lat/lon blending is badly wrong
    near the pole because longitude lines converge.  The polar-stereo
    intermediate gives correct Cartesian interpolation.
    See find_ice_candidates.pixel_to_latlon for the full derivation.
    """
    t_fwd = Transformer.from_crs(MOON_GEO, MOON_SP_SOUTH, always_xy=True)
    t_inv = Transformer.from_crs(MOON_SP_SOUTH, MOON_GEO, always_xy=True)

    corners_ll = {
        "ul": (meta["ul_lon"], meta["ul_lat"]),
        "ur": (meta["ur_lon"], meta["ur_lat"]),
        "ll": (meta["ll_lon"], meta["ll_lat"]),
        "lr": (meta["lr_lon"], meta["lr_lat"]),
    }
    xy = {n: t_fwd.transform(lon, lat) for n, (lon, lat) in corners_ll.items()}

    u = col / max(samples - 1, 1)
    v = row / max(lines - 1, 1)

    x = (
        (xy["ul"][0] * (1 - u) + xy["ur"][0] * u) * (1 - v)
        + (xy["ll"][0] * (1 - u) + xy["lr"][0] * u) * v
    )
    y = (
        (xy["ul"][1] * (1 - u) + xy["ur"][1] * u) * (1 - v)
        + (xy["ll"][1] * (1 - u) + xy["lr"][1] * u) * v
    )

    lon, lat = t_inv.transform(x, y)
    return lat, lon


# ════════════════════════════════════════════════════════════════════════════
# PER-PASS PROCESSING
# ════════════════════════════════════════════════════════════════════════════

def process_fp_pass(info: dict, window: int) -> tuple:
    """Full-pol: HH/HV/VV → CPR/DOP."""
    s_hh, shape = read_sli_complex(info["tifs"]["hh"])
    s_hv, _     = read_sli_complex(info["tifs"]["hv"])
    s_vv, _     = read_sli_complex(info["tifs"]["vv"])
    lines, samples = shape
    c3     = sinclair_to_c3(s_hh, s_hv, s_vv, window=window)
    stokes = compute_stokes_from_c3(c3)
    cpr, dop = compute_cpr_dop(stokes)
    return cpr, dop, lines, samples


def process_cp_pass(info: dict, window: int) -> tuple:
    """Compact-pol: LH/LV → CPR/DOP/delta."""
    lh, shape = read_sli_complex(info["tifs"]["lh"])
    lv, _     = read_sli_complex(info["tifs"]["lv"])
    lines, samples = shape
    c2     = lhlv_to_c2(lh, lv, window=window)
    stokes = compute_stokes_hybrid_from_c2(c2)
    cpr, dop, _delta = compute_cpr_dop_delta(stokes)
    return cpr, dop, lines, samples


def extract_clusters(
    cpr, dop, meta, lines, samples, cpr_thresh, dop_thresh, min_cluster_px
) -> tuple:
    """
    Apply ice criterion, label connected regions (8-connectivity),
    geolocate centres, return (cluster_rows list, mask array).
    """
    mask = ice_candidate_mask(cpr, dop, cpr_thresh=cpr_thresh, dop_thresh=dop_thresh)
    if mask.sum() == 0:
        return [], mask

    labeled, _ = label(mask, structure=np.ones((3, 3), dtype=bool))
    slices = find_objects(labeled)

    rows = []
    for cluster_id, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        region_mask = labeled[sl] == cluster_id
        size_px = int(region_mask.sum())
        if size_px < min_cluster_px:
            continue

        row0, row1 = sl[0].start, sl[0].stop
        col0, col1 = sl[1].start, sl[1].stop
        center_row = (row0 + row1) / 2.0
        center_col = (col0 + col1) / 2.0

        cpr_vals = cpr[sl][region_mask]
        dop_vals = dop[sl][region_mask]
        lat, lon = pixel_to_latlon(center_row, center_col, meta, lines, samples)

        rows.append({
            "cluster_id":  cluster_id,
            "size_px":     size_px,
            "center_row":  round(center_row, 1),
            "center_col":  round(center_col, 1),
            "mean_cpr":    round(float(cpr_vals.mean()), 4),
            "mean_dop":    round(float(dop_vals.mean()), 4),
            "max_cpr":     round(float(cpr_vals.max()), 4),
            "lat_deg":     round(lat, 5),
            "lon_deg":     round(lon, 5),
        })
    return rows, mask


# ════════════════════════════════════════════════════════════════════════════
# MASTER CSV — append-with-lock + verify
# ════════════════════════════════════════════════════════════════════════════

def append_to_master_csv(master_csv: str, rows: list) -> tuple:
    """
    Append rows to master_csv (creates with header if new).
    Guarded by a sidecar .lock file; fsync'd before lock release.
    Returns (start_data_row, end_data_row) — 1-indexed, header excluded.
    """
    lock_path = master_csv + ".lock"
    waited = 0.0
    while os.path.exists(lock_path):
        time.sleep(0.2)
        waited += 0.2
        if waited > 60:
            raise TimeoutError(f"Timed out waiting for CSV lock: {lock_path}")
    Path(lock_path).touch()

    try:
        file_exists = os.path.exists(master_csv)
        existing_rows = 0
        if file_exists:
            with open(master_csv, "r", newline="") as f:
                existing_rows = max(sum(1 for _ in f) - 1, 0)  # exclude header

        with open(master_csv, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=MASTER_CSV_FIELDS)
            if not file_exists:
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            os.fsync(f.fileno())

        return existing_rows + 1, existing_rows + len(rows)
    finally:
        try:
            os.remove(lock_path)
        except OSError:
            pass


def verify_csv_rows(master_csv: str, pass_id: str, expected_count: int) -> bool:
    """
    Re-read master_csv and confirm expected_count rows exist for pass_id.
    This must return True before any deletion is allowed.
    """
    if expected_count == 0:
        return True  # nothing was supposed to be written
    if not os.path.exists(master_csv):
        return False
    count = 0
    with open(master_csv, "r", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("pass_id") == pass_id:
                count += 1
    return count == expected_count


# ════════════════════════════════════════════════════════════════════════════
# MANIFEST + DELETION
# ════════════════════════════════════════════════════════════════════════════

def quick_hash(path: str, max_bytes: int = 1_000_000) -> str | None:
    """First-1MB SHA1 — quick identity check for the manifest."""
    h = hashlib.sha1()
    try:
        with open(path, "rb") as f:
            h.update(f.read(max_bytes))
        return h.hexdigest()
    except Exception:
        return None


def write_manifest_entry(manifest_path: str, entry: dict):
    """Append one JSON line to the manifest and fsync."""
    with open(manifest_path, "a") as f:
        f.write(json.dumps(entry, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def delete_pass_dir(pass_dir: str, dry_run: bool) -> list:
    """
    Delete every file under pass_dir, then the (now-empty) directory tree.
    Returns list of (path, size_bytes) for every file deleted (or
    that would be deleted in dry-run mode).
    """
    deleted = []
    for f in sorted(Path(pass_dir).rglob("*")):
        if f.is_file():
            deleted.append((str(f), f.stat().st_size))
            if not dry_run:
                f.unlink()

    if not dry_run:
        # prune empty dirs bottom-up
        for d in sorted(Path(pass_dir).rglob("*"), key=lambda p: -len(str(p))):
            if d.is_dir():
                try:
                    d.rmdir()
                except OSError:
                    pass
        try:
            os.rmdir(pass_dir)
        except OSError:
            pass

    return deleted


# ════════════════════════════════════════════════════════════════════════════
# ONE FULL PASS CYCLE
# ════════════════════════════════════════════════════════════════════════════

def process_one_pass(pass_key: str, info: dict, args, log) -> str:
    """
    Process a single discovered pass end-to-end.
    Returns one of: 'skipped_not_polar', 'error', 'verify_failed', 'ok'.
    """
    # ── 1. South-pole gate ───────────────────────────────────────────────
    try:
        is_polar, min_lat, meta = passes_south_pole_gate(info["xml"], args.lat_gate)
    except Exception as e:
        log(f"[ERROR] {pass_key}: XML parse failed: {e}")
        return "error"

    if not is_polar:
        log(
            f"[SKIP]  {pass_key}: min corner lat={min_lat} "
            f"(gate requires <= {args.lat_gate}). Left untouched."
        )
        return "skipped_not_polar"

    log(
        f"[GATE]  {pass_key}: min corner lat={min_lat:.3f} "
        f"<= {args.lat_gate} — processing ({info['pol_mode'].upper()}, {info['band']})"
    )

    # ── 2. Pixel processing ──────────────────────────────────────────────
    try:
        if info["pol_mode"] == "fp":
            cpr, dop, lines, samples = process_fp_pass(info, args.window)
        else:
            cpr, dop, lines, samples = process_cp_pass(info, args.window)
    except Exception as e:
        log(f"[ERROR] {pass_key}: processing failed: {e}")
        traceback.print_exc()
        return "error"

    # ── 3. Cluster extraction ────────────────────────────────────────────
    clusters, mask = extract_clusters(
        cpr, dop, meta, lines, samples,
        args.cpr_thresh, args.dop_thresh, args.min_cluster_px,
    )
    log(
        f"  → {len(clusters)} cluster(s) "
        f"(min_cluster_px={args.min_cluster_px})"
    )

    # ── 4. Write ice mask to keep-dir BEFORE touching source ─────────────
    mask_out_dir = os.path.join(args.mask_dir, pass_key)
    os.makedirs(mask_out_dir, exist_ok=True)
    mask_bin = os.path.join(mask_out_dir, "ice_mask.bin")
    mask_hdr = os.path.join(mask_out_dir, "ice_mask.hdr")
    mask.astype(np.uint8).tofile(mask_bin)
    with open(mask_hdr, "w") as f:
        f.write(
            f"ENVI\n"
            f"description = {{ice candidate mask 1=candidate 0=not  pass={pass_key}}}\n"
            f"samples = {samples}\n"
            f"lines   = {lines}\n"
            f"bands   = 1\n"
            f"header offset = 0\n"
            f"file type = ENVI Standard\n"
            f"data type = 1\n"
            f"interleave = bsq\n"
            f"byte order = 0\n"
        )
    log(f"  → mask written to {mask_out_dir}")

    # ── 5. Append to master CSV ──────────────────────────────────────────
    now_utc = datetime.now(timezone.utc).isoformat()
    csv_rows = [
        {
            "pass_id":          pass_key,
            "processed_at_utc": now_utc,
            "pol_mode":         info["pol_mode"],
            "band":             info["band"],
            "window":           args.window,
            **c,
        }
        for c in clusters
    ]
    start_line, end_line = append_to_master_csv(args.master_csv, csv_rows)
    log(f"  → appended rows {start_line}–{end_line} to {args.master_csv}")

    # ── 6. Verify before deletion ────────────────────────────────────────
    ok = verify_csv_rows(args.master_csv, pass_key, len(csv_rows))
    if not ok:
        log(
            f"[ABORT] {pass_key}: CSV verification FAILED — "
            f"{len(csv_rows)} rows expected but not confirmed. "
            f"Source files NOT deleted. Check {args.master_csv} manually."
        )
        return "verify_failed"
    log(f"  → CSV verification passed ({len(csv_rows)} row(s) confirmed)")

    # ── 7. Manifest (written+fsync'd BEFORE any deletion) ────────────────
    pass_dir = info["pass_dir"]
    candidate_files = [str(f) for f in Path(pass_dir).rglob("*") if f.is_file()]
    manifest_entry = {
        "pass_id":            pass_key,
        "pass_dir":           pass_dir,
        "timestamp_utc":      now_utc,
        "csv_rows_written":   [start_line, end_line],
        "n_clusters":         len(clusters),
        "mask_kept_at":       mask_out_dir,
        "dry_run":            args.dry_run,
        "files_to_delete": [
            {
                "path":       p,
                "size_bytes": os.path.getsize(p),
                "sha1_prefix": quick_hash(p),
            }
            for p in candidate_files
        ],
    }
    write_manifest_entry(args.manifest, manifest_entry)
    log(
        f"  → manifest written ({len(candidate_files)} file(s) recorded)"
        + ("  [DRY RUN — not deleting]" if args.dry_run else "")
    )

    # ── 8. Delete ────────────────────────────────────────────────────────
    deleted = delete_pass_dir(pass_dir, dry_run=args.dry_run)
    total_gb = sum(sz for _, sz in deleted) / 1e9
    verb = "would delete" if args.dry_run else "deleted"
    log(f"  → {verb} {len(deleted)} file(s), {total_gb:.3f} GB")

    return "ok"


# ════════════════════════════════════════════════════════════════════════════
# MAIN LOOP
# ════════════════════════════════════════════════════════════════════════════

def make_logger(log_path: str):
    def log(msg: str):
        line = f"[{datetime.now().isoformat()}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")
    return log


def run_cycle(args, log) -> dict:
    log(f"Scanning {args.root} for SLI passes …")
    passes = discover_sli_passes(args.root)
    log(f"Found {len(passes)} SLI pass(es) with complete channel sets.")

    counts: dict = {}
    for pass_key, info in sorted(passes.items()):
        result = process_one_pass(pass_key, info, args, log)
        counts[result] = counts.get(result, 0) + 1

    log(f"Cycle complete: {counts}")
    return counts


def main():
    ap = argparse.ArgumentParser(
        description="Continuous south-pole-only DFSAR CPR/DOP processing daemon"
    )
    ap.add_argument(
        "--root", required=True,
        help=r"Root folder to scan, e.g. Y:\extracted\sorted\sar",
    )
    ap.add_argument(
        "--master-csv", default="craterx_master_ice_candidates.csv",
        help="Running CSV that all cluster rows from all passes are appended to.",
    )
    ap.add_argument(
        "--mask-dir", default="craterx_masks",
        help="Directory where ice_mask.bin/.hdr are preserved per pass.",
    )
    ap.add_argument(
        "--manifest", default="craterx_deletion_manifest.jsonl",
        help="JSON-Lines audit log of every deletion, written before deletion.",
    )
    ap.add_argument("--log", default="craterx_daemon.log")
    ap.add_argument(
        "--lat-gate", type=float, default=-80.0,
        help="Process only passes with at least one corner lat <= this value (default -80).",
    )
    ap.add_argument(
        "--window", type=int, default=21,
        help="Multi-look boxcar window (default 21, validated on S-band 279415×256 run).",
    )
    ap.add_argument("--cpr-thresh", type=float, default=1.0)
    ap.add_argument("--dop-thresh", type=float, default=0.13)
    ap.add_argument(
        "--min-cluster-px", type=int, default=20,
        help="Minimum connected-pixel cluster size to record (filters single-pixel noise).",
    )
    ap.add_argument(
        "--once", action="store_true",
        help="Run one scan cycle then exit (default: run continuously).",
    )
    ap.add_argument(
        "--interval", type=int, default=600,
        help="Seconds between scan cycles in continuous mode (default 600).",
    )
    ap.add_argument(
        "--dry-run", action="store_true",
        help=(
            "Do everything (including writing the manifest and CSV) EXCEPT "
            "actually deleting files.  Run this first on any new configuration."
        ),
    )
    args = ap.parse_args()

    os.makedirs(args.mask_dir, exist_ok=True)
    log = make_logger(args.log)

    log(
        f"=== craterx_daemon starting ==="
        f"  dry_run={args.dry_run}"
        f"  lat_gate={args.lat_gate}"
        f"  window={args.window}"
        f"  root={args.root}"
    )

    if args.once:
        run_cycle(args, log)
    else:
        while True:
            try:
                run_cycle(args, log)
            except Exception as e:
                log(f"[FATAL] Unhandled exception in run_cycle: {e}")
                traceback.print_exc()
            log(f"Sleeping {args.interval}s …")
            time.sleep(args.interval)


if __name__ == "__main__":
    main()