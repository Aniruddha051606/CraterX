import os, sys, time, argparse, glob, tempfile, shutil, gc
import numpy as np
import torch
import rasterio
from rasterio.transform import from_origin

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_analysis import analyse_chunk
from georef import build_transform_and_crs

# ── fixed image dimensions for all standard OHRC south-polar images ────────
LINES   = 101_075
SAMPLES = 12_000

# TURBO TWEAK 1: Push VRAM usage to ~3.2GB to halve the loop overhead
TURBO_CHUNK_H = 3000 

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"[device] {DEVICE.upper()}", flush=True)
if DEVICE == 'cuda':
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / 1e9
    print(f"[vram]   {vram_gb:.1f} GB  —  chunk_h={TURBO_CHUNK_H}  "
          f"(peak ~{TURBO_CHUNK_H * 12000 * 4 * 22 / 1e9:.2f} GB per chunk)", flush=True)


def find_geo_csv(img_path: str) -> str | None:
    date_dir = os.path.dirname(img_path)
    date     = os.path.basename(date_dir)
    root = os.path.normpath(os.path.join(date_dir, '..', '..', '..'))
    pattern = os.path.join(root, "geometry", "calibrated", date, "*.csv")
    hits = glob.glob(pattern)
    return hits[0] if hits else None


def process_ohrc_image(img_path, geo_csv_path, out_dir,
                       chunk_h=TURBO_CHUNK_H, device=DEVICE, verbose=True):
    os.makedirs(out_dir, exist_ok=True)
    img_name = os.path.splitext(os.path.basename(img_path))[0]
    log = (lambda m: print(f"  {m}", flush=True)) if verbose else (lambda m: None)

    local_tmp = os.path.join(tempfile.gettempdir(), "craterx_tmp")
    os.makedirs(local_tmp, exist_ok=True)

    if geo_csv_path and os.path.exists(geo_csv_path):
        log(f"Georef from: {os.path.basename(geo_csv_path)}")
        try:
            transform, crs = build_transform_and_crs(geo_csv_path, LINES, SAMPLES)
            crs_wkt = crs.to_wkt()
        except Exception as e:
            log(f"WARNING: georef failed ({e}) — using pixel coords")
            transform = from_origin(0, 0, 0.22, 0.22)
            crs_wkt = None
    else:
        log("No geometry CSV — using pixel coords (no CRS)")
        transform = from_origin(0, 0, 0.22, 0.22)
        crs_wkt = None

    layers   = ['psr_mask', 'slope_proxy', 'crater_rims', 'boulders', 'landing_score']
    src_keys = ['psr',      'slope',       'rims',        'boulders', 'score']
    dtypes   = [rasterio.uint8, rasterio.float32, rasterio.float32,
                rasterio.float32, rasterio.float32]

    # TURBO TWEAK 3: Swapped slow LZW for ultra-fast Deflate compression
    common = dict(
        driver='GTiff', height=LINES, width=SAMPLES, count=1,
        transform=transform, compress='deflate', zlevel=1, 
        tiled=True, blockxsize=512, blockysize=512,
    )
    if crs_wkt:
        common['crs'] = crs_wkt

    writers  = []
    transfer_list = []
    for layer, dtype in zip(layers, dtypes):
        tmp_p = os.path.join(local_tmp, f"{img_name}__{layer}.tif")
        fin_p = os.path.join(out_dir, f"{img_name}__{layer}.tif")
        writers.append(rasterio.open(tmp_p, 'w', dtype=dtype, **common))
        transfer_list.append((tmp_p, fin_p))

    log(f"Streaming {os.path.basename(img_path)} sequentially from Y:...")
    t0             = time.perf_counter()
    total_psr_px   = 0
    slope_means    = []
    score_means    = []
    total_boulders = 0

    try:
        with open(img_path, 'rb') as f_in:
            for start in range(0, LINES, chunk_h):
                end = min(start + chunk_h, LINES)
                lines_to_read = end - start
                
                chunk_bytes = f_in.read(lines_to_read * SAMPLES)
                if not chunk_bytes:
                    break
                
                actual_lines = len(chunk_bytes) // SAMPLES
                if actual_lines == 0:
                    break
                
                end = start + actual_lines
                chunk = np.frombuffer(chunk_bytes[:actual_lines * SAMPLES], dtype=np.uint8).reshape((actual_lines, SAMPLES))

                try:
                    # TURBO TWEAK 2: Hardware acceleration flags
                    with torch.inference_mode():
                        results = analyse_chunk(chunk, device)
                except torch.cuda.OutOfMemoryError:
                    log(f"[OOM] falling back to CPU for lines {start}-{end}")
                    torch.cuda.empty_cache()
                    results = analyse_chunk(chunk, 'cpu')

                window = ((start, end), (0, SAMPLES))
                for dst, key in zip(writers, src_keys):
                    dst.write(results[key], 1, window=window)

                # TURBO TWEAK 4: Removed thermal sleep

                total_psr_px   += int((results['psr'] > 0).sum())
                slope_means.append(float(results['slope'].mean()))
                score_means.append(float(results['score'].mean()))
                total_boulders += int((results['boulders'] > 0.5).sum())

                pct = end / LINES * 100
                log(f"  {pct:5.1f}%  lines {start:6d}-{end:6d}  [{time.perf_counter()-t0:.0f}s]")

    finally:
        for dst in writers:
            dst.close()
        gc.collect()

    log("Moving finished GeoTIFFs from local temp to Y: drive...")
    final_paths = []
    for tmp_p, fin_p in transfer_list:
        if os.path.exists(tmp_p):
            shutil.move(tmp_p, fin_p)
            final_paths.append(fin_p)

    elapsed   = time.perf_counter() - t0
    total_px  = LINES * SAMPLES
    stats = {
        'img':              img_name,
        'elapsed_s':        round(elapsed, 1),
        'psr_fraction':     round(total_psr_px / total_px, 4),
        'mean_slope_dn_px': round(float(np.mean(slope_means)), 3),
        'mean_score':       round(float(np.mean(score_means)), 4),
        'boulder_count_px': total_boulders,
        'out_dir':          out_dir,
    }
    log(f"Done in {stats['elapsed_s']}s  |  PSR={stats['psr_fraction']:.1%}  "
        f"|  score={stats['mean_score']:.3f}  |  boulders≈{stats['boulder_count_px']:,}")
    return stats, final_paths


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Process one OHRC image')
    parser.add_argument('--img', required=True)
    parser.add_argument('--geo', default=None)
    parser.add_argument('--out', default=None)
    args = parser.parse_args()

    geo = args.geo or find_geo_csv(args.img)
    out = args.out or os.path.join(
        os.path.dirname(args.img).replace('data', 'processed')
    )

    print(f"\n[*] img : {args.img}")
    print(f"[*] geo : {geo or 'not found'}")
    print(f"[*] out : {out}\n")

    stats, paths = process_ohrc_image(args.img, geo, out)

    print("\n=== Output files ===")
    for p in paths:
        print(f"  {os.path.basename(p):55s}  {os.path.getsize(p)/1e6:6.1f} MB")
    print("\n=== Stats ===")
    for k, v in stats.items():
        print(f"  {k:25s}: {v}")