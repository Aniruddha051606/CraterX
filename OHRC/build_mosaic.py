import os, sys, glob, time, argparse, math
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds
from rasterio.windows import Window

sys.path.insert(0, os.path.dirname(__file__))
from georef import MOON_SP_SOUTH

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
PROC_ROOT = r"Y:\extracted\ohrc\processed"
MOSAIC_DIR = r"Y:\extracted\ohrc\mosaic"
LAYERS = ['psr_mask', 'slope_proxy', 'crater_rims', 'boulders', 'landing_score']
HISTORY_FILE = os.path.join(MOSAIC_DIR, "mosaic_history.txt")

# THE MASTER CANVAS: 800km x 800km centered exactly on the Lunar South Pole.
# This safely covers everything south of ~83° Latitude.
MIN_X, MAX_X = -400_000, 400_000
MIN_Y, MAX_Y = -400_000, 400_000

def get_history():
    if not os.path.exists(HISTORY_FILE): return set()
    with open(HISTORY_FILE, 'r') as f:
        return set(line.strip() for line in f.readlines())

def mark_history(filename):
    with open(HISTORY_FILE, 'a') as f:
        f.write(f"{filename}\n")

def build_mosaic_layer(layer: str, resolution_m: float, proc_root: str, mosaic_dir: str, history: set):
    os.makedirs(mosaic_dir, exist_ok=True)
    pattern = os.path.join(proc_root, "*", f"*__{layer}.tif")
    all_tifs = sorted(glob.glob(pattern))

    # FILTER: Only process brand new images that aren't in the mosaic yet
    new_tifs = [p for p in all_tifs if os.path.basename(p) not in history]

    if not new_tifs:
        print(f"  [✓] Layer '{layer}' is fully up to date. Skipping.")
        return None

    print(f"\n  Layer: {layer} | New TIFFs to Inject: {len(new_tifs)}")

    # 1. Establish the Master Canvas Grid
    width  = int((MAX_X - MIN_X) / resolution_m)
    height = int((MAX_Y - MIN_Y) / resolution_m)
    out_transform = from_bounds(MIN_X, MIN_Y, MAX_X, MAX_Y, width, height)
    crs_wkt = MOON_SP_SOUTH.to_wkt()

    is_psr = (layer == 'psr_mask')
    dtype = rasterio.uint8 if is_psr else rasterio.float32
    nodata = 0 if is_psr else np.nan

    out_name = f"south_pole__{layer}__{int(resolution_m)}m.tif"
    final_out_path = os.path.join(mosaic_dir, out_name)

    # 2. Create the blank shell ONLY if it doesn't exist yet
    if not os.path.exists(final_out_path):
        print(f"  [*] Initializing Master Canvas: {width} × {height} px...")
        with rasterio.open(final_out_path, 'w', driver='GTiff', height=height, width=width,
                           count=1, dtype=dtype, crs=crs_wkt, transform=out_transform,
                           nodata=nodata, compress='deflate', zlevel=3, tiled=True, 
                           blockxsize=512, blockysize=512) as dst:
            pass 

    # 3. Stream NEW data into the Master Canvas
    t0 = time.perf_counter()
    with rasterio.open(final_out_path, 'r+') as dst:
        for i, p in enumerate(new_tifs):
            filename = os.path.basename(p)
            print(f"    [{i+1}/{len(new_tifs)}] Injecting {filename}", end=' ', flush=True)
            
            try:
                with rasterio.open(p) as src:
                    if src.crs is None: 
                        print("✗ (No CRS)")
                        continue
                    b = src.bounds
                    src_trans = src.transform
                    src_crs = src.crs

                window = rasterio.windows.from_bounds(b.left, b.bottom, b.right, b.top, out_transform)
                col_off = max(0, math.floor(window.col_off))
                row_off = max(0, math.floor(window.row_off))
                win_w = min(width - col_off, math.ceil(window.col_off + window.width) - col_off)
                win_h = min(height - row_off, math.ceil(window.row_off + window.height) - row_off)
                
                if win_w <= 0 or win_h <= 0:
                    print("✗ (Out of bounds)")
                    mark_history(filename) # Mark it so we don't keep retrying bad data
                    continue

                safe_win = Window(col_off, row_off, win_w, win_h)
                win_transform = dst.window_transform(safe_win)

                temp_dest = np.full((win_h, win_w), nodata, dtype=dtype)
                
                with rasterio.open(p) as src:
                    reproject(source=rasterio.band(src, 1), 
                              destination=temp_dest, 
                              src_transform=src_trans, 
                              src_crs=src_crs, 
                              dst_transform=win_transform, 
                              dst_crs=crs_wkt, 
                              resampling=Resampling.nearest, 
                              src_nodata=nodata, 
                              dst_nodata=nodata)
                
                try: current_map = dst.read(1, window=safe_win)
                except: current_map = np.full((win_h, win_w), nodata, dtype=dtype)

                if is_psr:
                    blended = np.maximum(current_map, temp_dest)
                else:
                    blended = np.where(np.isnan(current_map), temp_dest, 
                                       np.maximum(np.nan_to_num(current_map, nan=-np.inf), 
                                                  np.nan_to_num(temp_dest, nan=-np.inf)))
                    blended = np.where(blended == -np.inf, np.nan, blended)

                dst.write(blended.astype(dtype), 1, window=safe_win)
                print(f"✓")
                
                # Mark file as successfully injected into the master map
                mark_history(filename)
                
                # --- AUTO-PURGE TO SAVE SERVER DISK SPACE ---
                try: os.remove(p)
                except Exception: pass
                
            except Exception as e:
                print(f"✗ ({e})")
                mark_history(filename) # Mark failed files so they don't block the loop forever

    elapsed = time.perf_counter() - t0
    sz_mb = os.path.getsize(final_out_path) / 1e6
    print(f"  [+] Layer updated: {final_out_path} ({sz_mb:.0f} MB) in {elapsed:.0f}s")
    return final_out_path

def make_preview_png(mosaic_dir: str, resolution_m: float):
    try:
        import matplotlib.pyplot as plt
    except ImportError: return

    def load(layer):
        path = os.path.join(mosaic_dir, f"south_pole__{layer}__{int(resolution_m)}m.tif")
        if not os.path.exists(path): return None
        with rasterio.open(path) as src: return src.read(1)

    score, psr, rims = load('landing_score'), load('psr_mask'), load('crater_rims')
    if score is None: return

    def norm(arr):
        if arr is None: return np.zeros_like(score)
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0: return np.zeros_like(score)
        lo, hi = np.nanpercentile(valid, [2, 98])
        return np.clip((arr - lo) / (hi - lo + 1e-8), 0, 1)

    rgb = np.stack([norm(score), norm(rims), (psr > 0).astype(float) if psr is not None else np.zeros_like(score)], axis=2)
    step = max(1, rgb.shape[0] // 1500)
    
    plt.figure(figsize=(10, 10), facecolor='#0a0a0a')
    plt.imshow(rgb[::step, ::step], origin='upper')
    plt.axis('off')
    plt.title(f'South Pole False Color (R=Score, G=Rims, B=PSR)', color='white')
    
    out = os.path.join(mosaic_dir, f"south_pole_preview_{int(resolution_m)}m.png")
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0a0a0a')
    plt.close()
    print(f"\n  [+] Live Preview updated: {out}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Continuous Integration Mosaic Builder')
    parser.add_argument('--resolution', type=float, default=15.0)
    args = parser.parse_args()

    print(f"\n{'='*60}\n  CraterX Continuous Mosaic Engine\n  Resolution : {args.resolution}m/px\n{'='*60}\n")
    
    history = get_history()
    
    for layer in LAYERS:
        build_mosaic_layer(layer, args.resolution, PROC_ROOT, MOSAIC_DIR, history)
        
    make_preview_png(MOSAIC_DIR, args.resolution)