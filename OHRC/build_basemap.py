import os, sys, glob, math, tempfile, shutil
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds
from rasterio.windows import Window

sys.path.insert(0, os.path.dirname(__file__))
from georef import MOON_SP_SOUTH, build_transform_and_crs

OHRC_ROOT  = r"Y:\extracted\ohrc\data\calibrated"
MOSAIC_DIR = r"Y:\extracted\ohrc\mosaic"
RESOLUTION = 15.0  # 15m/px creates a highly detailed but storage-safe basemap

SAMPLES = 12_000

def main():
    os.makedirs(MOSAIC_DIR, exist_ok=True)
    img_paths = sorted(glob.glob(os.path.join(OHRC_ROOT, "*", "*.img")))
    
    min_x, max_x, min_y, max_y = float('inf'), float('-inf'), float('inf'), float('-inf')
    valid_images = []
    print("[*] Scanning image geometries...")
    for img_path in img_paths:
        date = os.path.basename(os.path.dirname(img_path))
        geo_csvs = glob.glob(os.path.join(OHRC_ROOT.replace('data', 'geometry'), date, "*.csv"))
        if not geo_csvs: continue
        
        file_size = os.path.getsize(img_path)
        actual_lines = file_size // SAMPLES
        
        try:
            st, _ = build_transform_and_crs(geo_csvs[0], actual_lines, SAMPLES)
            left, right = st.c, st.c + (SAMPLES * st.a)
            top, bottom = st.f, st.f + (actual_lines * st.e)
            
            b_min_x, b_max_x = min(left, right), max(left, right)
            b_min_y, b_max_y = min(top, bottom), max(top, bottom)
            
            min_x, max_x = min(min_x, b_min_x), max(max_x, b_max_x)
            min_y, max_y = min(min_y, b_min_y), max(max_y, b_max_y)
            
            valid_bytes = actual_lines * SAMPLES
            valid_images.append((img_path, st, (b_min_x, b_min_y, b_max_x, b_max_y), actual_lines, valid_bytes))
        except: pass

    if not valid_images:
        print("[!] No valid images found.")
        return

    min_x -= 5000; max_x += 5000
    min_y -= 5000; max_y += 5000
    width = int((max_x - min_x) / RESOLUTION)
    height = int((max_y - min_y) / RESOLUTION)
    out_transform = from_bounds(min_x, min_y, max_x, max_y, width, height)
    crs_wkt = MOON_SP_SOUTH.to_wkt()

    out_path = os.path.join(MOSAIC_DIR, f"south_pole__original_ohrc__{int(RESOLUTION)}m.tif")
    local_out_path = os.path.join(tempfile.gettempdir(), f"craterx_master_basemap_{int(RESOLUTION)}m.tif")
    
    print(f"[*] Creating target map: {width} x {height} pixels...")
    print(f"[*] Memory strategy: Local NVMe Spooling & SMB Chunking")
    
    if os.path.exists(local_out_path):
        try: os.remove(local_out_path)
        except: pass

    with rasterio.open(local_out_path, 'w', driver='GTiff', height=height, width=width,
                       count=1, dtype=rasterio.uint8, crs=crs_wkt, transform=out_transform,
                       compress='deflate', zlevel=3, tiled=True, blockxsize=1024, blockysize=1024) as dst:
        pass 

    with rasterio.open(local_out_path, 'r+') as dst:
        for i, (img_path, src_transform, bounds, actual_lines, valid_bytes) in enumerate(valid_images):
            print(f"  [{i+1}/{len(valid_images)}] Merging {os.path.basename(img_path)}...")
            
            b_min_x, b_min_y, b_max_x, b_max_y = bounds
            window = rasterio.windows.from_bounds(b_min_x, b_min_y, b_max_x, b_max_y, out_transform)
            
            col_off = max(0, math.floor(window.col_off))
            row_off = max(0, math.floor(window.row_off))
            win_width = min(width - col_off, math.ceil(window.col_off + window.width) - col_off)
            win_height = min(height - row_off, math.ceil(window.row_off + window.height) - row_off)
            
            safe_window = Window(col_off, row_off, win_width, win_height)
            win_transform = dst.window_transform(safe_window)
            
            # --- SMB CHUNKED READ FIX ---
            # Pre-allocate array and sip from the network in 50MB chunks
            raw_data = np.empty((actual_lines, SAMPLES), dtype=np.uint8)
            flat_view = raw_data.ravel()
            
            with open(img_path, 'rb') as f:
                bytes_left = valid_bytes
                offset = 0
                chunk_size = 50 * 1024 * 1024  # 50 MB chunks
                
                while bytes_left > 0:
                    chunk = f.read(min(chunk_size, bytes_left))
                    if not chunk: 
                        break
                    size = len(chunk)
                    flat_view[offset:offset+size] = np.frombuffer(chunk, dtype=np.uint8)
                    offset += size
                    bytes_left -= size
            # -----------------------------
            
            temp_dest = np.zeros((win_height, win_width), dtype=np.uint8)
            
            reproject(source=raw_data, destination=temp_dest, src_transform=src_transform, 
                      src_crs=crs_wkt, dst_transform=win_transform, dst_crs=crs_wkt, 
                      resampling=Resampling.average)
            
            try:
                current_map = dst.read(1, window=safe_window)
            except Exception:
                current_map = np.zeros((win_height, win_width), dtype=np.uint8)

            dst.write(np.maximum(current_map, temp_dest), 1, window=safe_window)

    print(f"\n[*] Transferring completed master map to Y: drive...")
    shutil.move(local_out_path, out_path)
    print(f"[+] Basemap saved: {out_path}")

if __name__ == '__main__':
    main()