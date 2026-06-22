"""
tmc_dem_generator.py (v2.1) — Ultra-Fast CUDA Stereo DEM Forge

Upgrades:
  - Dynamic View Parser: Auto-detects both CH-1 (fcf/acf) and CH-2 (fca/aca) conventions.
  - Orbital Time-Delta Matcher: Connects Fore/Aft images physically taken within 120s of each other.
  - 100% GPU-Accelerated: PyTorch Cost-Volume Matcher in FP16 precision.
  - Safe Crop Mechanics: Prevents crashes if ISRO cut the Fore/Aft image shapes slightly differently.
"""

import os
import glob
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
import rasterio
from datetime import datetime

# --------------------------------------------------------------------------
# HARDWARE & PATH CONFIGURATION 
# --------------------------------------------------------------------------
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

TMC_DIR = r"Y:\extracted\sorted\tmc" 
DEM_OUT_DIR = r"Y:\extracted\sorted\tmc\dem_processed"

# Memory protection limits for RTX 3050 6GB
CHUNK_H = 2000  
MAX_DISPARITY = 64  
WINDOW_SIZE = 7     

def parse_isro_time(filename):
    """Extracts and parses the precise orbital timestamp from ISRO nomenclature."""
    parts = filename.split('_')
    if len(parts) > 3:
        ts_str = parts[3] 
        # Target the YYYYMMDDTHHMMSS sequence
        if len(ts_str) >= 15:
            try:
                return datetime.strptime(ts_str[:15], "%Y%m%dT%H%M%S")
            except Exception:
                pass
    return None

def cuda_stereo_matcher(fore_chunk: np.ndarray, aft_chunk: np.ndarray, d_max: int, win_size: int) -> np.ndarray:
    """Computes stereoscopic parallax completely on the GPU."""
    t_fore = torch.from_numpy(fore_chunk.copy()).float().to(DEVICE)
    t_aft = torch.from_numpy(aft_chunk.copy()).float().to(DEVICE)
    
    # Strip negative no-data and dynamically normalize
    t_fore = torch.clamp(t_fore, min=0)
    t_aft = torch.clamp(t_aft, min=0)
    t_fore = t_fore / (t_fore.max() + 1e-5)
    t_aft = t_aft / (t_aft.max() + 1e-5)
    
    H, W = t_fore.shape
    pad = win_size // 2
    
    img_f = t_fore.unsqueeze(0).unsqueeze(0)
    img_a = t_aft.unsqueeze(0).unsqueeze(0)
    
    cost_volume = torch.zeros((d_max, H, W), device=DEVICE, dtype=torch.float16)
    kernel = torch.ones((1, 1, win_size, win_size), device=DEVICE, dtype=torch.float32) / (win_size ** 2)
    
    with autocast():
        for d in range(d_max):
            if d == 0:
                diff = torch.abs(img_f - img_a)
            else:
                shifted_a = F.pad(img_a[:, :, :, d:], (0, d, 0, 0), mode='replicate')
                diff = torch.abs(img_f - shifted_a)
            
            cost_smooth = F.conv2d(diff, kernel, padding=pad)
            cost_volume[d] = cost_smooth.squeeze(0).squeeze(0).half()
            
        disparity_map = torch.argmin(cost_volume, dim=0).float()
        
        # Smooth spatial noise
        disparity_map = disparity_map.unsqueeze(0).unsqueeze(0)
        disparity_smooth = F.avg_pool2d(disparity_map, kernel_size=3, stride=1, padding=1)
        
    if DEVICE == 'cuda':
        torch.cuda.synchronize()
        
    out_np = disparity_smooth.squeeze().cpu().numpy()
    
    del t_fore, t_aft, img_f, img_a, cost_volume, kernel, disparity_map, disparity_smooth
    torch.cuda.empty_cache()
    
    return out_np

def generate_dem(fore_path, aft_path, out_path):
    t0 = time.perf_counter()
    print(f"\n[>] Processing Stereo Pair:\n    Fore: {os.path.basename(fore_path)}\n    Aft:  {os.path.basename(aft_path)}")
    
    with rasterio.open(fore_path) as src_f, rasterio.open(aft_path) as src_a:
        meta = src_f.meta.copy()
        
        # Safe Crop Mechanic: Ensure differing image dimensions don't crash the GPU
        H = min(src_f.height, src_a.height)
        W = min(src_f.width, src_a.width)
        
        dem_full = np.zeros((H, W), dtype=np.float32)
        
        for y0 in range(0, H, CHUNK_H):
            y1 = min(y0 + CHUNK_H, H)
            current_h = y1 - y0
            
            read_win = rasterio.windows.Window(0, y0, W, current_h)
            chunk_f = src_f.read(1, window=read_win)
            chunk_a = src_a.read(1, window=read_win)
            
            dem_chunk = cuda_stereo_matcher(chunk_f, chunk_a, MAX_DISPARITY, WINDOW_SIZE)
            dem_full[y0:y1, :] = dem_chunk
            
            print(f"    [*] Progress: {y1}/{H} rows completed.")

        meta.update(dtype=rasterio.float32, count=1, driver='GTiff', height=H, width=W)
        with rasterio.open(out_path, 'w', **meta) as dst:
            dst.write(dem_full, 1)
            
    print(f"    [+] 3D DEM Map Exported successfully: {out_path}")
    print(f"    [*] Processing Time: {time.perf_counter() - t0:.1f} seconds")

def main():
    print("╔══════════════════════════════════════════════╗")
    print("║ CraterX: Pure CUDA TMC Stereo DEM Engine     ║")
    print(f"║ TARGET ENGINE: {DEVICE.upper()} Acceleration Active ║")
    print("╚══════════════════════════════════════════════╝")
    
    if not os.path.exists(TMC_DIR):
        print(f"[!] Critical Failure: Target path not found: {TMC_DIR}")
        return

    os.makedirs(DEM_OUT_DIR, exist_ok=True)
    
    all_imgs = glob.glob(os.path.join(TMC_DIR, "**", "*.img"), recursive=True)
    
    fore_files = []
    aft_files = []
    
    # Isolate Fore and Aft images based on internal camera syntax
    for f in all_imgs:
        filename = os.path.basename(f).lower()
        parts = filename.split('_')
        
        if len(parts) >= 4 and 'tmc' in parts[1]:
            view_code = parts[2] # Isolates 'ncf', 'fcf', 'acf', 'nca', 'fca', 'aca'
            if view_code.startswith('f'):
                fore_files.append(f)
            elif view_code.startswith('a'):
                aft_files.append(f)

    if not fore_files or not aft_files:
        print("[-] Mapping halted: Found images, but could not identify separate Fore/Aft pairs.")
        return

    print(f"[*] Identified {len(fore_files)} Fore images and {len(aft_files)} Aft images.")
    print(f"[*] Initiating Orbital Time-Delta Matcher...")
    
    # The Orbital Matcher Engine
    for fore_path in fore_files:
        fore_time = parse_isro_time(os.path.basename(fore_path))
        if not fore_time:
            continue
            
        best_aft = None
        min_diff = float('inf')
        
        for aft_path in aft_files:
            aft_time = parse_isro_time(os.path.basename(aft_path))
            if not aft_time:
                continue
                
            diff_seconds = abs((fore_time - aft_time).total_seconds())
            
            # The satellite takes ~60s to pitch 52 degrees from Fore to Aft lens
            if diff_seconds < 120 and diff_seconds < min_diff:
                min_diff = diff_seconds
                best_aft = aft_path
                
        if best_aft:
            fore_id = os.path.basename(fore_path).split('_')[3]
            out_filename = f"TMC_DEM_3D_{fore_id}.tif"
            out_path = os.path.join(DEM_OUT_DIR, out_filename)
            
            if os.path.exists(out_path):
                print(f"    [~] Skipping {out_filename} (Already processed).")
                continue
                
            generate_dem(fore_path, best_aft, out_path)
            aft_files.remove(best_aft) # Remove matched Aft image from pool to prevent double-matching
        else:
            print(f"[WARN] No Aft image found within 120s orbit window for Fore image: {os.path.basename(fore_path)}")

if __name__ == '__main__':
    main()