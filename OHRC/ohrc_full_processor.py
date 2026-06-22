import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import rasterio
from rasterio.transform import from_origin

# --- CONFIGURATION ---
IMG_PATH = r"Y:\extracted\ohrc\data\calibrated\20251010\ch2_ohr_ncp_20251010T0942085687_d_img_d18.img"
OUT_DIR = r"Y:\extracted\ohrc\processed\20251010"
os.makedirs(OUT_DIR, exist_ok=True)

LINES = 101075
SAMPLES = 12000
CHUNK_SIZE = 10000 
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def create_sobel_kernels(device):
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=device)
    ky = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], device=device)
    return kx.view(1, 1, 3, 3), ky.view(1, 1, 3, 3)

def main():
    print(f"[*] Starting Full Image Processing on {DEVICE.upper()}...")
    
    img_mmap = np.memmap(IMG_PATH, dtype=np.uint8, mode='r', shape=(LINES, SAMPLES))
    kx, ky = create_sobel_kernels(DEVICE)
    
    psr_out_path = os.path.join(OUT_DIR, "psr_mask.tif")
    slope_out_path = os.path.join(OUT_DIR, "slope_proxy.tif")
    
    # We will add true georeferencing later using the CSV. 
    # For now, we write a dummy transform just to get the TIFFs generated.
    transform = from_origin(0, 0, 0.22, 0.22) 
    
    # Setup Rasterio writers
    kwargs_psr = {'driver': 'GTiff', 'height': LINES, 'width': SAMPLES, 'count': 1, 'dtype': rasterio.uint8, 'transform': transform}
    kwargs_slope = {'driver': 'GTiff', 'height': LINES, 'width': SAMPLES, 'count': 1, 'dtype': rasterio.float32, 'transform': transform}
    
    t0 = time.perf_counter()
    
    with rasterio.open(psr_out_path, 'w', **kwargs_psr) as dst_psr, \
         rasterio.open(slope_out_path, 'w', **kwargs_slope) as dst_slope:
        
        for start_line in range(0, LINES, CHUNK_SIZE):
            end_line = min(start_line + CHUNK_SIZE, LINES)
            current_chunk_h = end_line - start_line
            
            print(f"[*] Processing lines {start_line} to {end_line} ({(start_line/LINES)*100:.1f}%)")
            
            # Read chunk from LAN
            chunk_np = img_mmap[start_line:end_line, :]
            
            # Move to GPU
            chunk_tensor = torch.from_numpy(chunk_np.copy()).float().to(DEVICE)
            chunk_tensor = chunk_tensor.unsqueeze(0).unsqueeze(0)
            
            # PSR Mask (Output as 0 or 255 for standard imaging)
            psr_mask = (chunk_tensor < 15).float() * 255
            
            # Slope
            grad_x = F.conv2d(chunk_tensor, kx, padding=1)
            grad_y = F.conv2d(chunk_tensor, ky, padding=1)
            slope_magnitude = torch.sqrt(grad_x**2 + grad_y**2)
            
            # Move back to CPU and write to disk
            dst_psr.write(psr_mask.squeeze().cpu().numpy().astype(np.uint8), 1, window=((start_line, end_line), (0, SAMPLES)))
            dst_slope.write(slope_magnitude.squeeze().cpu().numpy().astype(np.float32), 1, window=((start_line, end_line), (0, SAMPLES)))
            
            torch.cuda.synchronize()

    t1 = time.perf_counter()
    print(f"[+] Full 1.2GB image processed and saved to TIFF in {t1 - t0:.2f} seconds!")

if __name__ == "__main__":
    main()
    