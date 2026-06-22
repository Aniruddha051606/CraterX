import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

# --- CONFIGURATION ---
IMG_PATH = r"Y:\extracted\ohrc\data\calibrated\20251010\ch2_ohr_ncp_20251010T0942085687_d_img_d18.img"
LINES = 101075
SAMPLES = 12000
CHUNK_SIZE = 10000  # Lines per chunk to stay safely under 6GB VRAM
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def create_sobel_kernels(device):
    """Creates X and Y edge detection filters for the GPU."""
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], device=device)
    ky = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], device=device)
    # Reshape for PyTorch conv2d: [out_channels, in_channels, kernel_H, kernel_W]
    return kx.view(1, 1, 3, 3), ky.view(1, 1, 3, 3)

def process_chunk(tensor_chunk, kx, ky):
    """Runs algorithms on a single GPU chunk."""
    # 1. PSR Detection (Shadow mapping)
    # Sun elevation is -0.77 deg. True shadows will be very dark (DN < 15).
    psr_mask = (tensor_chunk < 15).float()
    
    # 2. Slope & Crater Rim Proxy (Gradient Magnitude)
    # Highlights steep terrain, crater rims, and large boulders.
    grad_x = F.conv2d(tensor_chunk, kx, padding=1)
    grad_y = F.conv2d(tensor_chunk, ky, padding=1)
    slope_magnitude = torch.sqrt(grad_x**2 + grad_y**2)
    
    # Normalize the slope map for visualization
    slope_norm = slope_magnitude / slope_magnitude.max()
    
    return psr_mask.squeeze().cpu().numpy(), slope_norm.squeeze().cpu().numpy()

def main():
    print(f"[*] Initializing pipeline on {DEVICE.upper()}...")
    
    # 1. Memory-map the raw binary image (Zero RAM overhead)
    print(f"[*] Memory-mapping {IMG_PATH}...")
    img_mmap = np.memmap(IMG_PATH, dtype=np.uint8, mode='r', shape=(LINES, SAMPLES))
    
    kx, ky = create_sobel_kernels(DEVICE)
    
    # 2. Extract a 10,000-line slice from the middle of the image
    start_line = 50000
    end_line = start_line + CHUNK_SIZE
    print(f"[*] Extracting slice: lines {start_line} to {end_line}...")
    chunk_np = img_mmap[start_line:end_line, :]
    
    # 3. Transfer to GPU
    t0 = time.perf_counter()
    chunk_tensor = torch.from_numpy(chunk_np.copy()).float().to(DEVICE)
    chunk_tensor = chunk_tensor.unsqueeze(0).unsqueeze(0) # Shape: [1, 1, H, W]
    
    print("[*] Running GPU algorithms (PSR Thresholding & Slope Estimation)...")
    psr_np, slope_np = process_chunk(chunk_tensor, kx, ky)
    
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    print(f"[+] GPU processing completed in {t1 - t0:.4f} seconds.")
    
    # 4. Visualization
    print("[*] Generating preview rendering...")
    fig, ax = plt.subplots(1, 3, figsize=(18, 10))
    
    # Downsample by a factor of 5 just to render the plot faster on Windows
    step = 5 
    ax[0].imshow(chunk_np[::step, ::step], cmap='gray', vmin=0, vmax=255)
    ax[0].set_title("Original OHRC (25cm/px)")
    ax[0].axis('off')
    
    ax[1].imshow(psr_np[::step, ::step], cmap='magma')
    ax[1].set_title("PSR / Deep Shadow Mask")
    ax[1].axis('off')
    
    ax[2].imshow(slope_np[::step, ::step], cmap='inferno', vmin=0, vmax=0.3)
    ax[2].set_title("Slope Proxy (Crater Rims)")
    ax[2].axis('off')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()