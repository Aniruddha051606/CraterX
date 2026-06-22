"""
install_deps.py — Install all Python dependencies for the CraterX OHRC pipeline.
Run this once on your Windows laptop before anything else.
"""

import subprocess, sys

PACKAGES = [
    # Already confirmed working:
    "torch",              # GPU compute
    "numpy",
    "matplotlib",
    "rasterio",           # GeoTIFF I/O
    # New requirements:
    "pyproj",             # Coordinate transforms (Polar Stereographic)
    "pandas",             # CSV parsing
    "scipy",              # maximum_filter for landing site detection
    "tqdm",               # progress bars
    "Pillow",             # PNG export
]

print("Installing CraterX pipeline dependencies...\n")
for pkg in PACKAGES:
    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", pkg, "-q"],
        capture_output=True, text=True
    )
    status = "✓" if result.returncode == 0 else "✗"
    print(f"  {status} {pkg}")
    if result.returncode != 0:
        print(f"      {result.stderr.strip()[:200]}")

# Verify CUDA
print("\nVerifying CUDA...")
import torch
print(f"  CUDA available : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  GPU            : {torch.cuda.get_device_name(0)}")
    print(f"  VRAM           : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

print("\nAll done. You can now run the pipeline.")
