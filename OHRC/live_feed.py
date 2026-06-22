import os, time, tempfile
import rasterio
from rasterio.enums import Resampling
import matplotlib.pyplot as plt
import numpy as np

# Point to the local temp file where the map is currently being built
TEMP_MAP = os.path.join(tempfile.gettempdir(), "craterx_master_basemap_15m.tif")

def start_feed():
    print("╔══════════════════════════════════════════════╗")
    print("║      CraterX: Live Visual Mosaic Feed        ║")
    print("╚══════════════════════════════════════════════╝")
    print(f"[*] Tapping into active stream: {TEMP_MAP}\n")

    # Turn on Matplotlib's interactive mode
    plt.ion()
    fig, ax = plt.subplots(figsize=(12, 10))
    fig.canvas.manager.set_window_title("CraterX Live Map Feed")
    fig.patch.set_facecolor('#000000') # Hacker black background
    ax.axis('off')
    
    im = None

    while True:
        if os.path.exists(TEMP_MAP):
            try:
                # Open in Read-Only mode so we don't block the main script from writing
                with rasterio.open(TEMP_MAP, 'r') as src:
                    # Pull the image at 2% scale (super fast, low RAM)
                    scale = 0.02
                    out_shape = (int(src.height * scale), int(src.width * scale))
                    
                    data = src.read(
                        1, 
                        out_shape=out_shape, 
                        resampling=Resampling.nearest
                    )
                    
                    # Update the visual frame
                    if im is None:
                        # First frame setup
                        im = ax.imshow(data, cmap='gray', vmin=0, vmax=255)
                    else:
                        # Instantly swap the pixel data for the next frame
                        im.set_data(data)
                    
                    ax.set_title(f"Live Optical Basemap Link | Updates: {time.strftime('%H:%M:%S')}", color='#00FF00')
                    
                    fig.canvas.draw()
                    fig.canvas.flush_events()
                    
            except Exception as e:
                # The main script might be locking the file for a split second, just ignore and retry
                pass
                
        # Wait 10 seconds before pulling the next frame to keep CPU usage near zero
        time.sleep(10)

if __name__ == '__main__':
    start_feed()