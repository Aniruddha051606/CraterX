import os, sys, glob, time, csv, re, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from process_image import process_ohrc_image, find_geo_csv, DEVICE

# --- CONFIGURATION ---
OHRC_ROOT = r"Y:\extracted\ohrc\data\calibrated"
PROC_ROOT = r"Y:\extracted\ohrc\processed\calibrated"
CSV_DATABASE = r"Y:\extracted\ohrc\ohrc_master_index.csv"
HISTORY_LOG = r"Y:\extracted\ohrc\processed_history.txt"

def extract_value(pattern, text):
    match = re.search(pattern, text, re.IGNORECASE)
    return match.group(1) if match else "N/A"

def save_metadata(xml_path):
    """Extracts the vital metadata so we can safely delete the raw image."""
    try:
        with open(xml_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        img_name = os.path.basename(xml_path).replace('.xml', '.img')
        date = os.path.basename(os.path.dirname(xml_path))
        
        lines = extract_value(r'<axis_name>Line</axis_name>\s*<elements>(\d+)</elements>', content)
        samples = extract_value(r'<axis_name>Sample</axis_name>\s*<elements>(\d+)</elements>', content)
        res = extract_value(r'<isda:pixel_resolution[^>]*>([^<]+)<', content)
        sun_elev = extract_value(r'<isda:sun_elevation[^>]*>([^<]+)<', content)
        sun_az = extract_value(r'<isda:sun_azimuth[^>]*>([^<]+)<', content)
        ul_lat = extract_value(r'<isda:upper_left_latitude[^>]*>([^<]+)<', content)
        lr_lat = extract_value(r'<isda:lower_right_latitude[^>]*>([^<]+)<', content)
        
        row = [img_name, date, res, lines, samples, sun_elev, sun_az, ul_lat, lr_lat, "Extracted & Purged"]
        
        # Write to CSV
        file_exists = os.path.isfile(CSV_DATABASE)
        with open(CSV_DATABASE, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["Filename", "Date", "Resolution (m/px)", "Lines", "Samples", 
                                 "Sun Elevation", "Sun Azimuth", "Upper Left Lat", "Lower Right Lat", "Status"])
            writer.writerow(row)
    except Exception as e:
        print(f"  [WARN] Failed to extract metadata for {os.path.basename(xml_path)}: {e}")

def get_processed_history():
    """Loads the history log to ensure we NEVER process an image twice."""
    if not os.path.exists(HISTORY_LOG):
        return set()
    with open(HISTORY_LOG, 'r') as f:
        return set(line.strip() for line in f.readlines())

def mark_as_processed(img_name):
    with open(HISTORY_LOG, 'a') as f:
        f.write(f"{img_name}\n")

def main():
    print("╔══════════════════════════════════════════════╗")
    print("║ CraterX: Autonomous Master Laptop Daemon     ║")
    print("╚══════════════════════════════════════════════╝")
    print(f"[*] Guarding Directory: {OHRC_ROOT}")
    print(f"[*] Hardware Engine : {DEVICE.upper()}")
    
    os.makedirs(PROC_ROOT, exist_ok=True)
    idle_time = 0
    mosaic_built = False

    try:
        while True:
            # 1. Scan for raw images
            img_paths = sorted(glob.glob(os.path.join(OHRC_ROOT, "*", "*.img")))
            history = get_processed_history()
            
            # 2. Filter out already processed images
            pending_imgs = [p for p in img_paths if os.path.basename(p) not in history]
            
            if not pending_imgs:
                # Idle state: waiting for the Ubuntu Server to download more
                if idle_time == 0:
                    print("\n[*] Queue empty. Waiting for Ubuntu Server to drop new payloads...")
                
                time.sleep(10)
                idle_time += 10
                
                # Auto-Map Trigger: If idle for 3 minutes and we have new data, build the map!
                if idle_time >= 180 and not mosaic_built and os.path.exists(HISTORY_LOG):
                    print("\n[*] 3 minutes of idle time reached. Auto-triggering Master Mosaic Build...")
                    subprocess.run([sys.executable, "build_mosaic.py", "--resolution", "15.0"])
                    mosaic_built = True
                    print("\n[*] Mosaic updated. Resuming watch...")
                    
                continue

            # Reset idle counters because we found a file!
            idle_time = 0
            mosaic_built = False
            
            img_path = pending_imgs[0]
            img_name = os.path.basename(img_path)
            date = os.path.basename(os.path.dirname(img_path))
            out_dir = os.path.join(PROC_ROOT, date)
            geo_csv = find_geo_csv(img_path)
            xml_path = img_path.replace('.img', '.xml')
            
            print(f"\n============================================================")
            print(f"[*] NEW PAYLOAD DETECTED: {img_name}")
            
            try:
                # STEP 1: Process via GPU
                stats, _ = process_ohrc_image(img_path, geo_csv, out_dir, device=DEVICE)
                
                # STEP 2: Harvest Metadata
                if os.path.exists(xml_path):
                    save_metadata(xml_path)
                
                # STEP 3: VAPORIZE THE RAW IMAGE TO SAVE SERVER SPACE
                try:
                    os.remove(img_path)
                    print(f"  [+] VAPORIZED: {img_name} (Recovered ~1.2 GB)")
                except Exception as e:
                    print(f"  [!] Failed to delete {img_name}: {e}")
                    
                # STEP 4: Log to history so it is never processed again
                mark_as_processed(img_name)
                
            except Exception as e:
                print(f"  [CRITICAL ERROR] Failed to process {img_name}: {e}")
                # Log it as failed so we don't get stuck in an infinite crash loop
                mark_as_processed(f"FAILED_{img_name}")
                time.sleep(5)

    except KeyboardInterrupt:
        print("\n[*] Autonomous Daemon offline.")

if __name__ == "__main__":
    main()