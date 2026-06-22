import os, glob, re, csv

OHRC_ROOT = r"Y:\extracted\ohrc\data\calibrated"
PROCESSED_ROOT = r"Y:\extracted\ohrc\processed"
OUTPUT_CSV = r"Y:\extracted\ohrc\ohrc_master_index.csv"

def extract_value(pattern, text):
    """Safely extracts a value using regex, returns N/A if missing."""
    match = re.search(pattern, text, re.IGNORECASE)
    return match.group(1) if match else "N/A"

def main():
    print("╔══════════════════════════════════════════════╗")
    print("║ CraterX: Two-Way Audit & Disk Purge          ║")
    print("╚══════════════════════════════════════════════╝")
    
    xml_files = glob.glob(os.path.join(OHRC_ROOT, "*", "*.xml"))
    if not xml_files:
        print("[!] No XML files found in source directory.")
        return

    headers = ["Filename", "Date", "Resolution (m/px)", "Lines", "Samples", 
               "Sun Elevation", "Sun Azimuth", "Upper Left Lat", "Lower Right Lat", "Status"]
    
    data_rows = []
    img_files_to_delete = []
    
    processed_count = 0
    pending_count = 0
    missing_raw_count = 0

    print(f"[*] Scanning {len(xml_files)} XML files and cross-referencing outputs...\n")
    
    for xml_path in xml_files:
        with open(xml_path, 'r', encoding='utf-8') as f:
            content = f.read()
            
        img_name = os.path.basename(xml_path).replace('.xml', '')
        date = os.path.basename(os.path.dirname(xml_path))
        
        # Extract metadata
        lines = extract_value(r'<axis_name>Line</axis_name>\s*<elements>(\d+)</elements>', content)
        samples = extract_value(r'<axis_name>Sample</axis_name>\s*<elements>(\d+)</elements>', content)
        res = extract_value(r'<isda:pixel_resolution[^>]*>([^<]+)<', content)
        sun_elev = extract_value(r'<isda:sun_elevation[^>]*>([^<]+)<', content)
        sun_az = extract_value(r'<isda:sun_azimuth[^>]*>([^<]+)<', content)
        ul_lat = extract_value(r'<isda:upper_left_latitude[^>]*>([^<]+)<', content)
        lr_lat = extract_value(r'<isda:lower_right_latitude[^>]*>([^<]+)<', content)
        
        img_path = xml_path.replace('.xml', '.img')
        
        # --- TWO-WAY CROSS CHECK ---
        # Verify ALL 5 generated layers exist in the processed folder
        layers = ['psr_mask', 'slope_proxy', 'crater_rims', 'boulders', 'landing_score']
        all_layers_exist = True
        
        for layer in layers:
            layer_path = os.path.join(PROCESSED_ROOT, date, f"{img_name}__{layer}.tif")
            if not os.path.exists(layer_path):
                all_layers_exist = False
                break
        
        # Categorize the file based on the audit
        if not os.path.exists(img_path):
            status = "Raw Deleted"
            missing_raw_count += 1
        elif all_layers_exist:
            status = "Extracted"
            processed_count += 1
            img_files_to_delete.append(img_path)
        else:
            status = "Pending"
            pending_count += 1
            
        data_rows.append([f"{img_name}.img", date, res, lines, samples, sun_elev, sun_az, ul_lat, lr_lat, status])

    # 1. Write the Database
    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(data_rows)
        
    print(f"=== Cross-Check Audit Results ===")
    print(f"  -> Extracted (Ready to Purge) : {processed_count} files")
    print(f"  -> Pending (Left to Process)  : {pending_count} files")
    print(f"  -> Already Purged             : {missing_raw_count} files")
    print(f"=================================\n")
    print(f"[+] Metadata saved to -> {OUTPUT_CSV}")
    
    # 2. The Smart Purge
    if not img_files_to_delete:
        print("\n[*] No new fully processed .img files found to delete. Keeping pending files safe.")
        return
        
    total_gb = (len(img_files_to_delete) * 1.2) 
    print(f"\n[*] Found {len(img_files_to_delete)} fully extracted .img files taking up ~{total_gb:.1f} GB.")
    
    confirm = input("⚠️  Do you want to PERMANENTLY DELETE these extracted raw .img files? (yes/no): ")
    
    if confirm.strip().lower() == 'yes':
        deleted_count = 0
        for img in img_files_to_delete:
            try:
                os.remove(img)
                deleted_count += 1
            except Exception as e:
                pass
        print(f"[+] Purge Complete: {deleted_count} files vaporized. Disk space recovered.")
    else:
        print("[-] Deletion aborted. Files kept.")

if __name__ == "__main__":
    main()