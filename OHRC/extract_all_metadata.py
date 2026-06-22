import os
import glob
import csv
import xml.etree.ElementTree as ET

OHRC_ROOT = r"Y:\extracted\ohrc\data\calibrated"
OUTPUT_CSV = r"Y:\extracted\ohrc\ohrc_full_telemetry_catalog.csv"

def parse_xml_to_dict(xml_path):
    """Parses a PDS4 XML file and extracts all valuable telemetry into a dictionary."""
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as e:
        print(f"  [!] Error parsing {xml_path}: {e}")
        return None

    # Helper function to find a tag regardless of XML namespaces
    def find_val(name):
        for elem in root.iter():
            if elem.tag.endswith('}' + name) or elem.tag == name:
                return elem.text.strip() if elem.text else "N/A"
        return "N/A"

    # Specific logic for Lines and Samples because they share the <elements> tag
    lines, samples = "N/A", "N/A"
    for axis in root.iter():
        if axis.tag.endswith('Axis_Array'):
            a_name, a_elem = "", ""
            for child in axis:
                if child.tag.endswith('axis_name'): a_name = child.text.strip() if child.text else ""
                if child.tag.endswith('elements'):  a_elem = child.text.strip() if child.text else ""
            
            if a_name == 'Line': lines = a_elem
            elif a_name == 'Sample': samples = a_elem

    # Build the comprehensive data dictionary
    data = {
        'File_Name': find_val('file_name'),
        'Start_Time': find_val('start_date_time'),
        'Stop_Time': find_val('stop_date_time'),
        'Imaging_Orbit': find_val('imaging_orbit_number'),
        'Exposure_ms': find_val('line_exposure_duration'),
        'Altitude_km': find_val('spacecraft_altitude'),
        'Resolution_m_px': find_val('pixel_resolution'),
        'Roll_deg': find_val('roll'),
        'Pitch_deg': find_val('pitch'),
        'Yaw_deg': find_val('yaw'),
        'Sun_Azimuth_deg': find_val('sun_azimuth'),
        'Sun_Elevation_deg': find_val('sun_elevation'),
        'Solar_Incidence_deg': find_val('solar_incidence'),
        'Lines': lines,
        'Samples': samples,
        'UL_Lat': find_val('upper_left_latitude'),
        'UL_Lon': find_val('upper_left_longitude'),
        'UR_Lat': find_val('upper_right_latitude'),
        'UR_Lon': find_val('upper_right_longitude'),
        'LL_Lat': find_val('lower_left_latitude'),
        'LL_Lon': find_val('lower_left_longitude'),
        'LR_Lat': find_val('lower_right_latitude'),
        'LR_Lon': find_val('lower_right_longitude')
    }
    
    # --- THE CENTER COORDINATE UPGRADE ---
    try:
        data['Center_Lat'] = round((
            float(data['UL_Lat']) + float(data['UR_Lat']) + 
            float(data['LL_Lat']) + float(data['LR_Lat'])
        ) / 4.0, 6)
        
        data['Center_Lon'] = round((
            float(data['UL_Lon']) + float(data['UR_Lon']) + 
            float(data['LL_Lon']) + float(data['LR_Lon'])
        ) / 4.0, 6)
    except ValueError:
        data['Center_Lat'] = "N/A"
        data['Center_Lon'] = "N/A"
        
    # Append the last two fields after the centers
    data['File_Size_Bytes'] = find_val('file_size')
    data['MD5_Checksum'] = find_val('md5_checksum')
    
    return data

def main():
    print("╔══════════════════════════════════════════════╗")
    print("║ CraterX: Full Telemetry XML Harvester        ║")
    print("╚══════════════════════════════════════════════╝")
    
    xml_files = glob.glob(os.path.join(OHRC_ROOT, "*", "*.xml"))
    if not xml_files:
        print("[!] No XML files found.")
        return

    print(f"[*] Scanning {len(xml_files)} XML files...")
    
    all_data = []
    for i, xml_path in enumerate(xml_files):
        data = parse_xml_to_dict(xml_path)
        if data:
            all_data.append(data)
            
        if (i + 1) % 20 == 0:
            print(f"  ... Parsed {i + 1} files")

    if not all_data:
        print("[!] Failed to extract any data.")
        return

    # Extract headers dynamically from the dictionary keys
    headers = list(all_data[0].keys())

    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(all_data)
        
    print(f"\n[+] SUCCESS: Full telemetry catalog saved to -> {OUTPUT_CSV}")
    print(f"[*] Total Records: {len(all_data)}")

if __name__ == "__main__":
    main()