import time
from playwright.sync_api import sync_playwright

USER_EMAIL = "Aniruddha0516"
USER_PASS  = "@ZAEusDkYtVw2KV"

def run_harvester():
    print("╔══════════════════════════════════════════════╗")
    print("║ CraterX: Automated Harvester Engine (v3)     ║")
    print("║ STATUS: Table Row Scoping & Loop Active      ║")
    print("╚══════════════════════════════════════════════╝")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False, args=['--start-maximized'])
        context = browser.new_context(accept_downloads=True)
        page = context.new_page()

        # Auto-dismiss any Javascript alerts that ISRO throws at us
        page.on("dialog", lambda dialog: dialog.dismiss())

        # --- 1. ACCESS & LOGIN ---
        print("[*] Accessing ISSDC Portal...")
        page.goto("https://chmapbrowse.issdc.gov.in/")
        
        print("[*] Authenticating...")
        page.get_by_role("link", name="Login/Register").click()
        page.get_by_role("textbox", name="Username or email").fill(USER_EMAIL)
        page.get_by_role("textbox", name="Password").fill(USER_PASS)
        page.get_by_role("button", name="Sign In").click()
        
        # Wait for the heavy map layers to load
        time.sleep(5) 

        # --- 2. SET PROJECTION & CLOSE POPUPS ---
        print("[*] Setting Map to South Pole Projection...")
        page.locator("i").first.click() 
        page.get_by_role("radio", name="South Pole (Polar").check()
        
        # Close the layers modal
        page.get_by_role("button", name="×").click()
        time.sleep(2) 

        # --- 3. OPEN SEARCH & SELECT INSTRUMENTS (THE FIX) ---
        print("[*] Configuring Search Parameters...")
        # Open the search panel
        page.locator("div:nth-child(4) > .space").click()
        time.sleep(2) # Give the side panel a second to slide out safely
        
        page.get_by_text("Step-1:Select Instrument(").click()
        time.sleep(1)

        # Using Table Row (tr) Scoping to bypass the missing labels
        print("      [>] Selecting OHRC...")
        page.locator("tr", has_text="OHRC").locator("input[type='checkbox']").check()
        
        print("      [>] Selecting SAR...")
        page.locator("tr", has_text="SAR").locator("input[type='checkbox']").check()
        
        print("      [>] Selecting TMC 2...")
        page.locator("tr", has_text="TMC 2").locator("input[type='checkbox']").check()
        
        page.get_by_text("Step-2:Select PDS Product").click()
        time.sleep(1)
        
        print("      [>] Selecting Calibrated...")
        page.locator("tr", has_text="Calibrated").locator("input[type='checkbox']").check()

        page.get_by_text("Step-3:Select Area of").click()

        # --- 4. THE 360-DEGREE LONGITUDE LOOP ---
        print("[*] Initiating Harvester Loop (-90 to -85 Lat)...")
        
        for lon_start in range(0, 360, 5):
            lon_end = lon_start + 5
            
            # Convert 0-360 to ISRO's -180 to 180 format
            if lon_start >= 180:
                isro_lon_start = lon_start - 360
                isro_lon_end = lon_end - 360
            else:
                isro_lon_start = lon_start
                isro_lon_end = lon_end

            print(f"\n  [>] Scanning Sector: Longitude [{isro_lon_start} to {isro_lon_end}]")

            # Input Coordinates
            page.get_by_role("cell", name="Min Lon:").get_by_placeholder("(-180 to 180)").fill(str(isro_lon_start))
            page.get_by_role("cell", name="Max Lon:").get_by_placeholder("(-180 to 180)").fill(str(isro_lon_end))
            page.get_by_role("cell", name="Min Lat:").get_by_placeholder("(-90 to 90)").fill("-90")
            page.get_by_role("cell", name="Max Lat:").get_by_placeholder("(-90 to 90)").fill("-85")

            page.get_by_role("button", name="Search").click()
            time.sleep(4) # Let the ISRO backend database fetch the results

            # --- 5. SELECT ALL & DOWNLOAD ---
            if page.locator("#selectAllCheckboxes").is_visible():
                print("      [+] Targets found! Queuing download...")
                page.locator("#selectAllCheckboxes").check()
                time.sleep(1)
                
                try:
                    with page.expect_download(timeout=300000) as download_info:
                        page.get_by_role("button", name="Download").click()
                    
                    download = download_info.value
                    print(f"      [+] Downloading: {download.suggested_filename}")
                    
                    # NOTE: Uncomment the line below to save directly to your Tailscale Y: Drive
                    # download.save_as(f"Y:\\extracted\\ohrc\\data\\calibrated\\{download.suggested_filename}")
                
                except Exception as e:
                    print(f"      [!] Download timeout or error: {e}")
                
                time.sleep(3) # Breathe before the next grid search
            else:
                print("      [-] Grid empty. Moving to next sector.")

        print("\n====================================================")
        print("[+] HARVEST COMPLETE. ALL SECTORS SECURED.")
        print("====================================================")
        
        context.close()
        browser.close()

if __name__ == "__main__":
    run_harvester()