import time
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

def scrape_isro_portal():
    print("╔══════════════════════════════════════════════╗")
    print("║ CraterX: ISRO MapBrowse Automation Engine    ║")
    print("╚══════════════════════════════════════════════╝")

    # Initialize the automated Chrome Browser
    options = webdriver.ChromeOptions()
    # options.add_argument('--headless') # Uncomment this if you want it to run invisibly in the background
    options.add_argument('--start-maximized')
    
    driver = webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=options)
    wait = WebDriverWait(driver, 15)

    try:
        # 1. Load the ISRO Portal
        print("[*] Accessing ISSDC MapBrowse Portal...")
        driver.get("https://chmapbrowse.issdc.gov.in/MapBrowse/")
        time.sleep(3) # Let the heavy Javascript load

        # 2. Select Instruments (OHRC and SAR)
        print("[*] Selecting Payloads (OHRC & DFSAR)...")
        # Note: XPaths might need slight tweaking if ISRO updates their UI DOM
        driver.find_element(By.XPATH, "//label[contains(text(), 'OHRC')]/preceding-sibling::input").click()
        driver.find_element(By.XPATH, "//label[contains(text(), 'SAR')]/preceding-sibling::input").click()

        # 3. Select Product Type (Calibrated)
        driver.find_element(By.XPATH, "//label[contains(text(), 'Calibrated')]/preceding-sibling::input").click()

        # 4. The 5-Degree Longitude Loop
        print("[*] Initiating South Pole Grid Scan (-90 to -85 Lat)...")
        
        # Loop from Longitude 0 to 360 in chunks of 5
        for lon_start in range(0, 360, 5):
            lon_end = lon_start + 5
            
            # ISRO maps longitude from -180 to 180, so we convert the 0-360 range
            if lon_start > 180:
                isro_lon_start = lon_start - 360
                isro_lon_end = lon_end - 360
            else:
                isro_lon_start = lon_start
                isro_lon_end = lon_end

            print(f"  [>] Scanning Sector: Lon [{isro_lon_start} to {isro_lon_end}]")

            # Locate the input boxes and clear them
            min_lat_box = driver.find_element(By.ID, "minLat") # Replace with actual element ID if different
            max_lat_box = driver.find_element(By.ID, "maxLat")
            min_lon_box = driver.find_element(By.ID, "minLon")
            max_lon_box = driver.find_element(By.ID, "maxLon")

            min_lat_box.clear()
            max_lat_box.clear()
            min_lon_box.clear()
            max_lon_box.clear()

            # Input coordinates
            min_lat_box.send_keys("-90")
            max_lat_box.send_keys("-85")
            min_lon_box.send_keys(str(isro_lon_start))
            max_lon_box.send_keys(str(isro_lon_end))

            # Hit Search
            search_button = driver.find_element(By.XPATH, "//button[contains(text(), 'Search')]")
            search_button.click()

            # Wait for the results table to load
            time.sleep(5) 
            
            # --- AT THIS POINT, YOU ADD TO CART ---
            # You can inject a click action here to select all files and add to your cart, 
            # or pause the script and let you review the files visually before continuing.
            
            # Click the reset button to prep for the next 5-degree chunk
            reset_button = driver.find_element(By.XPATH, "//button[contains(text(), 'Reset')]")
            reset_button.click()
            time.sleep(1)

            # Re-select the checkboxes since reset clears them
            driver.find_element(By.XPATH, "//label[contains(text(), 'OHRC')]/preceding-sibling::input").click()
            driver.find_element(By.XPATH, "//label[contains(text(), 'SAR')]/preceding-sibling::input").click()
            driver.find_element(By.XPATH, "//label[contains(text(), 'Calibrated')]/preceding-sibling::input").click()

    except Exception as e:
        print(f"[!] Automation Error: {e}")
    finally:
        print("[*] Scan complete. Leaving browser open for manual checkout.")
        # driver.quit() # Keep browser open so you can download the cart

if __name__ == "__main__":
    scrape_isro_portal()