"""
find_landing_sites.py — Extract top landing site candidates from the mosaic.

Reads the landing_score mosaic, finds local maxima clusters, cross-references
with PSR proximity, and outputs a ranked CSV + interactive HTML map.

Usage:
  python find_landing_sites.py
  python find_landing_sites.py --top 20 --min-score 0.4
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from georef import MOON_SP_SOUTH, MOON_GEO

# ---------------------------------------------------------------------------

MOSAIC_DIR = r"Y:\extracted\ohrc\mosaic"
OUT_DIR    = r"Y:\extracted\ohrc\results"
RESOLUTION = 5.0   # Must match what build_mosaic.py used


def load_mosaic(layer: str, resolution: float):
    import rasterio
    path = os.path.join(MOSAIC_DIR, f"south_pole__{layer}__{int(resolution)}m.tif")
    if not os.path.exists(path):
        print(f"[WARN] Mosaic not found: {path}")
        return None, None
    with rasterio.open(path) as src:
        return src.read(1), src.transform


def pixel_to_latlon(row, col, transform):
    """Convert pixel indices to Moon lat/lon via Polar Stereographic."""
    from pyproj import Transformer
    t = Transformer.from_crs(MOON_SP_SOUTH, MOON_GEO, always_xy=True)

    # transform * (col+0.5, row+0.5) gives the centre of that pixel in metres
    x = transform.c + (col + 0.5) * transform.a
    y = transform.f + (row + 0.5) * transform.e   # e is negative
    lon, lat = t.transform(x, y)
    return float(lat), float(lon)


def known_crater_near(lat: float, lon: float, threshold_km: float = 50.0) -> str:
    """Return name of nearest known south polar crater if within threshold_km."""
    # Approximate crater centres (lat, lon, name)
    craters = [
        (-89.68, 180.0,  'Shackleton'),
        (-87.67,  26.8,  'Haworth'),
        (-88.10, 310.0,  'Shoemaker'),
        (-89.38, 270.0,  'Sverdrup'),
        (-87.48, 340.0,  'de Gerlache'),
        (-87.21, 245.0,  'Faustini'),
        (-88.85,  75.0,  'Nobile'),
        (-85.03,  82.0,  'Amundsen'),
    ]
    MOON_R_KM = 1737.4
    best_name = ''
    best_dist = float('inf')
    for c_lat, c_lon, name in craters:
        # Haversine approximation on a sphere
        dlat = np.radians(lat - c_lat)
        dlon = np.radians(lon - c_lon)
        a = (np.sin(dlat/2)**2
             + np.cos(np.radians(lat)) * np.cos(np.radians(c_lat)) * np.sin(dlon/2)**2)
        dist_km = 2 * MOON_R_KM * np.arcsin(np.sqrt(a))
        if dist_km < best_dist:
            best_dist = dist_km
            best_name = name
    if best_dist <= threshold_km:
        return f"{best_name} ({best_dist:.0f}km)"
    return f"Unknown ({best_dist:.0f}km from {best_name})"


def find_local_maxima(score_arr, min_score: float = 0.3, window: int = 50):
    """
    Find local maxima in the score array using sliding max-pool.
    Returns list of (row, col, score_val).
    """
    from scipy.ndimage import maximum_filter, label

    # Threshold
    above = score_arr >= min_score

    # Local maxima: pixel equals its neighbourhood max
    local_max_arr = maximum_filter(score_arr, size=window)
    is_max = (score_arr == local_max_arr) & above & ~np.isnan(score_arr)

    # Label connected regions (cluster nearby maxima)
    structure = np.ones((window, window), dtype=bool)
    labeled, n_features = label(is_max, structure=structure)

    candidates = []
    for region_id in range(1, n_features + 1):
        region = (labeled == region_id)
        if not region.any():
            continue
        # Peak pixel in this region
        masked = np.where(region, score_arr, -np.inf)
        peak_idx = np.unravel_index(masked.argmax(), masked.shape)
        candidates.append((peak_idx[0], peak_idx[1], float(score_arr[peak_idx])))

    # Sort by score descending
    candidates.sort(key=lambda x: -x[2])
    return candidates


def run(args):
    os.makedirs(OUT_DIR, exist_ok=True)

    print("\n[*] Loading mosaics...")
    score_arr, transform = load_mosaic('landing_score', RESOLUTION)
    psr_arr,   _         = load_mosaic('psr_mask',     RESOLUTION)
    rims_arr,  _         = load_mosaic('crater_rims',  RESOLUTION)

    if score_arr is None:
        print("ERROR: landing_score mosaic not found. Run build_mosaic.py first.")
        return

    print(f"    Score mosaic: {score_arr.shape}  |  non-NaN: {(~np.isnan(score_arr)).sum():,}")

    print(f"\n[*] Finding local maxima (min_score={args.min_score})...")
    candidates = find_local_maxima(score_arr, min_score=args.min_score, window=60)
    print(f"    Found {len(candidates)} candidate zones")

    # Build results table
    rows = []
    for rank, (row, col, score_val) in enumerate(candidates[:args.top], 1):
        lat, lon = pixel_to_latlon(row, col, transform)

        # PSR fraction in 5km radius (~1000px at 5m/px)
        r_px = 200
        rslice = slice(max(0, row-r_px), min(score_arr.shape[0], row+r_px))
        cslice = slice(max(0, col-r_px), min(score_arr.shape[1], col+r_px))
        psr_nearby = 0.0
        rim_nearby = 0.0
        if psr_arr is not None:
            psr_region = psr_arr[rslice, cslice]
            psr_nearby = float((psr_region > 0).mean())
        if rims_arr is not None:
            rim_region = rims_arr[rslice, cslice]
            valid_rim = rim_region[~np.isnan(rim_region)]
            rim_nearby = float(valid_rim.mean()) if len(valid_rim) > 0 else 0.0

        crater_str = known_crater_near(lat, lon)

        rows.append({
            'rank':          rank,
            'lat_deg':       round(lat, 4),
            'lon_deg':       round(lon, 4),
            'landing_score': round(score_val, 4),
            'psr_fraction_1km': round(psr_nearby, 3),
            'rim_signal':    round(rim_nearby, 4),
            'nearest_crater': crater_str,
        })

        print(f"  #{rank:2d}  lat={lat:7.3f}°  lon={lon:7.2f}°  "
              f"score={score_val:.3f}  PSR={psr_nearby:.1%}  {crater_str}")

    df = pd.DataFrame(rows)
    csv_path = os.path.join(OUT_DIR, "landing_candidates.csv")
    df.to_csv(csv_path, index=False)
    print(f"\n[*] Saved: {csv_path}")

    # HTML map
    _write_html_map(df, os.path.join(OUT_DIR, "landing_map.html"))


def _write_html_map(df: pd.DataFrame, out_path: str):
    """Write a simple Leaflet.js map with candidate markers."""
    markers_js = []
    for _, row in df.iterrows():
        color = 'green' if row['landing_score'] >= 0.5 else \
                'orange' if row['landing_score'] >= 0.35 else 'red'
        popup = (
            f"<b>Rank #{int(row['rank'])}</b><br>"
            f"Lat: {row['lat_deg']}°<br>"
            f"Lon: {row['lon_deg']}°<br>"
            f"Score: {row['landing_score']}<br>"
            f"PSR proximity: {row['psr_fraction_1km']:.1%}<br>"
            f"Crater: {row['nearest_crater']}"
        )
        markers_js.append(
            f'L.circleMarker([{row["lat_deg"]}, {row["lon_deg"]}], '
            f'{{radius:8, color:"{color}", fillOpacity:0.8}}).bindPopup(`{popup}`).addTo(map);'
        )

    html = f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>CraterX Landing Candidates</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
  <style>html,body,#map{{height:100%;margin:0;background:#111;}}</style>
</head>
<body>
<div id="map"></div>
<script>
  // Use simple lat/lon — limited projection support in browser Leaflet
  // Coordinates are selenographic (Moon lat/lon)
  var map = L.map('map', {{crs: L.CRS.Simple}}).setView([0,0], 2);
  // Tile: plain dark background (no moon tile server assumed)
  L.tileLayer('https://{{s}}.basemaps.cartocdn.com/dark_all/{{z}}/{{x}}/{{y}}.png', {{
    attribution: 'CraterX / ISRO OHRC', maxZoom: 18
  }}).addTo(map);

  {''.join(markers_js)}

  // Fit to markers
  var group = L.featureGroup(
    [{','.join([f'L.circleMarker([{r["lat_deg"]},{r["lon_deg"]}])' for _,r in df.iterrows()])}]
  );
  try {{ map.fitBounds(group.getBounds().pad(0.1)); }} catch(e) {{}}
</script>
</body>
</html>"""

    with open(out_path, 'w') as f:
        f.write(html)
    print(f"[*] HTML map: {out_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Find top landing site candidates')
    parser.add_argument('--top',       type=int,   default=15,  help='Top N candidates')
    parser.add_argument('--min-score', type=float, default=0.3, help='Minimum landing score')
    args = parser.parse_args()
    run(args)
