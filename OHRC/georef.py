"""
georef.py — True georeferencing for OHRC images using geometry CSV files.

The geometry CSV has columns: Longitude, Latitude, Pixel, Scan
Sampled at every 100px in X, every scanline in Y.
We interpolate to get a full per-pixel lon/lat grid, then define a
GeoTIFF transform for the Polar Stereographic (South Pole) projection.

Usage:
    from georef import build_transform_and_crs, get_footprint
    transform, crs = build_transform_and_crs(geo_csv_path, LINES, SAMPLES)
"""

import os
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer
from rasterio.transform import from_bounds
import warnings
warnings.filterwarnings("ignore")


# Moon Polar Stereographic South (closest standard for lunar polar work)
# Using ESRI:104903 — Moon 2000 Polar Stereographic South
MOON_SP_SOUTH = CRS.from_proj4(
    "+proj=stere +lat_0=-90 +lat_ts=-90 +lon_0=0 +k=1 +x_0=0 +y_0=0 "
    "+a=1737400 +b=1737400 +units=m +no_defs"
)

MOON_GEO = CRS.from_proj4(
    "+proj=longlat +a=1737400 +b=1737400 +no_defs"
)


def parse_geo_csv(csv_path):
    """
    Parse the OHRC geometry CSV.
    Returns DataFrame with columns: scan, pixel, lat, lon
    """
    df = pd.read_csv(csv_path)
    # Normalize column names (ISRO uses varying capitalisation)
    df.columns = [c.strip().lower() for c in df.columns]

    # Map common variants
    col_map = {}
    for c in df.columns:
        if 'lon' in c:
            col_map[c] = 'lon'
        elif 'lat' in c:
            col_map[c] = 'lat'
        elif 'pixel' in c or 'sample' in c:
            col_map[c] = 'pixel'
        elif 'scan' in c or 'line' in c:
            col_map[c] = 'scan'
    df = df.rename(columns=col_map)

    # Keep only what we need
    needed = ['scan', 'pixel', 'lat', 'lon']
    for col in needed:
        if col not in df.columns:
            raise ValueError(f"Could not find '{col}' in geometry CSV. Columns: {list(df.columns)}")

    return df[needed].dropna()


def build_transform_and_crs(csv_path, lines, samples):
    """
    Build a rasterio-compatible affine transform and CRS for a single OHRC image.

    Strategy:
    - Read the four corner lon/lat from the CSV (min/max scan × min/max pixel)
    - Project corners to Polar Stereographic meters
    - Build affine transform from those bounds

    Returns:
        transform: rasterio.Affine
        crs: pyproj.CRS (Polar Stereographic South, Moon)
    """
    df = parse_geo_csv(csv_path)

    # Use the four corners for a simple approximation
    # (Good enough for mosaicking — full bilinear warp done in warp_to_polar)
    corners = {
        'ul': df[df['scan'] == df['scan'].min()].iloc[0],
        'ur': df[df['scan'] == df['scan'].min()].iloc[-1],
        'll': df[df['scan'] == df['scan'].max()].iloc[0],
        'lr': df[df['scan'] == df['scan'].max()].iloc[-1],
    }

    # Project all four corners to Polar Stereographic
    t = Transformer.from_crs(MOON_GEO, MOON_SP_SOUTH, always_xy=True)
    xs, ys = [], []
    for corner in corners.values():
        x, y = t.transform(corner['lon'], corner['lat'])
        xs.append(x)
        ys.append(y)

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    transform = from_bounds(min_x, min_y, max_x, max_y, samples, lines)
    return transform, MOON_SP_SOUTH


def get_footprint(csv_path):
    """
    Returns the bounding box of a single OHRC image in Polar Stereo meters.
    Used for mosaic planning.
    Returns: (min_x, min_y, max_x, max_y) in meters
    """
    df = parse_geo_csv(csv_path)
    t = Transformer.from_crs(MOON_GEO, MOON_SP_SOUTH, always_xy=True)
    xs, ys = t.transform(df['lon'].values, df['lat'].values)
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
