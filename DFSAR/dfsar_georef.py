"""
dfsar_georef.py — Georeferencing for Chandrayaan-2 DFSAR GRI products.

Unlike OHRC (which ships a separate geometry CSV sampled per-pixel),
DFSAR GRI/SRI PDS4 XML labels carry only the FOUR CORNER lat/lons in
<isda:Geometry_Parameters>. That's enough for a corner-based affine
transform (same approximation tier as build_basemap.py uses for OHRC).

GRI is a *ground-projected* product already (the clue is in the name:
"Ground Range Image"), but the corners are still given in selenographic
lat/lon, not projected meters — so we still need to project them into
the same Polar-Stereographic CRS your OHRC mosaic uses, for everything
to stack correctly later.

Usage:
    from dfsar_georef import parse_dfsar_xml, build_transform_and_crs
    meta = parse_dfsar_xml(xml_path)
    transform, crs = build_transform_and_crs(meta, lines, samples)
"""

import xml.etree.ElementTree as ET
import numpy as np
from pyproj import CRS, Transformer
from rasterio.transform import Affine
import warnings
warnings.filterwarnings("ignore")

# Same Moon Polar-Stereographic South CRS used by the OHRC pipeline
# (georef.py) — keeping this identical is what lets DFSAR layers stack
# on the same mosaic canvas as OHRC layers later.
MOON_SP_SOUTH = CRS.from_proj4(
    "+proj=stere +lat_0=-90 +lat_ts=-90 +lon_0=0 +k=1 +x_0=0 +y_0=0 "
    "+a=1737400 +b=1737400 +units=m +no_defs"
)
MOON_GEO = CRS.from_proj4(
    "+proj=longlat +a=1737400 +b=1737400 +no_defs"
)

NS = {
    'pds': 'http://pds.nasa.gov/pds4/pds/v1',
    'isda': 'http://pds.nasa.gov/pds4/isda/v1',
}


def _find_text(root, tag, ns_prefix='isda'):
    """Find first element matching tag anywhere in the tree, namespace-agnostic."""
    for elem in root.iter():
        local = elem.tag.split('}')[-1]
        if local == tag:
            return elem.text.strip() if elem.text else None
    return None


def parse_dfsar_xml(xml_path: str) -> dict:
    """
    Parse a Chandrayaan-2 DFSAR PDS4 XML label (GRI/SRI/SLI).

    Returns a dict with:
      - corner lat/lons (ul, ur, ll, lr) + centre
      - lines, samples (from the FIRST File_Area_Observational block —
        good enough since all polarization channels in one pass share
        the same grid)
      - product_type, frequency_band, polarization list present
      - calibration_constant, incidence_angle, bias/std per pol (for
        radiometric calibration before CPR/DOP math)
      - files: list of dicts, one per <File_Area_Observational>, each
        with file_name, data_type, file_size, md5
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    geo = {}
    for tag, key in [
        ('upper_left_latitude', 'ul_lat'), ('upper_left_longitude', 'ul_lon'),
        ('upper_right_latitude', 'ur_lat'), ('upper_right_longitude', 'ur_lon'),
        ('lower_left_latitude', 'll_lat'), ('lower_left_longitude', 'll_lon'),
        ('lower_right_latitude', 'lr_lat'), ('lower_right_longitude', 'lr_lon'),
        ('centre_latitude', 'c_lat'), ('centre_longitude', 'c_lon'),
    ]:
        v = _find_text(root, tag)
        geo[key] = float(v) if v is not None else None

    # Lines / Samples — read off the first Axis_Array pair found
    lines, samples = None, None
    for axis in root.iter():
        if axis.tag.endswith('Axis_Array'):
            a_name, a_elem = None, None
            for child in axis:
                if child.tag.endswith('axis_name'):
                    a_name = child.text.strip() if child.text else None
                if child.tag.endswith('elements'):
                    a_elem = child.text.strip() if child.text else None
            if a_name == 'Line' and lines is None:
                lines = int(a_elem)
            elif a_name == 'Sample' and samples is None:
                samples = int(a_elem)
        if lines is not None and samples is not None:
            break

    # Per-polarization calibration info
    pol_info = []
    for pol_block in root.iter():
        if pol_block.tag.endswith('polarization_info'):
            d = {}
            for child in pol_block:
                key = child.tag.split('}')[-1]
                d[key] = child.text.strip() if child.text else None
            pol_info.append(d)

    # Per-file blocks (one per polarization tif, or per band)
    files = []
    for far in root.iter():
        if far.tag.endswith('File_Area_Observational'):
            fname, fsize, md5, dtype = None, None, None, None
            for sub in far.iter():
                tag = sub.tag.split('}')[-1]
                if tag == 'file_name':
                    fname = sub.text.strip() if sub.text else None
                elif tag == 'file_size':
                    fsize = int(sub.text) if sub.text else None
                elif tag == 'md5_checksum':
                    md5 = sub.text.strip() if sub.text else None
                elif tag == 'data_type':
                    dtype = sub.text.strip() if sub.text else None
            if fname:
                files.append({
                    'file_name': fname, 'file_size': fsize,
                    'md5': md5, 'data_type': dtype,
                })

    meta = {
        **geo,
        'lines': lines,
        'samples': samples,
        'product_type': _find_text(root, 'product_type'),
        'frequency_band': _find_text(root, 'frequency_band'),
        'incidence_angle': _find_text(root, 'incidence_angle'),
        'calibration_constant': _find_text(root, 'calibration_constant'),
        'spacecraft_altitude': _find_text(root, 'spacecraft_altitude'),
        'imaging_orbit_number': _find_text(root, 'imaging_orbit_number'),
        'date_of_pass': _find_text(root, 'date_of_pass'),
        'pol_info': pol_info,
        'files': files,
    }
    return meta


def build_gcps(meta: dict, lines: int = None, samples: int = None):
    """
    Build 4 GDAL Ground Control Points (GCPs) from the corner lat/lons.

    This is the correct approach for DFSAR GRI swaths: the footprint is
    a TRAPEZOID, not a parallelogram (ground-range radar swaths widen
    or narrow with range/incidence-angle variation along the pass), so
    a single 6-parameter affine transform cannot represent it exactly.

    GCPs let GDAL's own warping (gdalwarp / rasterio's reproject with
    GCPs) fit an appropriate polynomial/TPS transform instead of forcing
    a parallelogram onto a trapezoid.

    Returns:
        list of rasterio.control.GroundControlPoint, in image (row,col)
        pixel space, with corresponding ground (x, y) in MOON_SP_SOUTH.
    """
    from rasterio.control import GroundControlPoint

    lines = lines or meta['lines']
    samples = samples or meta['samples']

    t = Transformer.from_crs(MOON_GEO, MOON_SP_SOUTH, always_xy=True)

    def proj(name):
        x, y = t.transform(meta[f'{name}_lon'], meta[f'{name}_lat'])
        return x, y

    ul_x, ul_y = proj('ul')
    ur_x, ur_y = proj('ur')
    ll_x, ll_y = proj('ll')
    lr_x, lr_y = proj('lr')

    # GroundControlPoint(row, col, x, y) — row=Line index, col=Sample index
    gcps = [
        GroundControlPoint(row=0,     col=0,       x=ul_x, y=ul_y, id='UL'),
        GroundControlPoint(row=0,     col=samples, x=ur_x, y=ur_y, id='UR'),
        GroundControlPoint(row=lines, col=0,       x=ll_x, y=ll_y, id='LL'),
        GroundControlPoint(row=lines, col=samples, x=lr_x, y=lr_y, id='LR'),
    ]
    return gcps, MOON_SP_SOUTH


def build_transform_and_crs(meta: dict, lines: int = None, samples: int = None):
    """
    Best-effort SIMPLE affine fallback (least-squares fit across all 4
    corners, not just 3). Use this only for quick previews / sanity
    checks — for anything that needs to be geometrically correct
    (mosaicking, science-grade overlay with OHRC), use build_gcps()
    plus rasterio.warp.reproject(..., gcps=...) / gdalwarp -gcp instead.

    NOTE ON ACCURACY: this pass's footprint is a measured trapezoid —
    near-range edge (UL-UR) is ~22 km, far-range edge (LL-LR) is ~31.5 km
    (a ~43% width difference). A single affine necessarily distorts this;
    expect several-km positional error near the swath edges. The GCP
    path does not have this limitation.
    """
    lines = lines or meta['lines']
    samples = samples or meta['samples']

    t = Transformer.from_crs(MOON_GEO, MOON_SP_SOUTH, always_xy=True)
    pix = np.array([[0, 0], [samples, 0], [0, lines], [samples, lines]], dtype=float)
    ground = []
    for name in ['ul', 'ur', 'll', 'lr']:
        x, y = t.transform(meta[f'{name}_lon'], meta[f'{name}_lat'])
        ground.append([x, y])
    ground = np.array(ground)

    # Least-squares fit: [x,y] = A @ [col,row,1]
    A_mat = np.hstack([pix, np.ones((4, 1))])
    coeffs_x, *_ = np.linalg.lstsq(A_mat, ground[:, 0], rcond=None)
    coeffs_y, *_ = np.linalg.lstsq(A_mat, ground[:, 1], rcond=None)
    a, b, c = coeffs_x
    d, e, f = coeffs_y

    transform = Affine(a, b, c, d, e, f)
    return transform, MOON_SP_SOUTH
