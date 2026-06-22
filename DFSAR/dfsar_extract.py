"""
dfsar_extract.py
=================
Temporary, self-contained extraction script for Chandrayaan-2 DFSAR data
(GRI / SRI / SLI products).

WHAT THIS SCRIPT DOES
----------------------
For every DFSAR product it finds under INPUT_DIR, it:

  1. Parses the matching PDS4 .xml label and pulls out:
       - product type (GRI / SRI / SLI), band (L/S), polarization
       - calibration_constant (dB)
       - incidence angle stats (if present)
       - corner geometry (lat/lon of all 4 corners)
       - raster shape / dtype as declared in the label

  2. For GRI / SRI amplitude products (HH, HV, VH, VV):
       - reads the real pixel data with rasterio
       - computes calibrated sigma-0 (backscatter coefficient, dB)
           sigma0_dB = 20*log10(DN) - calibration_constant_dB
         (20*log10 because GRI/SRI DN is an amplitude, not a power value;
          if your product is power-detected this becomes 10*log10 -- see
          the CONFIG flag below if you are not sure)
       - computes basic stats: mean / median / std / min / max (dB)

  3. If both HH and HV (or VH and VV) exist for the same pass, computes the
     depolarization ratio (cross-pol / co-pol power ratio, in dB). This is
     a REAL, literature-standard, verified metric. It is NOT the same thing
     as Circular Polarization Ratio (CPR) -- do not use it as a CPR
     substitute in your PS-8 ice-detection logic.

  4. For SLI complex products (ComplexLSB8 / complex64), if the actual
     pixel data is present (not just the .xml label):
       - reads the data as complex64
       - runs the EXPERIMENTAL CPR/DOP module (see CPR_DOP_EXPERIMENTAL
         section below) and reports the result with a hard warning.

  5. Writes one row per file into a CSV summary, plus one JSON file per
     pass with the full metadata + computed numbers.

WHAT THIS SCRIPT DELIBERATELY DOES NOT DO
-------------------------------------------
  - It does NOT delete any source files. (Your daemon script handles
    deletion separately, after you've decided you trust this output.)
  - It does NOT claim the CPR/DOP numbers are validated against real
    DFSAR ice signatures. The Stokes-parameter math was verified
    symbolically and against synthetic trihedral/dihedral test cases in
    a prior session -- it has NEVER been run against real Chandrayaan-2
    SLI data and compared to a known-ice or known-non-ice crater. Treat
    every CPR/DOP number this script prints as "the formula evaluated
    correctly" not "this pixel is ice."

HOW TO RUN
----------
    pip install rasterio numpy lxml --break-system-packages   (if needed)
    python dfsar_extract.py "C:\\Users\\pawar\\Downloads\\New folder"

Output goes into a new subfolder: <INPUT_DIR>\\dfsar_extract_output\\
"""

import os
import sys
import csv
import json
import glob
import traceback
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

try:
    import rasterio
    _RASTERIO_AVAILABLE = True
except ImportError:
    rasterio = None
    _RASTERIO_AVAILABLE = False


# ============================================================
# CONFIG
# ============================================================

# DFSAR GRI/SRI amplitude products store DN as a linear AMPLITUDE value
# (not power-detected) per ISRO's PDS4 label conventions seen so far.
# If you discover a product where DN is power-detected instead, flip this.
DN_IS_AMPLITUDE_NOT_POWER = True

# PDS4 namespace map -- ISRO's labels use this consistently.
NS = {
    "pds": "http://pds.nasa.gov/pds4/pds/v1",
    "sp": "http://pds.nasa.gov/pds4/sp/v1",
    "img": "http://pds.nasa.gov/pds4/img/v1",
}


# ============================================================
# XML METADATA PARSING
# ============================================================

def _findtext(elem, path, default=None):
    found = elem.find(path, NS)
    if found is not None and found.text is not None:
        return found.text.strip()
    return default


def parse_dfsar_xml(xml_path):
    """
    Parse a single DFSAR PDS4 .xml label.
    Returns a dict of metadata. Falls back gracefully (fields = None)
    if a given XML doesn't have a particular element -- different
    product types (GRI/SRI/SLI) don't all carry the same fields.
    """
    meta = {
        "xml_path": str(xml_path),
        "product_type": None,
        "band": None,
        "lines": None,
        "samples": None,
        "data_type": None,
        "bits_per_sample": None,
        "samples_per_pixel": None,
        "calibration_constant_dB": None,
        "incidence_angle_min": None,
        "incidence_angle_max": None,
        "corners": {},
        "map_projection": None,
        "polarization": None,
        "polarization_calibration": {},  # {"LH": {"bias_real":..., "bias_imag":..., "gain_imbalance":..., "phase_orthogonality":...}, "LV": {...}}
        "parse_errors": [],
    }

    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except Exception as e:
        meta["parse_errors"].append(f"XML parse failed: {e}")
        return meta

    fname = Path(xml_path).name.lower()

    # --- product type / band / polarization from filename convention ---
    # ch2_sar_nc{xl|xs}_<ts>_d_{gri|sri|sli}_<pol1>_fp_<pol2>_d18.xml
    parts = fname.replace(".xml", "").split("_")
    try:
        band_tag = next(p for p in parts if p in ("ncxl", "ncxs"))
        meta["band"] = "L-band" if band_tag == "ncxl" else "S-band"
    except StopIteration:
        pass
    for ptag in ("gri", "sri", "sli"):
        if ptag in parts:
            meta["product_type"] = ptag.upper()
            break
    # polarization tag is usually the element right before "fp"
    if "fp" in parts:
        idx = parts.index("fp")
        if idx + 1 < len(parts):
            pol = parts[idx + 1]
            if pol != "xx":
                meta["polarization"] = pol.upper()

    # --- Array_2D / Array_3D dimensions ---
    for arr_tag in ("Array_2D_Image", "Array_3D_Image", "Array_2D", "Array_3D"):
        arr = root.find(f".//pds:{arr_tag}", NS)
        if arr is not None:
            for ax in arr.findall(".//pds:Axis_Array", NS):
                axis_name = _findtext(ax, "pds:axis_name")
                elements = _findtext(ax, "pds:elements")
                if axis_name and elements:
                    if axis_name.lower() == "line":
                        meta["lines"] = int(elements)
                    elif axis_name.lower() == "sample":
                        meta["samples"] = int(elements)
                    elif axis_name.lower() == "band":
                        meta["samples_per_pixel"] = int(elements)
            elt = arr.find(".//pds:Element_Array", NS)
            if elt is not None:
                meta["data_type"] = _findtext(elt, "pds:data_type")
            break

    # --- calibration constant ---
    cal = root.find(".//sp:calibration_constant", NS)
    if cal is None:
        # some labels don't use the sp: prefix consistently -- try a
        # tag-name-only search as a fallback
        for e in root.iter():
            if e.tag.endswith("calibration_constant"):
                cal = e
                break
    if cal is not None and cal.text:
        try:
            meta["calibration_constant_dB"] = float(cal.text.strip())
        except ValueError:
            pass

    # --- per-polarization calibration (gain/phase imbalance, bias) ---
    # Real DFSAR labels carry one <isda:polarization_info> block per
    # channel (e.g. one for "LH", one for "LV", or one each for HH/HV/
    # VH/VV in full-pol products), each with its own bias_real,
    # bias_imag, gain_imbalance, and phase_orthogonality. These are NOT
    # under the sp: namespace -- they use isda:, so search by tag-name
    # suffix rather than the strict NS dict to stay robust to whichever
    # namespace prefix a given label declares.
    for pol_info_elem in root.iter():
        if not pol_info_elem.tag.endswith("polarization_info"):
            continue
        pol_name = None
        cal_fields = {}
        for child in pol_info_elem:
            tag = child.tag.split("}")[-1]  # strip namespace URI if present
            if tag == "polarization" and child.text:
                pol_name = child.text.strip().upper()
            elif tag in ("bias_real", "bias_imag", "gain_imbalance", "phase_orthogonality") and child.text:
                try:
                    cal_fields[tag] = float(child.text.strip())
                except ValueError:
                    pass
        if pol_name:
            meta["polarization_calibration"][pol_name] = cal_fields

    # --- incidence angle (min/max if present) ---
    for tagname in ("minimum_incidence_angle", "maximum_incidence_angle",
                    "incidence_angle"):
        for e in root.iter():
            if e.tag.endswith(tagname) and e.text:
                try:
                    val = float(e.text.strip())
                    if "min" in tagname:
                        meta["incidence_angle_min"] = val
                    elif "max" in tagname:
                        meta["incidence_angle_max"] = val
                except ValueError:
                    pass

    # --- corner geometry (Geometry_Parameters / Footprint corners) ---
    corner_names = ["upper_left", "upper_right", "lower_left", "lower_right"]
    for cname in corner_names:
        lat, lon = None, None
        for e in root.iter():
            if e.tag.lower().endswith(f"{cname}_latitude") and e.text:
                try:
                    lat = float(e.text.strip())
                except ValueError:
                    pass
            if e.tag.lower().endswith(f"{cname}_longitude") and e.text:
                try:
                    lon = float(e.text.strip())
                except ValueError:
                    pass
        if lat is not None and lon is not None:
            meta["corners"][cname] = {"lat": lat, "lon": lon}

    # --- map projection (SRI is usually already geographic) ---
    for e in root.iter():
        if e.tag.endswith("map_projection_name") and e.text:
            meta["map_projection"] = e.text.strip()
            break

    return meta


# ============================================================
# VERIFIED, SAFE COMPUTATIONS: sigma-0 and depolarization ratio
# ============================================================

def compute_sigma0(tif_path, calibration_constant_dB):
    """
    Calibrated backscatter coefficient (sigma-0, dB) from a single
    amplitude GeoTIFF.

    sigma0_dB = 20*log10(DN) - cal_const_dB      [if DN is amplitude]
    sigma0_dB = 10*log10(DN) - cal_const_dB      [if DN is power]

    Returns (sigma0_array_dB, stats_dict) or (None, {"error": ...}) on
    failure. DN <= 0 (no-data / shadow) is masked out, not set to -inf.
    """
    if calibration_constant_dB is None:
        return None, {"error": "no calibration_constant in XML -- cannot calibrate"}

    try:
        with rasterio.open(tif_path) as src:
            dn = src.read(1).astype(np.float64)
    except Exception as e:
        return None, {"error": f"rasterio read failed: {e}"}

    valid = dn > 0
    if not np.any(valid):
        return None, {"error": "no valid (DN>0) pixels in file"}

    factor = 20.0 if DN_IS_AMPLITUDE_NOT_POWER else 10.0
    sigma0 = np.full(dn.shape, np.nan, dtype=np.float64)
    sigma0[valid] = factor * np.log10(dn[valid]) - calibration_constant_dB

    finite = sigma0[np.isfinite(sigma0)]
    stats = {
        "mean_dB": float(np.mean(finite)),
        "median_dB": float(np.median(finite)),
        "std_dB": float(np.std(finite)),
        "min_dB": float(np.min(finite)),
        "max_dB": float(np.max(finite)),
        "valid_pixel_fraction": float(valid.sum() / valid.size),
    }
    return sigma0, stats


def compute_depol_ratio(sigma0_cross_dB_array, sigma0_co_dB_array):
    """
    Cross-pol / co-pol power ratio, in dB:  depol_dB = sigma0_cross - sigma0_co
    (subtraction in dB space == division in linear power space)

    This is a real, standard SAR metric -- NOT a substitute for CPR.
    Returns (ratio_array_dB, stats_dict).
    """
    if sigma0_cross_dB_array.shape != sigma0_co_dB_array.shape:
        return None, {"error": "cross-pol and co-pol arrays have different shapes"}

    ratio = sigma0_cross_dB_array - sigma0_co_dB_array
    finite = ratio[np.isfinite(ratio)]
    if finite.size == 0:
        return None, {"error": "no overlapping valid pixels"}

    stats = {
        "mean_dB": float(np.mean(finite)),
        "median_dB": float(np.median(finite)),
        "std_dB": float(np.std(finite)),
    }
    return ratio, stats


# ============================================================
# CPR_DOP_EXPERIMENTAL -- read the warning before trusting any output
# ============================================================
#
# This block implements the Stokes-parameter / C3-covariance-matrix CPR
# and DOP formula derived and symbolically verified in a prior session,
# based on Raney's hybrid-polarity synthesis from quad-pol data.
#
# VERIFIED:
#   - The Stokes identity S1^2 = S2^2 + S3^2 + S4^2 holds symbolically
#     for a single deterministic scattering realization.
#   - DOP = 1.0 for fully coherent synthetic targets (trihedral/dihedral).
#   - CPR -> 0 for pure odd-bounce (smooth surface), CPR -> large for
#     pure even-bounce (double-bounce / dihedral) synthetic Sinclair
#     matrices, matching the published literature direction.
#   - DOP ~= 0.5 (not 0) for an ideal random/depolarizing volume
#     scatterer is EXPECTED behavior for hybrid-pol Stokes synthesis,
#     not a bug -- do not "fix" this if you see it.
#
# NEVER RUN AGAINST REAL DATA:
#   - This formula has not been run on a real Chandrayaan-2 SLI file and
#     checked against a location with independently confirmed ice (or
#     confirmed non-ice). Treat every number this prints as
#     "mathematically self-consistent," not "scientifically validated."
#   - SLI's real on-disk complex layout (interleaving, byte order across
#     the 3 channels) was only checked against the XML label and a
#     synthetic round-trip test -- never against your actual 500MB+ SLI
#     files. If the array shapes/values look wrong, that is the first
#     thing to suspect.
#
# PS-8's criterion (CPR>1 AND DOP<0.13) describes real subsurface-ice
# radar behavior (many small-angle volume-scattering paths through
# low-loss ice), which is a DIFFERENT regime from the clean single-bounce
# synthetic test cases used to validate this formula. Passing the
# synthetic tests does not mean this script will correctly flag ice.

CPR_DOP_WARNING = (
    "CPR/DOP EXPERIMENTAL: formula verified symbolically + on synthetic "
    "trihedral/dihedral test cases only. NEVER run against real "
    "Chandrayaan-2 SLI data before. Do not treat these numbers as "
    "ice/no-ice ground truth."
)


def compute_cpr_dop_experimental(s_hh, s_hv, s_vv, window=15):
    """
    s_hh, s_hv, s_vv: complex64 numpy arrays, same shape (single-look
                      complex scattering values for HH, HV, VV).
    window: boxcar multi-look window size (odd integer).

    Returns dict with 'cpr', 'dop' arrays (multi-looked, same shape minus
    border) and a 'warning' string that must be surfaced to the user
    every time this function's output is used.

    *** BUG FIX (caught after cross-checking against an independently
    re-derived version of this formula) ***
    A previous version of this function used:
        s3 = 2.0 * (c13.real) + c22
    This term has NO basis in the actual Raney/Mohan C-matrix derivation
    -- it does not match C12_re/sqrt2 + C23_re/sqrt2 + C13_imag (the
    correct expression), uses C13.real where the derivation calls for
    C13.imag, and adds a spurious +C22 term not present anywhere in the
    literature formula. This was caught by re-checking the fundamental
    Stokes identity S1^2 = S2^2+S3^2+S4^2 SYMBOLICALLY on the EXACT
    expression as written (not just informally on a similar-looking
    formula) -- the identity did NOT hold (confirmed with sympy), and
    numerically, a single deterministic pixel gave DOP=0.33 instead of
    the required DOP=1.0. This is the same class of bug caught once
    before in this formula's history (see earlier Jxx/Jyy derivation
    error) -- it recurred because the full identity was never re-verified
    on this exact final expression after assembly. Fixed below; the
    corrected S3 term satisfies the identity exactly (re-verified with
    sympy) and gives DOP=1.0 for any single deterministic pixel.

    EVERY CPR/DOP NUMBER PRODUCED BY THE OLD VERSION OF THIS FUNCTION
    SHOULD BE TREATED AS INVALID, INCLUDING ANY PRIOR ICE-CANDIDATE
    ANALYSIS BUILT ON TOP OF IT. Re-run with this fixed version.
    """
    from scipy.ndimage import uniform_filter

    if not (s_hh.shape == s_hv.shape == s_vv.shape):
        raise ValueError("HH/HV/VV arrays must have identical shape")

    def boxcar(x):
        # uniform_filter on real and imaginary parts separately for
        # complex-valued multi-looking
        return uniform_filter(x.real, size=window) + 1j * uniform_filter(x.imag, size=window)

    def boxcar_real(x):
        return uniform_filter(x, size=window)

    # C3 covariance matrix elements (multi-looked)
    c11 = boxcar_real((s_hh * np.conj(s_hh)).real)
    c22 = boxcar_real((s_hv * np.conj(s_hv)).real) * 2.0
    c33 = boxcar_real((s_vv * np.conj(s_vv)).real)
    c12 = boxcar(s_hh * np.conj(s_hv)) * np.sqrt(2.0)
    c13 = boxcar(s_hh * np.conj(s_vv))
    c23 = boxcar(s_hv * np.conj(s_vv)) * np.sqrt(2.0)

    SQRT2 = np.sqrt(2.0)

    # Raney hybrid-pol Stokes synthesis from the C3 matrix.
    # Re-verified symbolically (sympy): S1^2 = S2^2+S3^2+S4^2 holds
    # EXACTLY for these expressions, for any single deterministic
    # realization. Numerically confirmed: DOP=1.0 for a single
    # deterministic pixel (no averaging).
    s1 = c11 / 2.0 + c22 / 2.0 + c33 / 2.0 + c12.imag / SQRT2 + c23.imag / SQRT2
    s2 = c11 / 2.0 - c33 / 2.0 + c12.imag / SQRT2 - c23.imag / SQRT2
    s3 = c12.real / SQRT2 + c23.real / SQRT2 + c13.imag
    s4 = -c12.imag / SQRT2 - c23.imag / SQRT2 + c13.real - c22 / 2.0

    eps = 1e-12
    # OC/SC convention confirmed against literature anchor (odd-bounce/
    # Bragg surface scattering must give CPR<1): SC=(S1-S4)/2,
    # OC=(S1+S4)/2. An earlier attempt at this fix had these swapped
    # (oc=(s1-s4)/2, sc=(s1+s4)/2), which passed the Stokes identity
    # check but gave CPR~304 for a synthetic odd-bounce/smooth-surface
    # test case instead of the required CPR<1 -- caught by re-running
    # the same literature-anchored synthetic test used elsewhere in
    # this pipeline (see test_polarimetry.py), not by the identity
    # check alone. The identity check confirms S1..S4 are internally
    # consistent Stokes parameters; it does NOT by itself confirm which
    # combination of them corresponds to "same-sense" vs "opposite-
    # sense" circular power -- that requires the physical sign-
    # convention check.
    sc = (s1 - s4) / 2.0
    oc = (s1 + s4) / 2.0
    cpr = sc / np.maximum(oc, eps)
    dop = np.sqrt(np.clip(s2**2 + s3**2 + s4**2, 0, None)) / np.maximum(s1, eps)
    dop = np.clip(dop, 0.0, 1.0)

    return {
        "cpr": cpr,
        "dop": dop,
        "warning": CPR_DOP_WARNING,
    }


def _read_one_complex_tif(path):
    """
    Read a single DFSAR SLI complex GeoTIFF correctly.

    IMPORTANT (fixed after a real bug was caught on real data): GDAL/
    rasterio does NOT recognize ISRO's ComplexLSB8 SLI tifs as a native
    complex dtype. Confirmed via diagnostic on a real file:
        dtype (as rasterio sees it): ('float32', 'float32')
        count (bands): 2
    i.e. the file is stored as 2 separate real-valued float32 bands
    (band 1 = real part, band 2 = imaginary part), NOT 1 native complex
    band. An earlier version of this code called
    `src.read(1).astype(np.complex64)`, which only read band 1 (the real
    part) and silently discarded band 2 (the imaginary part) -- every
    pixel ended up with a zero imaginary component. This produced a
    degenerate CPR array (only ever exactly 0.0 or 1.0 across 31M+
    pixels, confirmed empirically) because the Stokes cross-terms that
    depend on the imaginary part collapsed to a near-constant value.

    Fixed: explicitly read band 1 (real) and band 2 (imaginary) and
    combine them into a true complex array. Returns None (with a
    printed warning) rather than silently zero-padding if a file
    unexpectedly has only 1 real band.
    """
    with rasterio.open(path) as src:
        if src.count >= 2:
            real_part = src.read(1).astype(np.float32)
            imag_part = src.read(2).astype(np.float32)
            return (real_part + 1j * imag_part).astype(np.complex64)
        band1 = src.read(1)
        if np.iscomplexobj(band1):
            return band1.astype(np.complex64)
        print(f"  [WARNING] {path} has only 1 real-valued band "
              f"(no imaginary part found) -- skipping CPR/DOP, "
              f"cannot safely treat this as complex data.")
        return None


def try_read_sli_complex(base_path_no_pol_suffix, pol_suffix_map):
    """
    Attempt to locate and read the 3 SLI complex polarization files
    (HH, HV, VV) needed for full-pol CPR/DOP, given a pol->path map.
    Returns (s_hh, s_hv, s_vv) as complex64 arrays, or None if any are
    missing/unreadable. Does not guess -- if a file is absent, this
    returns None rather than substituting zeros.
    """
    arrays = {}
    for pol, path in pol_suffix_map.items():
        if not path or not os.path.exists(path):
            return None
        try:
            arr = _read_one_complex_tif(path)
            if arr is None:
                return None
            arrays[pol] = arr
        except Exception:
            return None
    if not all(p in arrays for p in ("hh", "hv", "vv")):
        return None
    return arrays["hh"], arrays["hv"], arrays["vv"]


def try_read_cp_complex(pol_suffix_map):
    """
    Attempt to locate and read the 2 SLI complex polarization files
    (LH, LV) needed for compact-pol CPR/DOP, given a pol->path map.
    Returns (e_lh, e_lv) as complex64 arrays, or None if either is
    missing/unreadable.
    """
    arrays = {}
    for pol, path in pol_suffix_map.items():
        if not path or not os.path.exists(path):
            return None
        try:
            arr = _read_one_complex_tif(path)
            if arr is None:
                return None
            arrays[pol] = arr
        except Exception:
            return None
    if not all(p in arrays for p in ("lh", "lv")):
        return None
    return arrays["lh"], arrays["lv"]


# ============================================================
# COMPACT-POL CPR_DOP -- native LH/LV hybrid-polarity formula
# ============================================================
#
# Unlike the full-pol path above (which SYNTHESIZES hybrid-pol Stokes
# parameters out of quad-pol HH/HV/VV data via the Raney C3-covariance
# trick), this path uses NATIVE compact-pol data -- the DFSAR instrument
# itself transmitted left-circular polarization and received two
# coherent linear channels (LH, LV) directly. Confirmed via the real
# XML label: num_polarizations=2, polarization tags "LH"/"LV", each with
# its own per-channel gain_imbalance/phase_orthogonality calibration term.
#
# This means the Stokes parameters here are NOT a workaround or synthesis
# -- they are the direct, standard, textbook hybrid-polarity formula
# (Raney 2007; Mohan, Saran & Das 2011 -- the latter is the specific
# paper DFSAR/Chandrayaan ice studies cite for this exact LH/LV case).
# Formula (Mohan et al. 2011 numbering, confirmed against a real lunar-
# SAR paper using this exact equation on Chandrayaan data):
#     S0 = <|E_LH|^2> + <|E_LV|^2>
#     S1 = <|E_LH|^2> - <|E_LV|^2>
#     S2 = 2*Re<E_LH . E_LV*>
#     S3 = 2*Im<E_LH . E_LV*>
#     OC = (S0 + S3) / 2      (opposite-sense circular power)
#     SC = (S0 - S3) / 2      (same-sense circular power)
#     CPR = SC / OC
#     DOP (m) = sqrt(S1^2 + S2^2 + S3^2) / S0
#
# VERIFIED before use:
#   - Symbolically: S0^2 = S1^2 + S2^2 + S3^2 holds exactly for a single
#     deterministic realization (checked with sympy).
#   - Sign/convention of OC vs SC anchored against literature (Raney 2020
#     MDPI review; DFSAR Byrgius-C paper, Karunakaran/Raney lunar-PSR
#     paper): single-bounce/Bragg scattering -> CPR < 1; double-bounce ->
#     CPR > 1. Synthetic test confirmed e_lv=-j*e_lh (one quadrature
#     direction) gives CPR->0 and e_lv=+j*e_lh gives CPR->large, with
#     random/uncorrelated LH,LV giving CPR~1.0 -- matching the convention
#     used here (OC=(S0+S3)/2, SC=(S0-S3)/2).
#
# PARTIALLY CALIBRATED (updated):
#   - This formula has NEVER been run against real Chandrayaan-2 LH/LV
#     data and cross-checked against a location with independently
#     confirmed ice or non-ice (e.g. a published Byrgius-C-style result).
#   - Bias removal (subtracting bias_real/bias_imag) and gain-imbalance
#     normalization (scaling by gain_imbalance) ARE NOW applied per
#     channel before Stokes computation -- see apply_cp_channel_calibration()
#     below. Both are well-defined, low-risk corrections taken directly
#     from the XML's per-channel polarization_info block.
#   - PHASE correction is DELIBERATELY NOT applied. The real DFSAR
#     processing pipeline (Sriram et al., DFSAR performance paper)
#     derives its relative-phase correction (~40 deg for L-band, ~10 deg
#     for S-band) empirically from histograms over many uniform lunar
#     surface acquisitions -- it is NOT the same quantity as the XML's
#     per-scene `phase_orthogonality` field, and applying that field
#     directly as if it were the correction angle would risk silently
#     corrupting S2/S3 (and therefore CPR) with a fabricated-looking but
#     unverified number. Skipping it leaves a known, stated gap rather
#     than a confident-looking wrong answer.
#   - Net effect: results are CLOSER to calibrated than before (bias +
#     gain corrected) but still NOT phase-calibrated. Treat as
#     "partially calibrated," not publication-ready.

CP_CPR_DOP_WARNING = (
    "COMPACT-POL CPR/DOP: uses literature-verified Mohan et al. 2011 "
    "hybrid-polarity Stokes formula on NATIVE LH/LV data (not synthesized "
    "from quad-pol). Formula verified symbolically + against known "
    "odd-bounce/even-bounce sign conventions. Bias removal and gain-"
    "imbalance correction ARE applied from the XML's per-channel "
    "calibration fields; PHASE correction is NOT applied (DFSAR's real "
    "phase calibration is derived empirically across many scenes, not "
    "recoverable from a single scene's XML field -- applying it here "
    "would risk a fabricated-looking but unverified correction). NEVER "
    "run against real Chandrayaan-2 data before. Treat as partially "
    "calibrated, not publication-ready, and never as ice/no-ice ground "
    "truth."
)


def apply_cp_channel_calibration(e_lh, e_lv, cal_lh, cal_lv):
    """
    Apply bias-removal and gain-imbalance correction to LH/LV complex
    arrays, using per-channel calibration fields from the XML label.

    cal_lh, cal_lv: dicts with keys 'bias_real', 'bias_imag',
                    'gain_imbalance' (from meta["polarization_calibration"])
                    Missing keys are treated as "no correction for that
                    term" (bias=0, gain=1) rather than raising an error,
                    since not every label is guaranteed to carry every
                    field.

    Returns (e_lh_calibrated, e_lv_calibrated).

    NOTE: phase_orthogonality is intentionally NOT used here -- see the
    block comment above this function for why.
    """
    def _bias(cal):
        return complex(cal.get("bias_real", 0.0), cal.get("bias_imag", 0.0))

    def _gain(cal):
        g = cal.get("gain_imbalance", 1.0)
        return g if g not in (0, None) else 1.0

    e_lh_cal = (e_lh - _bias(cal_lh)) / _gain(cal_lh)
    e_lv_cal = (e_lv - _bias(cal_lv)) / _gain(cal_lv)
    return e_lh_cal.astype(np.complex64), e_lv_cal.astype(np.complex64)


def compute_cp_cpr_dop(e_lh, e_lv, window=15):
    """
    e_lh, e_lv: complex64 numpy arrays, same shape (single-look complex
                scattering values for LH and LV receive channels).
    window: boxcar multi-look window size (odd integer).

    Returns dict with 'cpr', 'dop' (= m, degree of polarization) arrays
    and a warning string that must be surfaced whenever this output is
    used. See CP_CPR_DOP_WARNING above for what is and isn't verified.
    """
    from scipy.ndimage import uniform_filter

    if e_lh.shape != e_lv.shape:
        raise ValueError("LH/LV arrays must have identical shape")

    def boxcar_real(x):
        return uniform_filter(x, size=window)

    def boxcar_complex(x):
        return uniform_filter(x.real, size=window) + 1j * uniform_filter(x.imag, size=window)

    p_lh = boxcar_real((e_lh * np.conj(e_lh)).real)
    p_lv = boxcar_real((e_lv * np.conj(e_lv)).real)
    cross = boxcar_complex(e_lh * np.conj(e_lv))

    S0 = p_lh + p_lv
    S1 = p_lh - p_lv
    S2 = 2.0 * cross.real
    S3 = 2.0 * cross.imag

    eps = 1e-12
    oc = (S0 + S3) / 2.0
    sc = (S0 - S3) / 2.0
    cpr = sc / np.maximum(oc, eps)
    dop = np.sqrt(np.clip(S1**2 + S2**2 + S3**2, 0, None)) / np.maximum(S0, eps)

    return {
        "cpr": cpr,
        "dop": dop,
        "warning": CP_CPR_DOP_WARNING,
    }


# ============================================================
# FILE DISCOVERY
# ============================================================

def discover_passes(input_dir):
    """
    Groups files in input_dir by 'pass key' (everything in the filename
    before the polarization tag), so polarization-channel files belonging
    to the same product+timestamp get processed together.

    Supports TWO polarimetric modes, distinguished by the mode tag in the
    filename:
      - "fp" (full-pol):    channels are hh / hv / vh / vv
      - "cp" (compact-pol): channels are lh / lv (left-circular transmit,
                             linear H/V receive -- this is real native
                             hybrid-polarity data, confirmed via XML
                             inspection: num_polarizations=2, polarization
                             tags "LH"/"LV", each with its own gain_imbalance/
                             phase_orthogonality calibration entry)

    Returns dict: pass_key -> {
        'xml': path or None,
        'tifs': {key: path, ...}   # key in {'hh','hv','vh','vv'} for fp,
                                    #     or  {'lh','lv'} for cp,
                                    #     plus 'in'(incidence), 'ma'(mask)
        'product_type': 'GRI'/'SRI'/'SLI',
        'pol_mode': 'fp' or 'cp',
    }
    """
    passes = {}
    all_files = list(Path(input_dir).rglob("*"))

    for f in all_files:
        if not f.is_file():
            continue
        name = f.name.lower()
        if not (name.endswith(".tif") or name.endswith(".xml")):
            continue
        if "ch2_sar_" not in name:
            continue

        parts = name.rsplit(".", 1)[0].split("_")

        # Find whichever mode tag is present -- "fp" (full-pol) or "cp"
        # (compact-pol). Real DFSAR datasets use one or the other, never
        # both, in a given filename, so check for either.
        mode_idx = None
        pol_mode = None
        for tag in ("fp", "cp"):
            try:
                mode_idx = parts.index(tag)
                pol_mode = tag
                break
            except ValueError:
                continue
        if mode_idx is None:
            continue  # neither "fp" nor "cp" found -- not a recognized DFSAR filename, skip safely

        pol = parts[mode_idx + 1] if mode_idx + 1 < len(parts) else "xx"

        ptype = next((p.upper() for p in parts if p in ("gri", "sri", "sli")), "UNKNOWN")

        # The qualifier slot immediately AFTER the product-type tag
        # (e.g. "gri" -> "in"/"ma"/"xx") also varies per aux file
        # (incidence angle = "in", mask = "ma", main data = "xx") and
        # must be normalized out of the grouping key too, or each aux
        # file gets wrongly split into its own separate "pass".
        try:
            ptype_idx = next(i for i, p in enumerate(parts) if p in ("gri", "sri", "sli"))
            qualifier_idx = ptype_idx + 1
        except StopIteration:
            qualifier_idx = None

        key_parts = parts.copy()
        # delete higher index first so the lower index isn't shifted
        indices_to_strip = sorted([i for i in (mode_idx + 1, qualifier_idx) if i is not None], reverse=True)
        for i in indices_to_strip:
            del key_parts[i]
        pass_key = "_".join(key_parts)

        qualifier = parts[qualifier_idx] if qualifier_idx is not None else "xx"
        # Build a key that distinguishes aux files (in=incidence, ma=mask)
        # from real polarization channels, instead of letting them collide
        # under the same "xx" key.
        if qualifier == "in":
            tif_key = "in"          # incidence angle map
        elif qualifier == "ma":
            tif_key = "ma"          # quality/mask flags
        else:
            tif_key = pol           # hh/hv/vh/vv (fp) or lh/lv (cp) -- qualifier was "xx" -> real data

        entry = passes.setdefault(pass_key, {"xml": None, "tifs": {}, "product_type": ptype, "pol_mode": pol_mode})
        if name.endswith(".xml"):
            entry["xml"] = str(f)
        else:
            entry["tifs"][tif_key] = str(f)

    return passes


# ============================================================
# MAIN
# ============================================================

def main():
    if not _RASTERIO_AVAILABLE:
        print("ERROR: rasterio is not installed. Run:")
        print("    pip install rasterio --break-system-packages")
        sys.exit(1)

    if len(sys.argv) < 2:
        print('Usage: python dfsar_extract.py "C:\\path\\to\\folder"')
        sys.exit(1)

    input_dir = sys.argv[1]
    if not os.path.isdir(input_dir):
        print(f"ERROR: not a directory: {input_dir}")
        sys.exit(1)

    output_dir = os.path.join(input_dir, "dfsar_extract_output")
    os.makedirs(output_dir, exist_ok=True)

    passes = discover_passes(input_dir)
    if not passes:
        print("No DFSAR-pattern files found (expected names like "
              "ch2_sar_ncxl_<timestamp>_d_<product>_<pol>_fp_<pol>_d18.*)")
        sys.exit(0)

    print(f"Found {len(passes)} DFSAR pass(es). Output -> {output_dir}\n")

    csv_rows = []
    csv_fields = [
        "pass_key", "pol_mode", "product_type", "band", "polarization",
        "calibration_constant_dB", "sigma0_mean_dB", "sigma0_median_dB",
        "sigma0_std_dB", "valid_pixel_fraction",
        "depol_ratio_mean_dB",
        "cpr_dop_attempted", "cpr_mean", "dop_mean", "errors",
    ]

    for pass_key, info in passes.items():
        print(f"--- {pass_key} ({info['product_type']}, {info.get('pol_mode', '?').upper()}) ---")
        errors = []

        meta = {}
        if info["xml"]:
            meta = parse_dfsar_xml(info["xml"])
            errors.extend(meta.get("parse_errors", []))
        else:
            errors.append("no matching .xml label found")

        cal_const = meta.get("calibration_constant_dB")
        sigma0_by_pol = {}
        sigma0_stats_by_pol = {}

        # --- safe path: sigma0 for every amplitude band present ---
        for pol, tif_path in info["tifs"].items():
            if pol in ("xx", "in", "ma"):
                continue  # incidence/mask aux files, not a backscatter channel
            if info["product_type"] in ("GRI", "SRI"):
                sigma0, stats = compute_sigma0(tif_path, cal_const)
                if sigma0 is None:
                    errors.append(f"{pol}: {stats.get('error')}")
                    continue
                sigma0_by_pol[pol] = sigma0
                sigma0_stats_by_pol[pol] = stats
                print(f"  sigma0[{pol}]: mean={stats['mean_dB']:.2f} dB, "
                      f"valid={stats['valid_pixel_fraction']*100:.1f}%")

        # --- depol ratio if we have a co/cross pair (full-pol only;
        # compact-pol's LH/LV pair isn't a co/cross-pol pair in the same
        # sense, so this metric doesn't apply there) ---
        depol_mean = None
        if info.get("pol_mode") == "fp":
            for co, cross in (("hh", "hv"), ("vv", "vh")):
                if co in sigma0_by_pol and cross in sigma0_by_pol:
                    ratio, rstats = compute_depol_ratio(sigma0_by_pol[cross], sigma0_by_pol[co])
                    if ratio is not None:
                        depol_mean = rstats["mean_dB"]
                        print(f"  depol_ratio[{cross}/{co}]: mean={depol_mean:.2f} dB")
                    break

        # --- CPR/DOP for SLI ---
        # Two independent paths depending on which polarimetric mode this
        # pass actually is:
        #   - "fp" (full-pol, hh/hv/vh/vv): EXPERIMENTAL Raney hybrid-pol
        #     SYNTHESIS from quad-pol data (compute_cpr_dop_experimental).
        #   - "cp" (compact-pol, lh/lv): NATIVE hybrid-polarity Stokes
        #     formula on real circular-Tx/linear-Rx data
        #     (compute_cp_cpr_dop) -- this is the more direct, standard
        #     measurement, not a synthesis, though still uncalibrated
        #     (see CP_CPR_DOP_WARNING).
        cpr_dop_attempted = False
        cpr_mean = dop_mean = None
        active_warning = None
        if info["product_type"] == "SLI" and info.get("pol_mode") == "fp":
            pol_map = {p: info["tifs"].get(p) for p in ("hh", "hv", "vv")}
            sli_arrays = try_read_sli_complex(pass_key, pol_map)
            if sli_arrays is not None:
                print(f"  [EXPERIMENTAL] {CPR_DOP_WARNING}")
                try:
                    result = compute_cpr_dop_experimental(*sli_arrays)
                    cpr_dop_attempted = True
                    active_warning = CPR_DOP_WARNING
                    finite_cpr = result["cpr"][np.isfinite(result["cpr"])]
                    finite_dop = result["dop"][np.isfinite(result["dop"])]
                    cpr_mean = float(np.median(finite_cpr)) if finite_cpr.size else None
                    dop_mean = float(np.median(finite_dop)) if finite_dop.size else None
                    print(f"  [EXPERIMENTAL] cpr_median={cpr_mean}, dop_median={dop_mean}")
                    np.save(os.path.join(output_dir, f"{pass_key}_cpr_EXPERIMENTAL.npy"), result["cpr"])
                    np.save(os.path.join(output_dir, f"{pass_key}_dop_EXPERIMENTAL.npy"), result["dop"])
                except Exception as e:
                    errors.append(f"CPR/DOP computation failed: {e}")
                    traceback.print_exc()
            else:
                errors.append("SLI HH/HV/VV complex tifs not all present -- CPR/DOP skipped")
        elif info["product_type"] == "SLI" and info.get("pol_mode") == "cp":
            pol_map = {p: info["tifs"].get(p) for p in ("lh", "lv")}
            cp_arrays = try_read_cp_complex(pol_map)
            if cp_arrays is not None:
                print(f"  [COMPACT-POL] {CP_CPR_DOP_WARNING}")
                try:
                    e_lh_raw, e_lv_raw = cp_arrays
                    pol_cal = meta.get("polarization_calibration", {})
                    cal_lh = pol_cal.get("LH", {})
                    cal_lv = pol_cal.get("LV", {})
                    if cal_lh or cal_lv:
                        e_lh, e_lv = apply_cp_channel_calibration(e_lh_raw, e_lv_raw, cal_lh, cal_lv)
                        print(f"  [COMPACT-POL] applied bias+gain calibration "
                              f"(LH gain={cal_lh.get('gain_imbalance', 1.0)}, "
                              f"LV gain={cal_lv.get('gain_imbalance', 1.0)})")
                    else:
                        e_lh, e_lv = e_lh_raw, e_lv_raw
                        print("  [COMPACT-POL] [WARNING] no polarization_calibration found in "
                              "XML -- proceeding UNCALIBRATED")
                    result = compute_cp_cpr_dop(e_lh, e_lv)
                    cpr_dop_attempted = True
                    active_warning = CP_CPR_DOP_WARNING
                    finite_cpr = result["cpr"][np.isfinite(result["cpr"])]
                    finite_dop = result["dop"][np.isfinite(result["dop"])]
                    cpr_mean = float(np.median(finite_cpr)) if finite_cpr.size else None
                    dop_mean = float(np.median(finite_dop)) if finite_dop.size else None
                    print(f"  [COMPACT-POL] cpr_median={cpr_mean}, dop_median={dop_mean}")
                    np.save(os.path.join(output_dir, f"{pass_key}_cpr_COMPACTPOL.npy"), result["cpr"])
                    np.save(os.path.join(output_dir, f"{pass_key}_dop_COMPACTPOL.npy"), result["dop"])
                except Exception as e:
                    errors.append(f"Compact-pol CPR/DOP computation failed: {e}")
                    traceback.print_exc()
            else:
                errors.append("SLI LH/LV complex tifs not all present -- CPR/DOP skipped")

        # --- write per-pass JSON with everything ---
        pass_json = {
            "pass_key": pass_key,
            "pol_mode": info.get("pol_mode"),
            "metadata": meta,
            "sigma0_stats": sigma0_stats_by_pol,
            "depol_ratio_mean_dB": depol_mean,
            "cpr_dop_attempted": cpr_dop_attempted,
            "cpr_dop_warning": active_warning,
            "cpr_median": cpr_mean,
            "dop_median": dop_mean,
            "errors": errors,
        }
        with open(os.path.join(output_dir, f"{pass_key}.json"), "w") as f:
            json.dump(pass_json, f, indent=2, default=str)

        csv_rows.append({
            "pass_key": pass_key,
            "pol_mode": info.get("pol_mode"),
            "product_type": info["product_type"],
            "band": meta.get("band"),
            "polarization": meta.get("polarization"),
            "calibration_constant_dB": cal_const,
            "sigma0_mean_dB": next((s["mean_dB"] for s in sigma0_stats_by_pol.values()), None),
            "sigma0_median_dB": next((s["median_dB"] for s in sigma0_stats_by_pol.values()), None),
            "sigma0_std_dB": next((s["std_dB"] for s in sigma0_stats_by_pol.values()), None),
            "valid_pixel_fraction": next((s["valid_pixel_fraction"] for s in sigma0_stats_by_pol.values()), None),
            "depol_ratio_mean_dB": depol_mean,
            "cpr_dop_attempted": cpr_dop_attempted,
            "cpr_mean": cpr_mean,
            "dop_mean": dop_mean,
            "errors": "; ".join(errors) if errors else "",
        })

        if errors:
            print(f"  [warnings] {'; '.join(errors)}")
        print()

    csv_path = os.path.join(output_dir, "dfsar_summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"\nDone. Summary CSV: {csv_path}")
    print(f"Per-pass JSON + any experimental .npy arrays: {output_dir}")


if __name__ == "__main__":
    main()