"""
run_validation.py — Produce our C3 + CPR/DOP outputs from a real SLI
pass, in MIDAS-comparable ENVI .bin/.hdr format, so you can diff them
against MIDAS's own Extract->Convert(C3)->Process(CPR FP) output for
the SAME pass.

HOW TO VALIDATE AGAINST REAL MIDAS:

1. In MIDAS:
   Extract -> Spaceborne -> Chandrayaan-2
     - Polarisation: Full Pol, Band: S Band (matches ncxs_..._fp_ data)
     - Check GRI + SLI boxes, input = parent folder containing
       {browse, data, geometry}, output = some folder, e.g. M:\\midas_out
     - This creates M:\\midas_out\\..._Process\\S_Band\\ with s11_Real.bin
       etc (Sinclair matrix)
   Convert -> C3 Matrix
     - Input = M:\\midas_out\\..._Process\\S_Band  (the Sinclair folder)
     - Output = M:\\midas_out\\..._Process\\S_Band\\C3
     - Window Size = 1 (IMPORTANT: set to 1 to disable MIDAS's blind
       filter so it matches our --window argument exactly; otherwise
       you're comparing different filter windows, not the same math)
   Process -> CPR(FP)
     - Input Dir (S2) = M:\\midas_out\\..._Process\\S_Band   (Sinclair, not C3!)
     - Window Size = 1 (same reason as above)
     - Output: M:\\midas_out\\..._Process\\S_Band\\stokes\\ML\\{cpr.bin, dop.bin, ...}

2. Run this script with --window 1 to match:
     python run_validation.py --sli-dir /path/to/your/sli/tifs --window 1 --out /tmp/our_output

3. Compare:
     python -c "
     from dfsar_c3 import compare_to_midas
     print(compare_to_midas('/tmp/our_output/c3', 'M:/midas_out/.../C3', 'C11'))
     "
   And similarly diff /tmp/our_output/cpr.bin against MIDAS's
   stokes/ML/cpr.bin (read both as raw float32, same shape).

WHAT "GOOD" LOOKS LIKE:
   correlation > 0.999 and mean_abs_diff small relative to the signal's
   own mean -- some difference is expected (window edge handling,
   float32 vs float64 internal precision) but the values should track
   each other almost exactly. If correlation is poor or values are
   systematically offset, the formula/convention differs from MIDAS's
   internal implementation and that needs to be hunted down BEFORE
   trusting either dataset's CPR/DOP for the hackathon submission.
"""

import os
import sys
import argparse
import glob
import numpy as np
import rasterio

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dfsar_c3 import sinclair_to_c3, write_c3_envi
from dfsar_polarimetry import compute_stokes_from_c3, compute_cpr_dop


def find_pol_file(sli_dir: str, pol: str, band: str = 'ncxs') -> str:
    """
    Find the SLI tif for a given polarization (hh/hv/vh/vv) in sli_dir.

    IMPORTANT #1: must require '_sli_' in the filename specifically, not
    just the polarization token -- GRI and SRI files use the exact
    same _hh_/_hv_/_vh_/_vv_ tokens (e.g. '..._d_gri_xx_fp_hh_d18.tif'
    vs '..._d_sli_xx_fp_hh_d18.tif'), so a pattern like '*_hh_*.tif'
    matches all three product types and previously picked GRI by
    alphabetical glob ordering ('gri' < 'sli') instead of SLI.

    IMPORTANT #2: joint L&S passes (folder name 'ch2_sar_ncls_...')
    contain BOTH 'ncxl' (L-band) and 'ncxs' (S-band) SLI files side by
    side. Per the MIDAS Getting Started doc, 'ncxl' is typically the
    L-band HYBRID-POL acquisition (LH/LV complex pairs, not linear
    quad-pol HH/HV/VH/VV) even when the filename carries an '_fp_'
    token from the joint-pass naming -- in practice we've also seen
    L-band SLI show up as float32 (not complex), which is NOT valid
    quad-pol scattering data and would silently corrupt the C3/CPR
    math if used. Default to 'ncxs' (S-band, confirmed ComplexLSB8 in
    the XML label) unless you explicitly pass band='ncxl' AND have
    verified that file is genuinely complex-valued quad-pol data first.
    """
    band_token = f"_{band}_"
    patterns = [
        f"*{band_token}*_sli_*_{pol}_*.tif",
        f"*{band_token}*sli*{pol}*.tif",
    ]
    matches = []
    for pat in patterns:
        matches = glob.glob(os.path.join(sli_dir, pat))
        if matches:
            break

    if not matches:
        # Fall back to any-band match, but warn loudly -- this means the
        # preferred band wasn't found and we're guessing.
        fallback_patterns = [f"*_sli_*_{pol}_*.tif", f"*sli*{pol}*.tif"]
        for pat in fallback_patterns:
            matches = glob.glob(os.path.join(sli_dir, pat))
            if matches:
                break
        if matches:
            print(f"[WARN] No '{band}' SLI match for pol='{pol}' -- "
                  f"falling back to any band: {matches[0]}")

    if not matches:
        raise FileNotFoundError(
            f"No SLI (complex) tif found for polarization '{pol}' in {sli_dir}. "
            f"Found these tifs instead: {glob.glob(os.path.join(sli_dir, '*.tif'))[:10]}"
        )
    if len(matches) > 1:
        print(f"[WARN] Multiple '{band}' SLI matches for pol='{pol}', using first: {matches}")
    return matches[0]


def write_envi(arr: np.ndarray, path_no_ext: str, lines: int, samples: int, dtype_code: int = 4):
    """dtype_code: ENVI data type code. 4 = float32, 6 = complex64."""
    arr.tofile(path_no_ext + '.bin')
    with open(path_no_ext + '.hdr', 'w') as f:
        f.write(f"""ENVI
description = {{generated by run_validation.py}}
samples = {samples}
lines   = {lines}
bands   = 1
header offset = 0
file type = ENVI Standard
data type = {dtype_code}
interleave = bsq
byte order = 0
""")


def read_sli_complex(path: str) -> np.ndarray:
    """
    Read an SLI tif as a complex array, handling BOTH layouts seen in
    the wild for these PDS4 products:

      Layout A: single band, native complex64 dtype
                (src.count == 1, 'complex' in src.dtypes[0])
      Layout B: two bands, real part (band 1) + imaginary part (band 2),
                each float32 (src.count == 2, dtypes == ('float32','float32'))
                -- this is what GDAL on Windows actually reports for at
                least one real-world Chandrayaan-2 SLI download, despite
                the XML label declaring ComplexLSB8. Some GDAL builds /
                versions read the same on-disk bytes differently; rather
                than assume one is "right", we just handle both shapes.

    Raises a clear error for anything else, rather than silently
    misinterpreting amplitude-only (GRI/SRI) data as complex.
    """
    with rasterio.open(path) as src:
        if src.count == 1 and 'complex' in src.dtypes[0]:
            return src.read(1)
        elif src.count == 2 and all(d == 'float32' for d in src.dtypes):
            real = src.read(1)
            imag = src.read(2)
            return (real + 1j * imag).astype(np.complex64)
        else:
            raise ValueError(
                f"Unrecognized SLI layout for {path}: "
                f"count={src.count}, dtypes={src.dtypes}. "
                f"Expected either 1-band complex64, or 2-band float32 (real+imag)."
            )


def run_multi_window(args):
    """
    Compute CPR/DOP at several window sizes on the SAME data, write each
    to its own subfolder, and print comparative stats so you can pick
    a window size by looking at the actual tradeoff (speckle noise vs
    spatial resolution / PSR feature size) instead of guessing.
    """
    print(f"[*] Loading SLI channels from {args.sli_dir} (band={args.band}) ...")
    hh_path = find_pol_file(args.sli_dir, 'hh', band=args.band)
    hv_path = find_pol_file(args.sli_dir, 'hv', band=args.band)
    vv_path = find_pol_file(args.sli_dir, 'vv', band=args.band)
    print(f"    HH: {os.path.basename(hh_path)}")
    print(f"    HV: {os.path.basename(hv_path)}")
    print(f"    VV: {os.path.basename(vv_path)}")

    with rasterio.open(hh_path) as src:
        lines, samples = src.shape
    s11 = read_sli_complex(hh_path)
    s12 = read_sli_complex(hv_path)
    s22 = read_sli_complex(vv_path)
    print(f"[*] Shape: {lines} x {samples}")

    windows = [int(w) for w in args.windows.split(',')]
    os.makedirs(args.out, exist_ok=True)

    print(f"\n{'Window':>8} | {'CPR mean':>14} | {'CPR median':>12} | {'CPR p99':>10} | "
          f"{'DOP mean':>10} | {'DOP median':>10}")
    print('-' * 80)

    for win in windows:
        c3 = sinclair_to_c3(s11, s12, s22, window=win)
        stokes = compute_stokes_from_c3(c3)
        cpr, dop = compute_cpr_dop(stokes)

        # Clip extreme single-pixel outliers for the SUMMARY STATS only
        # (display purposes) -- the saved .bin files keep raw values.
        cpr_display = np.clip(cpr, 0, np.nanpercentile(cpr, 99.9))

        print(f"{win:>8} | {cpr.mean():>14.4f} | {np.median(cpr):>12.4f} | "
              f"{np.nanpercentile(cpr_display, 99):>10.4f} | "
              f"{dop.mean():>10.4f} | {np.median(dop):>10.4f}")

        win_dir = os.path.join(args.out, f"window_{win}")
        os.makedirs(win_dir, exist_ok=True)
        write_envi(cpr, os.path.join(win_dir, 'cpr'), lines, samples)
        write_envi(dop, os.path.join(win_dir, 'dop'), lines, samples)

    print(f"\n[+] Wrote outputs to {args.out}/window_<N>/{{cpr,dop}}.bin for each window size.")
    print(f"    Open each in QGIS/MIDAS Image Viewer side by side to compare visually.")
    print(f"    Larger window = less speckle noise but lower spatial resolution --")
    print(f"    pick the smallest window where the crater/PSR features you care about")
    print(f"    are still clean, not noisy speckle.")


def run(args):
    print(f"[*] Loading SLI channels from {args.sli_dir} (band={args.band}) ...")
    hh_path = find_pol_file(args.sli_dir, 'hh', band=args.band)
    hv_path = find_pol_file(args.sli_dir, 'hv', band=args.band)
    vv_path = find_pol_file(args.sli_dir, 'vv', band=args.band)
    print(f"    HH: {os.path.basename(hh_path)}")
    print(f"    HV: {os.path.basename(hv_path)}")
    print(f"    VV: {os.path.basename(vv_path)}")

    with rasterio.open(hh_path) as src:
        lines, samples = src.shape
    s11 = read_sli_complex(hh_path)
    s12 = read_sli_complex(hv_path)
    s22 = read_sli_complex(vv_path)

    if not (np.iscomplexobj(s11) and np.iscomplexobj(s12) and np.iscomplexobj(s22)):
        print(f"[!] ERROR: read_sli_complex did not return complex data for one or more "
              f"channels. This should not happen -- check read_sli_complex() logic.")
        sys.exit(1)

    print(f"[*] Shape: {lines} x {samples}")
    print(f"[*] Computing C3 (window={args.window}) ...")
    c3 = sinclair_to_c3(s11, s12, s22, window=args.window)

    os.makedirs(args.out, exist_ok=True)
    c3_dir = os.path.join(args.out, 'c3')
    print(f"[*] Writing C3 ENVI files to {c3_dir} ...")
    write_c3_envi(c3, c3_dir, lines, samples)

    print(f"[*] Computing Stokes / CPR / DOP ...")
    stokes = compute_stokes_from_c3(c3)
    cpr, dop = compute_cpr_dop(stokes)

    print(f"[*] Writing CPR/DOP ENVI files to {args.out} ...")
    write_envi(cpr, os.path.join(args.out, 'cpr'), lines, samples)
    write_envi(dop, os.path.join(args.out, 'dop'), lines, samples)
    for key in ['S1', 'S2', 'S3', 'S4']:
        write_envi(stokes[key], os.path.join(args.out, key.lower()), lines, samples)

    print(f"\n[*] Summary stats:")
    print(f"    CPR: mean={np.nanmean(cpr):.4f}  median={np.nanmedian(cpr):.4f}  "
          f"min={np.nanmin(cpr):.4f}  max={np.nanmax(cpr):.4f}")
    print(f"    DOP: mean={np.nanmean(dop):.4f}  median={np.nanmedian(dop):.4f}  "
          f"min={np.nanmin(dop):.4f}  max={np.nanmax(dop):.4f}")
    print(f"\n[+] Done. Now run the equivalent MIDAS pipeline (window={args.window}) "
          f"on the same pass and compare using dfsar_c3.compare_to_midas().")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Validate our C3/CPR/DOP against MIDAS')
    parser.add_argument('--sli-dir', required=True, help='Folder containing SLI HH/HV/VV tifs')
    parser.add_argument('--band', default='ncxs',
                         help="Band token to prefer when both L and S band SLI files are "
                              "present in the same folder (joint L&S passes). Default 'ncxs' "
                              "(S-band) -- confirmed quad-pol complex in this dataset's XML. "
                              "Only use 'ncxl' if you've verified that file is genuinely "
                              "complex-valued first (some L-band SLI in joint passes has been "
                              "observed as float32, which is NOT valid quad-pol input).")
    parser.add_argument('--window', type=int, default=1,
                         help='Boxcar window size. Use 1 to match MIDAS with filtering disabled.')
    parser.add_argument('--windows', default=None,
                         help='Comma-separated list of window sizes to compare side-by-side, '
                              'e.g. "5,7,9,15". If set, overrides --window and runs comparison '
                              'mode: writes cpr.bin/dop.bin for each window into '
                              '<out>/window_<N>/ and prints summary stats for each.')
    parser.add_argument('--out', default='/tmp/dfsar_validation_output')
    args = parser.parse_args()
    if args.windows:
        run_multi_window(args)
    else:
        run(args)