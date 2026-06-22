"""
dfsar_hybrid.py — Hybrid-pol (compact-pol) CPR/DOP from genuine LH/LV
complex SLI data. This is the DIRECT case (Raney hybrid-polarity SAR
architecture): DFSAR transmits left-circular, receives two orthogonal
LINEAR channels (LH, LV). This is NOT the quad-pol-synthesized hybrid
case in dfsar_polarimetry.py (which simulates hybrid-pol FROM HH/HV/VV
quad-pol data) -- here we have the real thing, so the math is simpler
and more direct: a 2x2 C2 covariance matrix instead of a 3x3 C3.

Reference: R.K. Raney, "Synthetic aperture radar hybrid-polarity method
and architecture for obtaining the Stokes parameters of a backscattered
field" (US Patent 7,746,267); Raney et al. 2012 JGR (m-chi decomposition
paper). Matches MIDAS's Convert->C2(Hybrid) + Process->m-Delta/m-Chi(CP)
pipeline (see MIDAS Getting Started doc, Hybrid-Pol section).

---------------------------------------------------------------------
DERIVATION (verified symbolically -- Stokes identity S1^2=S2^2+S3^2+S4^2
holds EXACTLY for a deterministic/coherent single realization, same
verification standard as the quad-pol module):

    C11 = <|LH|^2>
    C22 = <|LV|^2>
    C12 = <LH * conj(LV)>      (complex cross-correlation)

    S1 = C11 + C22                    (total power)
    S2 = C11 - C22
    S3 = 2 * Re(C12)
    S4 = -2 * Im(C12)

    CPR = (S1 - S4) / (S1 + S4)        [Raney patent eq. 8, "mu_C"]
    DOP = sqrt(S2^2 + S3^2 + S4^2) / S1  [Raney patent eq. 6, "m"]
    delta (relative phase) = atan2(S4, S3)   [Raney patent eq. 9]

NOTE ON CPR SIGN: this is the SAME functional form as the quad-pol
module's compute_cpr_dop (CPR=(S1-S4)/(S1+S4)), which makes sense --
both are computing the same physical quantity (same-sense vs opposite-
sense circular power ratio), just from genuinely-measured vs simulated
Stokes parameters. The quad-pol module's empirically-validated sign
convention (odd-bounce -> low CPR, even-bounce -> high CPR, matching
the published double-bounce/ice-anomaly literature) should carry over
directly since the underlying physical definition is identical.
---------------------------------------------------------------------
"""

import numpy as np
from scipy.ndimage import uniform_filter


def _boxcar(arr_real: np.ndarray, win: int) -> np.ndarray:
    if win <= 1:
        return arr_real
    return uniform_filter(arr_real, size=win, mode='reflect')


def _ml_power(c: np.ndarray, win: int) -> np.ndarray:
    return _boxcar(c.real**2 + c.imag**2, win)


def _ml_cross(a: np.ndarray, b: np.ndarray, win: int) -> np.ndarray:
    prod = a * np.conj(b)
    return _boxcar(prod.real, win) + 1j * _boxcar(prod.imag, win)


def lhlv_to_c2(lh: np.ndarray, lv: np.ndarray, window: int = 1) -> dict:
    """
    Build the 2x2 C2 covariance matrix from LH/LV complex SLI data,
    MIDAS-style naming (matches MIDAS's C2 module output: C11.bin,
    C12_Real.bin, C12_Imag.bin, C22.bin, span.bin).
    """
    c11 = _boxcar(lh.real**2 + lh.imag**2, window)
    c22 = _boxcar(lv.real**2 + lv.imag**2, window)
    c12 = _ml_cross(lh, lv, window)
    span = c11 + c22

    return {
        'C11': c11.astype(np.float32),
        'C12_Real': c12.real.astype(np.float32),
        'C12_Imag': c12.imag.astype(np.float32),
        'C22': c22.astype(np.float32),
        'span': span.astype(np.float32),
    }


def compute_stokes_hybrid(lh: np.ndarray, lv: np.ndarray, win: int = 7) -> dict:
    """
    Direct fused computation: Stokes parameters from raw LH/LV complex
    arrays with inline multi-looking. Equivalent to
    compute_stokes_hybrid_from_c2(lhlv_to_c2(lh, lv, win)) but avoids
    materializing the intermediate C2 dict -- use this for the
    streaming daemon path; use the C2-based version when you want an
    inspectable intermediate to diff against MIDAS's own C2 output.
    """
    assert lh.shape == lv.shape, "LH and LV arrays must be co-registered (identical shape)"

    p_lh = _ml_power(lh, win)
    p_lv = _ml_power(lv, win)
    cross = _ml_cross(lh, lv, win)

    S1 = p_lh + p_lv
    S2 = p_lh - p_lv
    S3 = 2.0 * cross.real
    S4 = -2.0 * cross.imag

    return {'S1': S1.astype(np.float32), 'S2': S2.astype(np.float32),
            'S3': S3.astype(np.float32), 'S4': S4.astype(np.float32)}


def compute_stokes_hybrid_from_c2(c2: dict) -> dict:
    """Compute Stokes parameters from an already-built C2 dict (staged
    pipeline, matching MIDAS's separate Convert(C2) -> Process(CPR)
    stages -- use this with lhlv_to_c2() for MIDAS comparison/validation."""
    C11 = c2['C11']
    C22 = c2['C22']
    C12_re = c2['C12_Real']
    C12_im = c2['C12_Imag']

    S1 = C11 + C22
    S2 = C11 - C22
    S3 = 2.0 * C12_re
    S4 = -2.0 * C12_im

    return {'S1': S1.astype(np.float32), 'S2': S2.astype(np.float32),
            'S3': S3.astype(np.float32), 'S4': S4.astype(np.float32)}


def compute_cpr_dop_delta(stokes: dict, eps: float = 1e-12):
    """
    Compute CPR, DOP, and relative phase delta from hybrid-pol Stokes
    parameters. Same CPR/DOP formula as the quad-pol module
    (dfsar_polarimetry.compute_cpr_dop) -- see module docstring for why
    that's expected, not a coincidence.
    """
    S1, S2, S3, S4 = stokes['S1'], stokes['S2'], stokes['S3'], stokes['S4']

    cpr = (S1 - S4) / np.maximum(S1 + S4, eps)
    dop = np.sqrt(S2**2 + S3**2 + S4**2) / np.maximum(S1, eps)
    dop = np.clip(dop, 0.0, 1.0)
    delta = np.degrees(np.arctan2(S4, S3))  # Raney patent eq. 9, in degrees

    return cpr.astype(np.float32), dop.astype(np.float32), delta.astype(np.float32)