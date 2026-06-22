"""
dfsar_polarimetry.py — Real polarimetric science from Chandrayaan-2 DFSAR
quad-pol complex (SLI) data: Stokes parameters, Circular Polarization
Ratio (CPR), and Degree of Polarization (DOP) — matching the formulas
MIDAS and the published DFSAR lunar-ice literature use.

THIS REQUIRES COMPLEX SLI DATA (HH, HV, VV as complex64 arrays;
reciprocity HV=VH is assumed for natural monostatic backscatter, the
standard assumption in lunar radar polarimetry).
GRI/SRI amplitude-only products CANNOT produce true CPR/DOP — see
README_SCIENCE_NOTES.md for why, and what GRI/SRI *can* legitimately
give you instead (calibrated sigma0, depolarization ratio).

---------------------------------------------------------------------
DERIVATION — C3 covariance matrix -> hybrid-pol Stokes synthesis
(Raney 2007/2012 patents; same approach MIDAS uses: "the covariance
matrix (C3) is converted to a C2 matrix corresponding to Hybrid-Pol
scattering elements, used for computation of Stokes parameters and
CPR" — Putrevu et al., LPSC 2022, the MIDAS software description)
---------------------------------------------------------------------
Lexicographic C3 covariance matrix elements from quad-pol complex
scattering S_HH (=Sxx), S_HV (=Sxy), S_VV (=Syy), with reciprocity
S_HV=S_VH assumed (standard for natural monostatic backscatter), and
<...> denoting multi-look spatial averaging:

    C11 = <|S_HH|^2>
    C22 = 2<|S_HV|^2>
    C33 = <|S_VV|^2>
    C12 = sqrt(2) * <S_HH * conj(S_HV)>
    C13 = <S_HH * conj(S_VV)>
    C23 = sqrt(2) * <S_HV * conj(S_VV)>

Then the simulated hybrid-pol (circular Tx, linear Rx) Stokes vector:

    S1 = C11/2 + C22/2 + C33/2 + Im(C12)/sqrt(2) + Im(C23)/sqrt(2)
    S2 = C11/2 - C33/2 + Im(C12)/sqrt(2) - Im(C23)/sqrt(2)
    S3 = Re(C12)/sqrt(2) + Re(C23)/sqrt(2) + Im(C13)
    S4 = -Im(C12)/sqrt(2) - Im(C23)/sqrt(2) + Re(C13) - C22/2

VERIFIED: this formula satisfies the Stokes identity S1^2 = S2^2 +
S3^2 + S4^2 EXACTLY for any single deterministic (fully coherent,
unaveraged) realization — confirmed symbolically with sympy before
trusting it on real data (see git history / test_polarimetry.py).
An earlier hand-derived intermediate (Jxx+Jyy) version of this module
had a sign error that broke this identity (DOP=0.5 for a fully
polarized deterministic target instead of the correct DOP=1.0) — that
version should never be used; this one has been re-derived from the
patent's literal C-matrix formula and checked against the identity.

Then:
    SC (same-sense circular power)     = (S1 - S4) / 2
    OC (opposite-sense circular power) = (S1 + S4) / 2
    CPR = SC / OC
    DOP = sqrt(S2^2 + S3^2 + S4^2) / S1

Sign convention (SC/OC orientation) is validated empirically against
synthetic trihedral/dihedral Sinclair-matrix test cases in
test_polarimetry.py — re-run that script and check it reports
"ALL CHECKS PASSED" before trusting outputs on real DFSAR data.
---------------------------------------------------------------------
"""

import numpy as np
from scipy.ndimage import uniform_filter


def _boxcar(arr_real: np.ndarray, win: int) -> np.ndarray:
    return uniform_filter(arr_real, size=win, mode='reflect')


def _ml_power(c: np.ndarray, win: int) -> np.ndarray:
    """Multi-looked power <|c|^2>."""
    return _boxcar(c.real**2 + c.imag**2, win)


def _ml_cross(a: np.ndarray, b: np.ndarray, win: int) -> np.ndarray:
    """Multi-looked complex cross-correlation <a * conj(b)>."""
    prod = a * np.conj(b)
    return _boxcar(prod.real, win) + 1j * _boxcar(prod.imag, win)


def compute_stokes_from_c3(c3: dict) -> dict:
    """
    Compute the 4 Stokes parameters from an ALREADY-BUILT C3 dict
    (as returned by dfsar_c3.sinclair_to_c3). This is the MIDAS-staged
    version: multi-looking/boxcar filtering happens once, in the C3
    stage, not again here -- matching MIDAS's Convert(C3) -> Process
    (CPR FP) pipeline split exactly.

    Returns dict with S1, S2, S3, S4 (float32, same shape as input).
    S1 = total power (other conventions call this S0).
    """
    SQRT2 = np.sqrt(2.0)

    C11 = c3['C11']
    C22 = c3['C22']
    C33 = c3['C33']
    C12_re, C12_im = c3['C12_Real'], c3['C12_Imag']
    C13_re, C13_im = c3['C13_Real'], c3['C13_Imag']
    C23_re, C23_im = c3['C23_Real'], c3['C23_Imag']

    S1 = C11/2 + C22/2 + C33/2 + C12_im/SQRT2 + C23_im/SQRT2
    S2 = C11/2 - C33/2 + C12_im/SQRT2 - C23_im/SQRT2
    S3 = C12_re/SQRT2 + C23_re/SQRT2 + C13_im
    S4 = -C12_im/SQRT2 - C23_im/SQRT2 + C13_re - C22/2

    return {'S1': S1.astype(np.float32), 'S2': S2.astype(np.float32),
            'S3': S3.astype(np.float32), 'S4': S4.astype(np.float32)}


def compute_stokes(s_hh: np.ndarray, s_hv: np.ndarray, s_vv: np.ndarray,
                    win: int = 7) -> dict:
    """
    Convenience wrapper: build C3 from raw complex arrays (with
    multi-looking applied inline) and compute Stokes in one call.
    Equivalent to compute_stokes_from_c3(sinclair_to_c3(...)) but
    kept as a single function for the streaming SLI daemon path
    where building an intermediate C3 dict per-chunk is unnecessary
    overhead. For anything you want to validate against MIDAS's own
    C3 output, use dfsar_c3.sinclair_to_c3() + compute_stokes_from_c3()
    instead so the intermediate C3 is inspectable.

    Args:
        s_hh, s_hv, s_vv: complex64/128 arrays, identical shape, co-registered
        win: multi-look boxcar window size in pixels (odd recommended;
             larger window = less speckle noise, less spatial resolution)
    """
    assert s_hh.shape == s_hv.shape == s_vv.shape, \
        "HH, HV, VV arrays must be co-registered (identical shape)"

    SQRT2 = np.sqrt(2.0)

    C11 = _ml_power(s_hh, win)
    C22 = 2.0 * _ml_power(s_hv, win)
    C33 = _ml_power(s_vv, win)
    C12 = SQRT2 * _ml_cross(s_hh, s_hv, win)
    C13 = _ml_cross(s_hh, s_vv, win)
    C23 = SQRT2 * _ml_cross(s_hv, s_vv, win)

    S1 = C11/2 + C22/2 + C33/2 + C12.imag/SQRT2 + C23.imag/SQRT2
    S2 = C11/2 - C33/2 + C12.imag/SQRT2 - C23.imag/SQRT2
    S3 = C12.real/SQRT2 + C23.real/SQRT2 + C13.imag
    S4 = -C12.imag/SQRT2 - C23.imag/SQRT2 + C13.real - C22/2

    return {'S1': S1.astype(np.float32), 'S2': S2.astype(np.float32),
            'S3': S3.astype(np.float32), 'S4': S4.astype(np.float32)}


def compute_cpr_dop(stokes: dict, eps: float = 1e-12):
    """
    Compute CPR (SC/OC) and DOP from Raney Stokes parameters S1..S4.

    CPR = SC/OC = (S1-S4)/(S1+S4)  -- validated sign convention, see
    module docstring and test_polarimetry.py for the trihedral/dihedral
    sanity checks that confirm this orientation.
    """
    S1, S2, S3, S4 = stokes['S1'], stokes['S2'], stokes['S3'], stokes['S4']

    SC = (S1 - S4) / 2.0
    OC = (S1 + S4) / 2.0
    cpr = SC / np.maximum(OC, eps)

    dop = np.sqrt(S2**2 + S3**2 + S4**2) / np.maximum(S1, eps)
    dop = np.clip(dop, 0.0, 1.0)

    return cpr.astype(np.float32), dop.astype(np.float32)


def ice_candidate_mask(cpr: np.ndarray, dop: np.ndarray,
                        cpr_thresh: float = 1.0, dop_thresh: float = 0.13) -> np.ndarray:
    """
    PS-8's stated refined criterion: CPR > 1 AND DOP < 0.13 -> candidate
    subsurface-ice signature. Returns boolean mask, same shape as inputs.
    """
    return (cpr > cpr_thresh) & (dop < dop_thresh)
