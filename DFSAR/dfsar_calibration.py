"""
dfsar_calibration.py — Radiometric calibration for DFSAR GRI/SRI amplitude
products (NOT complex SLI). Produces legitimate, defensible science from
amplitude-only DN data: calibrated sigma-0 backscatter and the linear
depolarization ratio. Does NOT produce true CPR/DOP — see module
docstring in dfsar_polarimetry.py for why that needs complex SLI data.

CALIBRATION FORMULA (standard SAR radiometric calibration):
    sigma0_dB = 20*log10(DN) - calibration_constant
    sigma0_linear = 10 ** (sigma0_dB / 10)

  calibration_constant comes from the PDS4 XML
  (<isda:calibration_constant>, units dB). The 20*log10 (not 10*log10)
  is because GRI/SRI DN is proportional to AMPLITUDE (voltage-like),
  not power — squaring amplitude to get power is the same as doubling
  the dB coefficient. This matches ISRO's documented DFSAR calibration
  approach for their amplitude products.

DEPOLARIZATION RATIO (legitimate amplitude-only polarimetric indicator,
NOT the same as CPR — see warnings below):
    depol_ratio = sigma0_HV / sigma0_HH    (cross-pol / co-pol)
  High depol_ratio indicates volume scattering / surface roughness at
  the wavelength scale — informative, used in real published lunar
  radar studies, but it is a LINEAR-basis ratio, not the CIRCULAR-basis
  CPR that PS-8's stated ice criterion (CPR>1, DOP<0.13) refers to.
  Do not present this as equivalent to CPR in any report — name it
  explicitly as "depolarization ratio" or "HV/HH ratio" throughout.
"""

import numpy as np


def dn_to_sigma0_db(dn: np.ndarray, calibration_constant_db: float) -> np.ndarray:
    """
    Convert raw DN (uint16 amplitude) to calibrated sigma0 in dB.
    Zero/invalid DN -> -inf, caller should mask these before display.
    """
    dn_f = dn.astype(np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        sigma0_db = 20.0 * np.log10(np.maximum(dn_f, 1e-10)) - calibration_constant_db
    sigma0_db = np.where(dn_f > 0, sigma0_db, np.nan)
    return sigma0_db.astype(np.float32)


def sigma0_db_to_linear(sigma0_db: np.ndarray) -> np.ndarray:
    return (10.0 ** (sigma0_db / 10.0)).astype(np.float32)


def depolarization_ratio(sigma0_hh_db: np.ndarray, sigma0_hv_db: np.ndarray) -> np.ndarray:
    """
    Linear-basis cross-pol/co-pol depolarization ratio, computed properly
    in LINEAR power domain (dB values must be converted back before
    dividing — a common mistake is subtracting dB values and calling
    that a "ratio in dB", which IS valid actually (dB subtraction = linear
    division), so we do exactly that, explicitly, to avoid confusion:
        ratio_dB = sigma0_HV_dB - sigma0_HH_dB
        ratio_linear = 10^(ratio_dB/10)
    Returns the LINEAR ratio (not dB), since PS-8-style thresholds are
    typically stated in linear terms.
    """
    ratio_db = sigma0_hv_db - sigma0_hh_db
    return (10.0 ** (ratio_db / 10.0)).astype(np.float32)
