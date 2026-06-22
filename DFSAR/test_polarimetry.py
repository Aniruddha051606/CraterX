"""
test_polarimetry.py — VALIDATE dfsar_polarimetry.py against known physical
cases before trusting it on real DFSAR data.

Each test constructs a synthetic Sinclair scattering matrix [S] with a
KNOWN physical scattering mechanism, generates many random-phase HH/HV/VV
realizations consistent with that [S] (simulating real radar speckle/look
diversity), and checks that the resulting CPR/DOP match the textbook
expectation:

  - Trihedral (odd/single-bounce dominant, e.g. smooth specular surface):
        Sinclair matrix ~ diag(1, -1)  ->  expect LOW CPR (< 1)
  - Dihedral (even/double-bounce dominant, e.g. rough blocky terrain,
    or the documented Vikram-lander CPR anomaly):
        Sinclair matrix ~ [[0,1],[1,0]] (off-diagonal) -> expect HIGH CPR (> 1)
  - Random/depolarizing volume scatterer (proxy for ice-volume scattering):
        independent random HH/HV/VV -> expect LOW DOP, CPR near 1 on
        average but with significant single-realization variance — this
        is WHY multi-looking (the `win` parameter) matters: single-look
        CPR is extremely noisy and only becomes meaningful after spatial
        averaging over enough independent looks.

Run with: python3 test_polarimetry.py
"""

import numpy as np
from dfsar_polarimetry import compute_stokes, compute_cpr_dop, ice_candidate_mask


def make_scene(sinclair_hh, sinclair_hv, sinclair_vv, h, w, noise_frac=0.05, seed=0):
    """
    Build a synthetic complex scene where every pixel shares the SAME
    underlying Sinclair matrix element ratios (homogeneous target),
    modulated by per-pixel complex Gaussian speckle (the standard
    fully-developed-speckle model), PLUS a small amount of independent
    per-channel thermal noise (fraction of signal RMS) so degenerate
    exact-zero cases (e.g. pure trihedral having mathematically exact
    zero cross-pol) don't produce meaningless extreme ratios that are
    artifacts of the test construction, not the underlying physics.
    """
    rng = np.random.default_rng(seed)
    base = (rng.standard_normal((h, w)) + 1j * rng.standard_normal((h, w))).astype(np.complex64)

    def add_noise(sig, ch_seed):
        r = np.random.default_rng(ch_seed)
        sig_rms = float(np.sqrt(np.mean(np.abs(sig) ** 2))) if np.any(sig) else 1.0
        noise = (r.standard_normal(sig.shape) + 1j * r.standard_normal(sig.shape)).astype(np.complex64)
        noise *= (noise_frac * max(sig_rms, 1e-6)) / np.sqrt(2)
        return (sig + noise).astype(np.complex64)

    s_hh = add_noise(sinclair_hh * base, seed * 10 + 1)
    s_hv = add_noise(sinclair_hv * base, seed * 10 + 2)
    s_vv = add_noise(sinclair_vv * base, seed * 10 + 3)
    return s_hh, s_hv, s_vv


def run_case(name, s_hh, s_hv, s_vv, win=21):
    stokes = compute_stokes(s_hh, s_hv, s_vv, win=win)
    cpr, dop = compute_cpr_dop(stokes)
    # Trim border (boxcar edge effects) before reporting
    b = win
    cpr_c = cpr[b:-b, b:-b]
    dop_c = dop[b:-b, b:-b]
    print(f"{name:45s}  CPR={cpr_c.mean():.3f} (+/-{cpr_c.std():.3f})   DOP={dop_c.mean():.3f}")
    return cpr_c.mean(), dop_c.mean()


if __name__ == '__main__':
    h, w = 300, 300
    print(f"{'Test case':45s}  Result\n{'-'*80}")

    # 1. Odd-bounce / surface scattering: Pauli convention Sinclair ~ diag(1,1)
    #    (HH, VV in-phase; e.g. smooth specular reflection) -> theory: CPR -> 0 (minimum)
    s_hh, s_hv, s_vv = make_scene(1.0, 0.05, 0.95, h, w, seed=1)
    cpr_odd, dop_odd = run_case("Odd-bounce/surface (Sinclair~diag(1,1), expect LOW CPR)", s_hh, s_hv, s_vv)

    # 2. Even-bounce / double-bounce: Pauli convention Sinclair ~ diag(1,-1)
    #    (HH, VV out-of-phase 180deg; e.g. dihedral corner, Vikram-lander-like anomaly)
    #    -> theory: CPR -> large (maximum, matches reported lunar lander CPR~2-7x enhancement)
    s_hh, s_hv, s_vv = make_scene(1.0, 0.05, -0.95, h, w, seed=2)
    cpr_even, dop_even = run_case("Even-bounce/double-bounce (Sinclair~diag(1,-1), expect HIGH CPR)", s_hh, s_hv, s_vv)

    # 3. Fully random/independent (depolarizing volume-scatterer proxy).
    #    IMPORTANT: for a hybrid-pol (circular-Tx, linear-Rx) system simulated
    #    from quad-pol data, an ideal fully-random/depolarizing scattering
    #    matrix does NOT drive DOP to 0 — it asymptotes to DOP=0.5. This is
    #    because the simulated TRANSMIT illumination (circular) is itself
    #    fully coherent/polarized; only the SCATTERING MECHANISM is random.
    #    Verified analytically: for C3 = sigma^2 * Identity (equal-power,
    #    zero-correlation HH/HV/VV), this formula gives S1=2*sigma^2,
    #    S4=-sigma^2 exactly -> DOP=|S4|/S1=0.5 exactly, independent of
    #    multi-look window size. This matches a known, documented limitation
    #    of compact/hybrid-pol systems: they cannot fully replicate full-pol
    #    entropy/randomness separation (Raney 2007; Souyris et al. 2005).
    rng = np.random.default_rng(3)
    s_hh = (rng.standard_normal((h, w)) + 1j*rng.standard_normal((h, w))).astype(np.complex64)
    s_hv = (rng.standard_normal((h, w)) + 1j*rng.standard_normal((h, w))).astype(np.complex64)
    s_vv = (rng.standard_normal((h, w)) + 1j*rng.standard_normal((h, w))).astype(np.complex64)
    cpr_rand, dop_rand = run_case("Fully random/independent (theory: DOP->0.5, not 0)", s_hh, s_hv, s_vv, win=41)

    print("\n" + "="*80)
    print("SANITY CHECKS:")
    checks = [
        ("Odd-bounce CPR < 1.0  (minimum-CPR regime)", cpr_odd < 1.0),
        ("Even-bounce CPR > 1.0  (maximum-CPR regime, ice/double-bounce-like)", cpr_even > 1.0),
        ("Even-bounce CPR > Odd-bounce CPR", cpr_even > cpr_odd),
        ("Random-scene DOP near theoretical 0.5 floor (+/-0.05)", abs(dop_rand - 0.5) < 0.05),
        ("Odd/Even-bounce DOP > 0.9 (coherent, fully polarized target)", dop_odd > 0.9 and dop_even > 0.9),
    ]
    all_pass = True
    for desc, result in checks:
        status = "PASS" if result else "FAIL"
        if not result:
            all_pass = False
        print(f"  [{status}] {desc}")

    print("="*80)
    if all_pass:
        print("ALL CHECKS PASSED — sign convention and formula are validated.")
        print("Reminder: PS-8's ice criterion is CPR>1 AND DOP<0.13 — that DOP")
        print("threshold describes a *highly depolarized* signal, which combined")
        print("with high CPR is the literature's anomalous-ice signature, distinct")
        print("from the simple coherent double-bounce case tested here.")
    else:
        print("CHECKS FAILED — DO NOT trust CPR/DOP outputs until this is fixed.")
