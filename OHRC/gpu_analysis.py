"""
gpu_analysis.py — GPU-accelerated analysis of a single OHRC .img chunk.

VRAM budget (RTX 3050 6GB):
  - chunk_h=1500, samples=12000, float32, ~22 peak tensors = 1.58 GB peak
  - Leaves 4+ GB headroom for driver, OS, display

Algorithms:
  1. PSR mask       — deep shadow thresholding (DN < 15)
  2. Slope proxy    — Sobel gradient magnitude
  3. Crater rims    — high-slope pixels adjacent to dilated shadow
  4. Boulder proxy  — local maxima in slope
  5. Landing score  — composite suitability (flat + near PSR + rim - boulders)
"""

import numpy as np
import torch
import torch.nn.functional as F

# VRAM-safe chunk height for RTX 3050 6GB
# 1500 rows × 12000 cols × float32 × 22 peak tensors = 1.58 GB
# Never change this above 2000 without testing first
SAFE_CHUNK_H = 1500

_KERNEL_CACHE = {}


def _make_kernels(device):
    kx = torch.tensor([[-1., 0., 1.],
                        [-2., 0., 2.],
                        [-1., 0., 1.]], device=device).view(1, 1, 3, 3)
    ky = torch.tensor([[-1., -2., -1.],
                        [ 0.,  0.,  0.],
                        [ 1.,  2.,  1.]], device=device).view(1, 1, 3, 3)
    # 5×5 Gaussian for boulder smoothing
    g = torch.tensor([1., 4., 6., 4., 1.], device=device)
    gauss = (g.unsqueeze(1) @ g.unsqueeze(0)) / 256.0
    gauss = gauss.view(1, 1, 5, 5)
    return kx, ky, gauss


def get_kernels(device):
    if device not in _KERNEL_CACHE:
        _KERNEL_CACHE[device] = _make_kernels(device)
    return _KERNEL_CACHE[device]


def analyse_chunk(chunk_np: np.ndarray, device: str) -> dict:
    """
    Run all GPU algorithms on one numpy chunk (H × W, uint8).
    H must be <= SAFE_CHUNK_H (1500) to stay within 6GB VRAM.

    Returns dict of numpy arrays (H × W):
      psr      : uint8 binary  (0 or 255)
      slope    : float32 gradient magnitude (DN/pixel, unnormalised)
      rims     : float32 [0..1]
      boulders : float32 [0..1]
      score    : float32 [0..1]
    """
    kx, ky, gauss = get_kernels(device)

    # ── move to GPU ────────────────────────────────────────────────────────
    t = torch.from_numpy(chunk_np.copy()).float().to(device)
    t = t.unsqueeze(0).unsqueeze(0)      # [1,1,H,W]

    # ── 1. PSR / shadow mask ──────────────────────────────────────────────
    psr = (t < 15).float()

    # ── 2. Sobel slope ────────────────────────────────────────────────────
    gx    = F.conv2d(t, kx, padding=1)
    gy    = F.conv2d(t, ky, padding=1)
    slope = torch.sqrt(gx ** 2 + gy ** 2)

    # ── 3. Crater rims ────────────────────────────────────────────────────
    slope_norm   = slope / (slope.max() + 1e-8)
    psr_dilated  = F.max_pool2d(psr,  kernel_size=61, stride=1, padding=30)
    rims         = (slope_norm > 0.25).float() * psr_dilated

    # ── 4. Boulder proxy ──────────────────────────────────────────────────
    slope_smooth = F.conv2d(slope, gauss, padding=2)
    local_max    = F.max_pool2d(slope_smooth, kernel_size=15, stride=1, padding=7)
    boulders     = (slope_smooth >= local_max * 0.98).float() * (slope_norm > 0.35).float()

    # ── 5. Landing score ──────────────────────────────────────────────────
    score = (
          (1.0 - slope_norm) * 0.4
        + psr_dilated        * 0.3
        + rims               * 0.2
        - boulders           * 0.3
    ).clamp(0, 1) * (1.0 - psr)          # no score inside PSR itself

    # ── sync and pull to CPU ──────────────────────────────────────────────
    if device == 'cuda':
        torch.cuda.synchronize()

    out = {
        'psr':      (psr.squeeze().cpu().numpy()      * 255).astype(np.uint8),
        'slope':    slope.squeeze().cpu().numpy().astype(np.float32),
        'rims':     rims.squeeze().cpu().numpy().astype(np.float32),
        'boulders': boulders.squeeze().cpu().numpy().astype(np.float32),
        'score':    score.squeeze().cpu().numpy().astype(np.float32),
    }

    # ── free GPU memory immediately ───────────────────────────────────────
    del t, psr, gx, gy, slope, slope_norm, psr_dilated, rims
    del slope_smooth, local_max, boulders, score
    if device == 'cuda':
        torch.cuda.empty_cache()

    return out