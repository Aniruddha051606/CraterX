# CraterX OHRC Pipeline — Full South Pole Analysis

## What this does

Processes all 121 Chandrayaan-2 OHRC south polar images (25cm/pixel) into
a complete south pole mosaic with 5 science layers:

| Layer | What it shows |
|---|---|
| `psr_mask` | Permanently Shadowed Regions (deep shadow, DN < 15) |
| `slope_proxy` | Terrain steepness (Sobel gradient magnitude) |
| `crater_rims` | Crater rim candidates (high slope adjacent to shadow) |
| `boulders` | Boulder / high-point density |
| `landing_score` | Composite landing suitability (flat + near PSR + near rim) |

---

## Setup

```powershell
# 1. Install dependencies (once)
python install_deps.py

# 2. Verify Y: drive is mounted at LAN speed
Get-PSDrive Y
```

---

## Step-by-step execution

### Step 1 — Test on a single image (1 min)

```powershell
python process_image.py --img "Y:\extracted\ohrc\data\calibrated\20251010\ch2_ohr_ncp_20251010T0942085687_d_img_d18.img"
```

This processes the deepest image (−89.22°) and writes 5 TIFFs to
`Y:\extracted\ohrc\processed\20251010\`.

### Step 2 — Dry run the batch (see what will be processed)

```powershell
python batch_process.py --dry-run
```

### Step 3 — Run first 5 images to validate pipeline (~5 min)

```powershell
python batch_process.py --limit 5
```

### Step 4 — Process all 121 south polar images (~2 hours)

```powershell
python batch_process.py
```

Resume-safe: re-run anytime — already-processed images are skipped.

### Step 5 — Build the south pole mosaic (~30 min)

```powershell
python build_mosaic.py --resolution 5
```

Writes 5 mosaics to `Y:\extracted\ohrc\mosaic\` + a colour preview PNG.

### Step 6 — Extract top landing site candidates

```powershell
python find_landing_sites.py --top 15
```

Outputs:
- `Y:\extracted\ohrc\results\landing_candidates.csv` — ranked table
- `Y:\extracted\ohrc\results\landing_map.html` — interactive map

---

## Hardware requirements

| Item | Needed | You have |
|---|---|---|
| GPU | Any CUDA GPU | RTX 3050 6GB ✓ |
| RAM | 8GB+ | 24GB ✓ |
| Storage | 250GB free on processed path | ~212GB free on Y: ✓ |
| Network | 100MB/s+ to image store | 2.2 GB/s via LAN ✓ |

---

## Estimated times (RTX 3050 + LAN)

| Step | Time |
|---|---|
| Single image (1.2GB, 101k×12k) | ~60 seconds |
| All 121 images | ~2 hours |
| Mosaic at 5m/px | ~30 minutes |
| Landing site search | <1 minute |

---

## Output file structure

```
Y:\extracted\ohrc\
├── processed\
│   ├── manifest.csv                    ← per-image stats
│   ├── 20251010\
│   │   ├── ch2_ohr_...__psr_mask.tif
│   │   ├── ch2_ohr_...__slope_proxy.tif
│   │   ├── ch2_ohr_...__crater_rims.tif
│   │   ├── ch2_ohr_...__boulders.tif
│   │   └── ch2_ohr_...__landing_score.tif
│   └── 20251108\ ...
├── mosaic\
│   ├── south_pole__psr_mask__5m.tif
│   ├── south_pole__slope_proxy__5m.tif
│   ├── south_pole__crater_rims__5m.tif
│   ├── south_pole__boulders__5m.tif
│   ├── south_pole__landing_score__5m.tif
│   └── south_pole_preview_5m.png       ← colour composite image
└── results\
    ├── landing_candidates.csv           ← top sites ranked
    └── landing_map.html                 ← interactive map
```

---

## Module overview

| File | Purpose |
|---|---|
| `georef.py` | Parses geometry CSV → builds real GeoTIFF transform (Polar Stereo) |
| `gpu_analysis.py` | Core GPU algorithms: PSR, slope, rims, boulders, score |
| `process_image.py` | Processes one .img → 5 GeoTIFFs (chunk loop) |
| `batch_process.py` | Runs process_image on all 121 images |
| `build_mosaic.py` | Reprojects + mosaics all 5 layers into south pole map |
| `find_landing_sites.py` | Extracts top landing candidates from mosaic |
