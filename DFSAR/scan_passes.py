"""
scan_passes.py — Scan all SLI XMLs found by Get-ChildItem and report
each pass's centre latitude, so we can identify which one(s) are
actually south-polar (lat < -80 or so) vs the mid-latitude passes.

Usage on your machine:
  python scan_passes.py
"""
import sys
sys.path.insert(0, '.')
from dfsar_georef import parse_dfsar_xml

paths = [
r"Y:\extracted\sorted\sar\ch2_sar_ncls_20200812t015459394_d_fp_d18\data\calibrated\20200812\ch2_sar_ncxl_20200812t015459394_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncls_20200812t015459394_d_fp_d18\data\calibrated\20200812\ch2_sar_ncxs_20200812t015459394_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncls_20200906t211646562_d_fp_d18\data\calibrated\20200906\ch2_sar_ncxl_20200906t211646562_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncls_20200906t211646562_d_fp_d18\data\calibrated\20200906\ch2_sar_ncxs_20200906t211646562_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncls_20200916t081505755_d_fp_d18\data\calibrated\20200916\ch2_sar_ncxl_20200916t081505755_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncls_20200916t081505755_d_fp_d18\data\calibrated\20200916\ch2_sar_ncxs_20200916t081505755_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncls_20200916t101326197_d_fp_d18\data\calibrated\20200916\ch2_sar_ncxl_20200916t101326197_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncls_20200916t101326197_d_fp_d18\data\calibrated\20200916\ch2_sar_ncxs_20200916t101326197_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncls_20220418t201516093_d_fp_d18\data\calibrated\20220418\ch2_sar_ncxl_20220418t201516093_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncls_20220418t201516093_d_fp_d18\data\calibrated\20220418\ch2_sar_ncxs_20220418t201516093_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20191004t234807222_d_fp_g26\data\calibrated\20191004\ch2_sar_ncxl_20191004t234807222_d_sli_xx_fp_xx_g26.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20191031t231230600_d_fp_gds\data\calibrated\20191031\ch2_sar_ncxl_20191031t231230600_d_sli_xx_fp_xx_gds.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20200309t172100303_d_fp_d18\data\calibrated\20200309\ch2_sar_ncxl_20200309t172100303_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20200310t170103936_d_fp_d18\data\calibrated\20200310\ch2_sar_ncxl_20200310t170103936_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20200310t225605411_d_fp_d18\data\calibrated\20200310\ch2_sar_ncxl_20200310t225605411_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20200311t183930781_d_fp_d18\data\calibrated\20200311\ch2_sar_ncxl_20200311t183930781_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20200313t235435405_d_fp_d18\data\calibrated\20200313\ch2_sar_ncxl_20200313t235435405_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20200315t231331176_d_fp_d18\data\calibrated\20200315\ch2_sar_ncxl_20200315t231331176_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20200920t044920850_d_fp_d18\data\calibrated\20200920\ch2_sar_ncxl_20200920t044920850_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20200920t064732703_d_fp_d18\data\calibrated\20200920\ch2_sar_ncxl_20200920t064732703_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20200920t084543581_d_fp_d18\data\calibrated\20200920\ch2_sar_ncxl_20200920t084543581_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20200920t104355688_d_fp_d18\data\calibrated\20200920\ch2_sar_ncxl_20200920t104355688_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20201014t041445261_d_fp_d18\data\calibrated\20201014\ch2_sar_ncxl_20201014t041445261_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20201015t000817056_d_fp_d18\data\calibrated\20201015\ch2_sar_ncxl_20201015t000817056_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20201019t062552113_d_fp_d18\data\calibrated\20201019\ch2_sar_ncxl_20201019t062552113_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20201020t060101687_d_fp_d18\data\calibrated\20201020\ch2_sar_ncxl_20201020t060101687_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20201020t115448904_d_fp_d18\data\calibrated\20201020\ch2_sar_ncxl_20201020t115448904_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20201109t231740156_d_fp_d18\data\calibrated\20201109\ch2_sar_ncxl_20201109t231740156_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20201110t031332909_d_fp_d18\data\calibrated\20201110\ch2_sar_ncxl_20201110t031332909_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20201112t081757395_d_fp_d18\data\calibrated\20201112\ch2_sar_ncxl_20201112t081757395_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20210312t042951768_d_fp_d18\data\calibrated\20210312\ch2_sar_ncxl_20210312t042951768_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20210313t041734688_d_fp_d18\data\calibrated\20210313\ch2_sar_ncxl_20210313t041734688_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20210313t101436022_d_fp_d18\data\calibrated\20210313\ch2_sar_ncxl_20210313t101436022_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20210314t040537293_d_fp_d18\data\calibrated\20210314\ch2_sar_ncxl_20210314t040537293_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20210314t100237497_d_fp_d18\data\calibrated\20210314\ch2_sar_ncxl_20210314t100237497_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20210315t015437990_d_fp_d18\data\calibrated\20210315\ch2_sar_ncxl_20210315t015437990_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20210315t075141329_d_fp_d18\data\calibrated\20210315\ch2_sar_ncxl_20210315t075141329_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20210326t195012276_d_fp_d18\data\calibrated\20210326\ch2_sar_ncxl_20210326t195012276_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20210907t063656807_d_fp_d18\data\calibrated\20210907\ch2_sar_ncxl_20210907t063656807_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20210907t083506490_d_fp_d18\data\calibrated\20210907\ch2_sar_ncxl_20210907t083506490_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20211002t212002023_d_fp_d18\data\calibrated\20211002\ch2_sar_ncxl_20211002t212002023_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20211003t051202123_d_fp_d18\data\calibrated\20211003\ch2_sar_ncxl_20211003t051202123_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20220418t142230904_d_fp_d18\data\calibrated\20220418\ch2_sar_ncxl_20220418t142230904_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20220420t192414231_d_fp_d18\data\calibrated\20220420\ch2_sar_ncxl_20220420t192414231_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20220425t221742619_d_fp_d18\data\calibrated\20220425\ch2_sar_ncxl_20220425t221742619_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20221020t234552416_d_fp_d32\data\calibrated\20221020\ch2_sar_ncxl_20221020t234552416_d_sli_xx_fp_xx_d32.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20221022t012034306_d_fp_d18\data\calibrated\20221022\ch2_sar_ncxl_20221022t012034306_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20221022t071444965_d_fp_d32\data\calibrated\20221022\ch2_sar_ncxl_20221022t071444965_d_sli_xx_fp_xx_d32.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20230328t092449604_d_fp_d32\data\calibrated\20230328\ch2_sar_ncxl_20230328t092449604_d_sli_xx_fp_xx_d32.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20230328t092552415_d_fp_d32\data\calibrated\20230328\ch2_sar_ncxl_20230328t092552415_d_sli_xx_fp_xx_d32.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20230416t014652013_d_fp_d32\data\calibrated\20230416\ch2_sar_ncxl_20230416t014652013_d_sli_xx_fp_xx_d32.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20230417t033103392_d_fp_d32\data\calibrated\20230417\ch2_sar_ncxl_20230417t033103392_d_sli_xx_fp_xx_d32.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20230417t192324242_d_fp_d32\data\calibrated\20230417\ch2_sar_ncxl_20230417t192324242_d_sli_xx_fp_xx_d32.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20241018t221936549_d_fp_d18\data\calibrated\20241018\ch2_sar_ncxl_20241018t221936549_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxl_20241019t213607492_d_fp_d18\data\calibrated\20241019\ch2_sar_ncxl_20241019t213607492_d_sli_xx_fp_xx_d18.xml",
r"Y:\extracted\sorted\sar\ch2_sar_ncxs_20191005t073903572_d_fp_d18\data\calibrated\20191005\ch2_sar_ncxs_20191005t073903572_d_sli_xx_fp_xx_d18.xml",
]

results = []
for p in paths:
    try:
        m = parse_dfsar_xml(p)
        lats = [m['ul_lat'], m['ur_lat'], m['ll_lat'], m['lr_lat']]
        lats = [l for l in lats if l is not None]
        if not lats:
            continue
        min_lat, max_lat = min(lats), max(lats)
        results.append((p, min_lat, max_lat, m.get('lines'), m.get('samples')))
    except Exception as e:
        print(f"[!] Failed to parse {p}: {e}")

# Sort by min_lat ascending -- most south-polar (most negative) first
results.sort(key=lambda r: r[1])

print(f"\n{'='*100}")
print(f"{'min_lat':>10} {'max_lat':>10} {'lines':>8} {'samples':>8}  path")
print('-'*100)
for p, mn, mx, lines, samples in results:
    flag = " <<< SOUTH POLAR" if mn < -60 else ""
    print(f"{mn:>10.2f} {mx:>10.2f} {str(lines):>8} {str(samples):>8}  {p}{flag}")