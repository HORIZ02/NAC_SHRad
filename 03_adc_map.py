# -*- coding: utf-8 -*-
import os, csv, glob
import numpy as np
import nibabel as nib

RAW = os.path.join(os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'nifti/raw')
OUT_CSV = os.path.join(os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'nifti/ADC.csv')
S0_FRAC = 0.05
ADC_MAX = 3.0e-3

rows = []
pats = sorted({f.split("_")[0] for f in os.listdir(RAW) if f.endswith("_DWI_b0.nii.gz")})
for p in pats:
    f0 = os.path.join(RAW, "%s_DWI_b0.nii.gz" % p)
    hi = None
    bval = None
    for b in (1000, 800, 600, 1500):
        cand = os.path.join(RAW, "%s_DWI_b%d.nii.gz" % (p, b))
        if os.path.exists(cand):
            hi, bval = cand, b
            break
    if hi is None:
        rows.append([p, "", "", "", "", "noneb"])
        continue
    i0, ih = nib.load(f0), nib.load(hi)
    if i0.shape != ih.shape or not np.allclose(i0.affine, ih.affine, atol=1e-3):
        rows.append([p, bval, "", "", "", "b0 and bmismatch"])
        continue
    s0 = i0.get_fdata(dtype=np.float32)
    sb = ih.get_fdata(dtype=np.float32)
    body = s0 > np.percentile(s0[s0 > 0], 30)
    good = body & (s0 > S0_FRAC * np.percentile(s0[body], 95)) & (sb > 0)
    adc = np.zeros_like(s0, dtype=np.float32)
    ratio = np.clip(s0[good] / sb[good], 1e-6, 1e6)
    vals = np.log(ratio) / float(bval)
    adc[good] = np.clip(vals, 0, ADC_MAX)
    dst = os.path.join(RAW, "%s_ADC.nii.gz" % p)
    nib.save(nib.Nifti1Image(adc, i0.affine, i0.header), dst)
    pass
    try:
        import shutil
        case_dir = os.path.join(os.path.join(os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'raw_dicom'), p, "ADC")
        os.makedirs(case_dir, exist_ok=True)
        shutil.copy2(dst, os.path.join(case_dir, "%s_ADC.nii.gz" % p))
    except Exception as _e:
        print(" [%s] casefailed: %s" % (p, _e))
    inside = adc[body & (adc > 0)]
    rows.append([p, bval, int(good.sum()), round(float(np.median(inside)) * 1000, 3),
                 round(float(np.percentile(inside, 25)) * 1000, 3), dst])
    print("%-5s b=%-4d valid_voxels %7d ADC %.3f ×10⁻³ mm²/s" % (
        p, bval, int(good.sum()), np.median(inside) * 1000), flush=True)

with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["case_id", "b", "valid_voxels", "ADCmedian(10^-3 mm2/s)", "ADC_P25(10^-3)", "output/note"])
    w.writerows(rows)
print("\ndone %d cases,: %s" % (len(pats), OUT_CSV))
