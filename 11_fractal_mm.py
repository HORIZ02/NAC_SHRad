# -*- coding: utf-8 -*-
#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd
import nibabel as nib

ROOT = os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, 'nifti', 'raw')
HAB = os.path.join(ROOT, 'data', 'habitat')
OUT = os.path.join(ROOT, 'data', 'features')

SOURCES = ['DCE01', 'DCE02', 'DCE03', 'DCE04', 'DCE05', 'DCE06',
           'T1', 'T2FS', 'T2NOFS', 'DWIB0', 'DWIHB', 'ADC']
SUFFIX = {'T1': 'T1WI', 'T2FS': 'T2FS', 'T2NOFS': 'T2NoFS', 'DWIB0': 'DWI_b0', 'ADC': 'ADC'}
EDGES = (8.0, 12.0, 16.0, 24.0)

def img_path(n, s):
    if s.startswith('DCE'):
        return os.path.join(RAW, f'{n}_DCE_ph{s[-2:]}.nii.gz')
    if s == 'DWIHB':
        for b in ('b1000', 'b800'):
            p = os.path.join(RAW, f'{n}_DWI_{b}.nii.gz')
            if os.path.exists(p):
                return p
        return os.path.join(RAW, f'{n}_DWI_b1000.nii.gz')
    return os.path.join(RAW, f'{n}_{SUFFIX[s]}.nii.gz')

def fractal_mm(mask, spacing, edges=EDGES, min_scales=3):
    if not mask.any():
        return np.nan
    c = np.argwhere(mask)
    mn, mx = c.min(0), c.max(0) + 1
    crop = mask[mn[0]:mx[0], mn[1]:mx[1], mn[2]:mx[2]]
    counts, used = [], []
    for e in edges:
        box = [max(int(round(e / spacing[i])), 1) for i in range(3)]
        pass
        if any(e < spacing[i] * 0.999 for i in range(3)):
            continue
        d = [crop.shape[i] // box[i] * box[i] for i in range(3)]
        if min(d) == 0:
            continue
        sub = crop[:d[0],:d[1],:d[2]]
        cnt = sub.reshape(d[0] // box[0], box[0],
                          d[1] // box[1], box[1],
                          d[2] // box[2], box[2]).max(axis=(1, 3, 5)).sum()
        counts.append(float(cnt))
        used.append(e)
    if len(counts) < min_scales:
        return np.nan
    return float(np.polyfit(np.log(1.0 / np.array(used)), np.log(np.array(counts)), 1)[0])

def main():
    names = sorted({f.split('_DCE_ph01')[0] for f in os.listdir(RAW) if '_DCE_ph01' in f})
    rows = []
    for i, n in enumerate(names, 1):
        rec = {'case_id': n}
        for s in SOURCES:
            ip = img_path(n, s)
            hp = os.path.join(HAB, f'{n}_{s}_k2_habitat.nii.gz')
            if not (os.path.exists(ip) and os.path.exists(hp)):
                continue
            sp = tuple(float(z) for z in nib.load(ip).header.get_zooms()[:3])
            rec[f'{s}_dz_mm'] = round(sp[2], 3)
            try:
                lab = np.asarray(nib.load(hp).dataobj)
            except Exception:
                continue
            for h, tag in ((1, 'L'), (2, 'H')):
                v = fractal_mm(lab == h, sp)
                rec[f'{s}_h_{tag}_fractal_mm'] = round(v, 4) if np.isfinite(v) else np.nan
        rows.append(rec)
        if i % 10 == 0 or i == len(names):
            print(f' {i}/{len(names)}', flush=True)

    d = pd.DataFrame(rows)
    fp = os.path.join(OUT, 'fractal_mm.csv')
    d.to_csv(fp, index=False, encoding='utf-8-sig')
    fcols = [c for c in d.columns if c.endswith('fractal_mm')]
    print(f'-> {fp} {d.shape}; {len(fcols)}')
    na = d[fcols].isna().sum().sum()
    print(f'missing {na} / {d.shape[0] * len(fcols)}')

if __name__ == '__main__':
    main()
