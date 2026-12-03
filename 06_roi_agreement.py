# -*- coding: utf-8 -*-
#!/usr/bin/env python3
import glob
import os
import warnings

import numpy as np
import pandas as pd
import nibabel as nib
from scipy import ndimage

warnings.filterwarnings('ignore')
ROOT = os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CMP = os.path.join(ROOT, 'raw_dicom', 'roi_comparison')
MAIN = os.path.join(ROOT, 'nifti', 'roi')
OUTM = os.path.join(ROOT, 'results', 'models')
REP = os.path.join(ROOT, 'reports')
os.makedirs(OUTM, exist_ok=True)

def load_label(f):
    im = nib.load(f)
    a = np.asarray(im.dataobj) > 0.5
    return a, im

def surface(mask):
    er = ndimage.binary_erosion(mask, np.ones((3, 3, 3), bool))
    return mask & ~er

def hd95(A, B, spacing):
    sa, sb = surface(A), surface(B)
    if not sa.any() or not sb.any():
        return np.nan
    da = ndimage.distance_transform_edt(~sb, sampling=spacing)
    db = ndimage.distance_transform_edt(~sa, sampling=spacing)
    d = np.concatenate([da[sa], db[sb]])
    return float(np.percentile(d, 95))

def icc21(x, y):
    pass
    m = np.column_stack([x, y]).astype(float)
    n, k = m.shape
    gm = m.mean()
    ms_r = k * ((m.mean(1) - gm) ** 2).sum() / (n - 1)
    ms_c = n * ((m.mean(0) - gm) ** 2).sum() / (k - 1)
    ss_t = ((m - gm) ** 2).sum()
    ss_e = ss_t - k * ((m.mean(1) - gm) ** 2).sum() - n * ((m.mean(0) - gm) ** 2).sum()
    ms_e = ss_e / ((n - 1) * (k - 1))
    den = ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / n
    return float((ms_r - ms_e) / den) if den > 0 else np.nan

def main():
    readers = ['reader1', 'reader2']
    cases = sorted(os.path.basename(p) for p in glob.glob(os.path.join(CMP, readers[0], '*'))
                   if os.path.isdir(p))
    print(f'case {len(cases)}')

    rows = []
    for nm in cases:
        rec = dict(case_id=nm)
        masks, zooms, affs = {}, {}, {}
        for r in readers:
            fs = [f for f in glob.glob(os.path.join(CMP, r, nm, '*.nii.gz'))
                  if 'label' in os.path.basename(f).lower()]
            if not fs:
                rec[f'{r}_status'] = ''
                continue
            a, im = load_label(fs[0])
            masks[r] = a
            zooms[r] = tuple(float(z) for z in im.header.get_zooms()[:3])
            affs[r] = im.affine
            rec[f'{r}_'] = int(a.sum())
            rec[f'{r}_volume_cm3'] = float(a.sum() * np.prod(zooms[r]) / 1000.0)
            rec[f'{r}_'] = os.path.basename(fs[0])

        if len(masks) < 2:
            rec['status'] = ''
            rows.append(rec)
            continue

        pass
        same_shape = masks['reader1'].shape == masks['reader2'].shape
        same_aff = np.allclose(affs['reader1'], affs['reader2'], atol=1e-4)
        rec[''] = '' if (same_shape and same_aff) else ''
        if not (same_shape and same_aff):
            rec['status'] = 'mismatch ()'
            rows.append(rec)
            continue

        A, B = masks['reader1'], masks['reader2']
        inter = int((A & B).sum())
        na, nb = int(A.sum()), int(B.sum())
        dice = 2 * inter / (na + nb) if (na + nb) else np.nan
        jac = inter / (na + nb - inter) if (na + nb - inter) else np.nan
        sp = zooms['reader1']
        rec.update(intersect_voxels=inter, Dice=round(dice, 4), Jaccard=round(jac, 4),
                   HD95mm=round(hd95(A, B, sp), 3),
                   volume_diff_pct=round(abs(na - nb) / ((na + nb) / 2) * 100, 2))

        pass
        mainp = os.path.join(MAIN, f'{nm}_ROI_DCE_ph02.nii.gz')
        if os.path.exists(mainp):
            am, _ = load_label(mainp)
            if am.shape == A.shape:
                for r in readers:
                    M = masks[r]
                    i2 = int((M & am).sum())
                    d2 = 2 * i2 / (M.sum() + am.sum()) if (M.sum() + am.sum()) else np.nan
                    rec[f'{r}_ and ROI_Dice'] = round(d2, 4)
        rec['status'] = 'OK'
        rows.append(rec)
        if len(rows) % 10 == 0:
            print(f' {len(rows)}/{len(cases)}', flush=True)

    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUTM, 'roi_agreement.csv'), index=False, encoding='utf-8-sig')

    ok = d[d['status'] == 'OK']
    print(f'\ndone {len(ok)}/{len(d)} cases')
    if len(ok):
        pass
        s1 = ok['reader1_ and ROI_Dice'].median() if 'reader1_ and ROI_Dice' in ok else np.nan
        s2 = ok['reader2_ and ROI_Dice'].median() if 'reader2_ and ROI_Dice' in ok else np.nan
        summ = [dict(metric='n', value=len(ok)),
                dict(metric='Dice ', value=round(ok.Dice.median(), 4)),
                dict(metric='Dice ', value=f'{ok.Dice.min():.3f}–{ok.Dice.max():.3f}'),
                dict(metric='Dice IQR', value=f'{ok.Dice.quantile(.25):.3f}–{ok.Dice.quantile(.75):.3f}'),
                dict(metric='Jaccard ', value=round(ok.Jaccard.median(), 4)),
                dict(metric='HD95 (mm)', value=round(ok.HD95mm.median(), 2)),
                dict(metric='HD95 (mm)', value=f'{ok.HD95mm.min():.2f}–{ok.HD95mm.max():.2f}'),
                dict(metric='volume (%)', value=round(ok['volumepct'].median(), 2)),
                dict(metric='volume ICC(2,1)', value=round(icc21(ok['reader1_volume_cm3'], ok['reader2_volume_cm3']), 4)),
                dict(metric='reader1 and ROI Dice ', value=s1),
                dict(metric='reader2 and ROI Dice ', value=s2)]
        s = pd.DataFrame(summ)
        s.to_csv(os.path.join(OUTM, 'roi_agreement_summary.csv'), index=False, encoding='utf-8-sig')
        print(s.to_string(index=False))

        L = ['# ROI match\n',
             f'- case: {len(ok)} cases (: `raw_dicom/roi_comparison/reader1`, `reader2`)',
             f'-: DCE ROI (*label_dce3)',
             f'- Dice **{ok.Dice.median():.4f}** ({ok.Dice.min():.3f}–{ok.Dice.max():.3f})',
             f'- HD95 **{ok.HD95mm.median():.2f} mm**',
             f'- volume ICC(2,1) **{icc21(ok["reader1_volume_cm3"], ok["reader2_volume_cm3"]):.4f}**',
             '',
             '| | |', '|---|---|']
        for _, r in s.iterrows():
            L.append(f'| {r[""]} | {r[""]} |')
        L += ['', '## cases', '',
              '| case_id | reader1 volume | reader2 volume | Dice | HD95 (mm) | volume % |',
              '|---|---|---|---|---|---|']
        for _, r in ok.sort_values('Dice').iterrows():
            L.append(f'| {r["case_id"]} | {r["reader1_volume_cm3"]:.2f} | {r["reader2_volume_cm3"]:.2f} | '
                     f'{r.Dice:.4f} | {r.HD95mm:.2f} | {r["volumepct"]:.2f} |')
        open(os.path.join(REP, 'ROImatch.md'), 'w', encoding='utf-8').write('\n'.join(L) + '\n')
        print(f'\n-> {os.path.join(OUTM, "roi_agreement.csv")}')
        print(f'-> {os.path.join(REP, "ROImatch.md")}')

if __name__ == '__main__':
    main()
