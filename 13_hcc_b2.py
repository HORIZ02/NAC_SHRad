# -*- coding: utf-8 -*-
#!/usr/bin/env python3
import argparse
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd
import nibabel as nib
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
ROOT = os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, 'nifti', 'raw')
ROI = os.path.join(ROOT, 'nifti', 'roi')
HAB = os.path.join(ROOT, 'data', 'habitat')
OUTD = os.path.join(ROOT, 'data', 'features')
OUTM = os.path.join(ROOT, 'results', 'models')
os.makedirs(OUTD, exist_ok=True)
os.makedirs(OUTM, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

SOURCES = ['DCE01', 'DCE02', 'DCE03', 'DCE04', 'DCE05', 'DCE06',
           'T1', 'T2FS', 'T2NOFS', 'DWIB0', 'DWIHB', 'ADC']
SUFFIX = {'T1': 'T1WI', 'T2FS': 'T2FS', 'T2NOFS': 'T2NoFS',
          'DWIB0': 'DWI_b0', 'ADC': 'ADC'}
BASE = ['HER2pos', 'TNBC', 'platinum', 'Z_ki67']

def _load(n, p):
    sp = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m

def img_path(name, src):
    if src.startswith('DCE'):
        return os.path.join(RAW, f'{name}_DCE_ph{src[-2:]}.nii.gz')
    if src == 'DWIHB':
        for b in ('b1000', 'b800'):
            p = os.path.join(RAW, f'{name}_DWI_{b}.nii.gz')
            if os.path.exists(p):
                return p
        return os.path.join(RAW, f'{name}_DWI_b1000.nii.gz')
    return os.path.join(RAW, f'{name}_{SUFFIX[src]}.nii.gz')

def roi_path(name, src):
    if src.startswith('DCE'):
        return os.path.join(ROI, f'{name}_ROI_DCE_ph{src[-2:]}.nii.gz')
    if src == 'DWIHB':
        return os.path.join(ROI, f'{name}_ROI_DWI_highb.nii.gz')
    return os.path.join(ROI, f'{name}_ROI_{SUFFIX[src]}.nii.gz')

def hab_path(name, src, k):
    return os.path.join(HAB, f'{name}_{src}_k{k}_habitat.nii.gz')

def split_position(name, src, k):
    pass
    ip, rp, hp = img_path(name, src), roi_path(name, src), hab_path(name, src, k)
    if not (os.path.exists(ip) and os.path.exists(rp) and os.path.exists(hp)):
        return None
    try:
        arr = np.asarray(nib.load(ip).dataobj, dtype=np.float32)
        m = np.asarray(nib.load(rp).dataobj) > 0.5
        lab = np.asarray(nib.load(hp).dataobj).astype(np.int16)
        if m.shape != arr.shape or lab.shape != arr.shape or not m.any():
            return None
        labs = [l for l in np.unique(lab[m]) if l > 0]
        if len(labs) < 2:
            return None
        means = {l: float(np.nanmean(arr[(lab == l) & m])) for l in labs}
        low = min(means, key=means.get)
        return float(((lab == low) & m).sum() / m.sum())
    except Exception:
        return None

def scan(names, kget):
    rows = []
    for i, nm in enumerate(names, 1):
        q = {}
        for s in SOURCES:
            v = split_position(nm, s, kget(s))
            if v is not None:
                q[s] = v
        if len(q) >= 2:
            ks = list(q)
            ds = [abs(q[ks[a]] - q[ks[b]])
                  for a in range(len(ks)) for b in range(a + 1, len(ks))]
            hcc = float(1.0 - np.mean(ds))
        else:
            hcc = np.nan
        rows.append(dict(case_id=nm, HCC_b2=hcc, nsource=len(q),
                         qmedian=float(np.median(list(q.values()))) if q else np.nan,
                         qSD=float(np.std(list(q.values()), ddof=1)) if len(q) > 1 else np.nan))
        if i % 20 == 0 or i == len(names):
            print(f' {i}/{len(names)}', flush=True)
    return pd.DataFrame(rows)

def model(d, m8, repeats):
    class FirthClf:
        def fit(self, X, y):
            self.b = m8.firth_fit(np.column_stack([np.ones(len(X)), X]), y)
            return self

        def predict_proba(self, X):
            p = m8.firth_predict(np.column_stack([np.ones(len(X)), X]), self.b)
            return np.column_stack([1 - p, p])

    y = d['y'].values
    Z = lambda v: (v - np.nanmean(v)) / (np.nanstd(v, ddof=1) if np.nanstd(v, ddof=1) > 1e-9 else 1)
    d['Z_ki67'] = Z(d['Ki67'].values.astype(float))
    baseX = np.column_stack([d[c].values for c in BASE])
    hccv = pd.to_numeric(d['HCC_b2'], errors='coerce')
    hccv = hccv.fillna(hccv.median()).values

    folds = [list(StratifiedKFold(5, shuffle=True, random_state=20261119 + r).split(baseX, y))
             for r in range(repeats)]

    def oof(col):
        P = np.zeros((repeats, len(y)))
        for r, fs in enumerate(folds):
            for tr, te in fs:
                Xtr, Xte = baseX[tr].copy(), baseX[te].copy()
                if col is not None:
                    mu, sd = np.nanmean(col[tr]), np.nanstd(col[tr], ddof=1)
                    sd = sd if sd > 1e-9 else 1.0
                    Xtr = np.column_stack([Xtr, np.nan_to_num((col[tr] - mu) / sd)])
                    Xte = np.column_stack([Xte, np.nan_to_num((col[te] - mu) / sd)])
                c = FirthClf().fit(Xtr, y[tr])
                P[r, te] = c.predict_proba(Xte)[:, 1]
        return P.mean(0)

    pm, ph = oof(None), oof(hccv)
    am, ah = roc_auc_score(y, pm), roc_auc_score(y, ph)
    _, _, pv = m8.delong_test(y, ph, pm)
    res = pd.DataFrame([dict(model='M1_clinical', AUC=am, ΔAUC=0.0, DeLong_P=np.nan),
                        dict(model='M3b_clin_HCC_b2', AUC=ah, ΔAUC=ah - am, DeLong_P=pv)])
    res.to_csv(os.path.join(OUTM, 'b2_hcc_models.csv'), index=False, encoding='utf-8-sig')
    print('\n' + res.round(4).to_string(index=False))
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--kset', default='k_selection_final.csv')
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--reuse', action='store_true')
    args = ap.parse_args()

    m8 = _load('m8', os.path.join(ROOT, 'scripts', '8_modeling.py'))
    d = m8.build()
    names = list(d['case_id'].astype(str))
    if args.limit:
        names = names[:args.limit]

    b2fp = os.path.join(OUTD, 'image_level_metrics_b2.csv')
    if args.reuse and os.path.exists(b2fp):
        out = pd.read_csv(b2fp)
        print(f'[REUSE] {len(out)} ')
    else:
        kt = pd.read_csv(os.path.join(ROOT, 'data', 'habitat', args.kset))
        kcol = 'K' if 'K' in kt.columns else kt.columns[-1]
        kmap = {str(r[kt.columns[0]]): int(r[kcol]) for _, r in kt.iterrows()}
        kget = (lambda s: kmap.get(s, 2)) if kt.columns[0] == 'source' else (lambda s: 2)
        out = scan(names, kget)
        out.to_csv(b2fp, index=False, encoding='utf-8-sig')

    print(f'HCC_b2 {out.HCC_b2.median():.4f} SD {out.HCC_b2.std():.4f} '
          f' {out.HCC_b2.min():.3f}–{out.HCC_b2.max():.3f}')

    oldp = os.path.join(OUTD, 'image_level_metrics.csv')
    if os.path.exists(oldp):
        mo = pd.read_csv(oldp).set_index('case_id').HCC
        mb = out.set_index('case_id').HCC_b2
        common = [n for n in mb.index if n in mo.index]
        if common:
            a = np.array([float(mo[n]) for n in common])
            b = np.array([float(mb[n]) for n in common])
            print(f' HCC vs HCC_b2 Spearman rho = '
                  f'{pd.Series(a).corr(pd.Series(b), method="spearman"):.3f} (n={len(common)})')

    d = d.merge(out[['case_id', 'HCC_b2']], on='case_id', how='left')
    model(d, m8, args.repeats)
    print(f'\n-> {b2fp}')
    print(f'-> {os.path.join(OUTM, "b2_hcc_models.csv")}')

if __name__ == '__main__':
    main()
