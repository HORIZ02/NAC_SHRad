# -*- coding: utf-8 -*-
#!/usr/bin/env python3
import argparse
import importlib.util
import os
import sys
import tempfile
import time
import warnings

import numpy as np
import pandas as pd
import nibabel as nib
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
ROOT = os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, 'nifti', 'raw')
ROI = os.path.join(ROOT, 'nifti', 'roi')
HABT = os.path.join(ROOT, 'data', 'habitat_texture')
FEAT = os.path.join(ROOT, 'data', 'features')
OUTM = os.path.join(ROOT, 'results', 'models')
os.makedirs(HABT, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

ALL_SRC = ['DCE01', 'DCE02', 'DCE03', 'DCE04', 'DCE05', 'DCE06',
           'T1', 'T2FS', 'T2NOFS', 'DWIB0', 'DWIHB', 'ADC']
SUFFIX = {'T1': 'T1WI', 'T2FS': 'T2FS', 'T2NOFS': 'T2NoFS',
          'DWIB0': 'DWI_b0', 'ADC': 'ADC'}
BASE = ['HER2pos', 'TNBC', 'platinum', 'Z_ki67']
FO = ['Mean', 'Median', 'Minimum', 'Maximum', '10Percentile', '90Percentile', 'Range',
      'StandardDeviation', 'Variance', 'Skewness', 'Kurtosis', 'Entropy', 'Uniformity',
      'Energy', 'TotalEnergy', 'RootMeanSquared', 'InterquartileRange', 'MeanAbsoluteDeviation']

def _load(n, p):
    sp = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m

def img_path(nm, src):
    if src.startswith('DCE'):
        return os.path.join(RAW, f'{nm}_DCE_ph{src[-2:]}.nii.gz')
    if src == 'DWIHB':
        for b in ('b1000', 'b800'):
            p = os.path.join(RAW, f'{nm}_DWI_{b}.nii.gz')
            if os.path.exists(p):
                return p
        return os.path.join(RAW, f'{nm}_DWI_b1000.nii.gz')
    return os.path.join(RAW, f'{nm}_{SUFFIX[src]}.nii.gz')

def roi_path(nm, src):
    if src.startswith('DCE'):
        return os.path.join(ROI, f'{nm}_ROI_DCE_ph{src[-2:]}.nii.gz')
    if src == 'DWIHB':
        return os.path.join(ROI, f'{nm}_ROI_DWI_highb.nii.gz')
    return os.path.join(ROI, f'{nm}_ROI_{SUFFIX[src]}.nii.gz')

def voxel_texture(nm, src):
    from radiomics import featureextractor
    ip, rp = img_path(nm, src), roi_path(nm, src)
    if not (os.path.exists(ip) and os.path.exists(rp)):
        return None, None, None
    ref = nib.load(ip)
    arr = np.asarray(ref.dataobj, dtype=np.float32)
    m = np.asarray(nib.load(rp).dataobj) > 0.5
    if not m.any():
        return None, None, None
    v = arr.copy()
    v[~m] = 0
    v = v - v[m].min() + 1.0
    v[~m] = 0
    td = tempfile.mkdtemp()
    ti, tm = os.path.join(td, 'i.nii.gz'), os.path.join(td, 'm.nii.gz')
    nib.save(nib.Nifti1Image(v.astype(np.float32), ref.affine, ref.header), ti)
    nib.save(nib.Nifti1Image(m.astype(np.uint8), ref.affine, ref.header), tm)
    ex = featureextractor.RadiomicsFeatureExtractor()
    ex.disableAllFeatures()
    ex.enableFeatureClassByName('firstorder')
    ex.settings['voxelBased'] = True
    ex.settings['kernelRadius'] = 1
    ex.settings['binCount'] = 64
    res = ex.execute(ti, tm)
    cols = [np.asarray(res[f'original_firstorder_{f}']).ravel()
            for f in FO if f'original_firstorder_{f}' in res]
    if not cols:
        return None, None, None
    return np.column_stack(cols), m, ref

def stage_a(names, sources):
    rows = []
    for si, src in enumerate(sources, 1):
        done = 0
        for i, nm in enumerate(names, 1):
            import glob as _g
            if _g.glob(os.path.join(HABT, f'{nm}_{src}_k*_habitat.nii.gz')):
                done += 1
                continue
            t0 = time.time()
            M, m, ref = voxel_texture(nm, src)
            if M is None:
                rows.append(dict(case_id=nm, source=src, status='failed'))
                continue
            cs = np.argwhere(m)
            mn, mx = cs.min(0), cs.max(0)
            dims = tuple(int(mx[j] - mn[j] + 1) for j in range(3))
            sl = tuple(slice(int(mn[j]), int(mx[j]) + 1) for j in range(3))
            crop = m[sl]
            if int(np.prod(dims)) != M.shape[0]:
                rows.append(dict(case_id=nm, source=src, status='bbox'))
                continue
            Mroi = np.nan_to_num(M.reshape(*dims, M.shape[1])[crop])
            Z = StandardScaler().fit_transform(Mroi)
            sub = Z[np.random.default_rng(20261119).choice(len(Z), min(3000, len(Z)), replace=False)]
            best = (-2, 2)
            for k in (2, 3):
                km = KMeans(k, n_init=10, random_state=20261119).fit(sub)
                s = silhouette_score(sub, km.labels_)
                if s > best[0]:
                    best = (s, k)
            sil, k = best
            km = KMeans(k, n_init=20, random_state=20261119).fit(Z)
            crop_lab = np.zeros(crop.shape, dtype=np.int16)
            crop_lab[crop] = km.labels_ + 1
            hb = np.zeros(m.shape, dtype=np.int16)
            hb[sl] = crop_lab
            nib.save(nib.Nifti1Image(hb, ref.affine, ref.header),
                     os.path.join(HABT, f'{nm}_{src}_k{k}_habitat.nii.gz'))
            rows.append(dict(case_id=nm, source=src, status=f'OK(K={k})', K=k,
                             silhouette=round(sil, 4), kw_280=int(m.sum()),
                             kw_787=round(time.time() - t0, 1)))
            if i % 10 == 0:
                print(f' [{src} {si}/{len(sources)}] {i}/{len(names)} '
                      f'{nm} K={k} {time.time()-t0:.0f}s', flush=True)
        print(f'[{src}] done, skipped {done} cases', flush=True)
    old = os.path.join(FEAT, 'texture_habitat_qc.csv')
    new = pd.DataFrame(rows)
    if os.path.exists(old) and len(new):
        o = pd.read_csv(old)
        new = pd.concat([o, new], ignore_index=True).drop_duplicates(['case_id', 'source'], keep='last')
    if len(new):
        new.to_csv(old, index=False, encoding='utf-8-sig')
        print(f'\n {len(new)} -> {old}')

def stage_b(sources):
    base5 = _load('b5', os.path.join(ROOT, 'scripts', '5_habitat_spatial_features.py'))
    base5.HAB = HABT
    qc = pd.read_csv(os.path.join(FEAT, 'texture_habitat_qc.csv'))
    qc = qc[qc['status'].astype(str).str.startswith('OK')]
    if sources:
        qc = qc[qc['source'].isin(sources)]
    recs = []
    for _, r in qc.iterrows():
        rec = base5.process_case(str(r['case_id']), str(r['source']), int(r['K']))
        if rec is not None:
            recs.append(rec)
    w = pd.DataFrame(recs).rename(columns={'patient': 'case_id', 'modality': 'source'})
    w.to_csv(os.path.join(FEAT, 'habitat_spatial_features_tex.csv'), index=False, encoding='utf-8-sig')
    print(f'habitat {w.shape} -> data/features/habitat_spatial_features_tex.csv')

def stage_c(repeats=10, clf_names=('Firth',)):
    m8 = _load('m8', os.path.join(ROOT, 'scripts', '8_modeling.py'))
    m11 = _load('m11', os.path.join(ROOT, 'scripts', '11_all_features_all_classifiers.py'))
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    d = m8.build()
    yord = d['MP'].values.astype(int)
    y = d['y'].values
    Z = lambda v: (v - np.nanmean(v)) / (np.nanstd(v, ddof=1) if np.nanstd(v, ddof=1) > 1e-9 else 1)
    d['Z_ki67'] = Z(d['Ki67'].values.astype(float))
    tx = pd.read_csv(os.path.join(FEAT, 'habitat_spatial_features_tex.csv'))
    pass
    feat_cols = [c for c in tx.columns if c.startswith('h_') or c.startswith('p_')]
    wide = {}
    for _, r in tx.iterrows():
        key = r['case_id']
        if key not in wide:
            wide[key] = {}
        for c in feat_cols:
            wide[key][f"{r['source']}_{c}"] = r[c]
    W = pd.DataFrame.from_dict(wide, orient='index').reset_index().rename(columns={'index': 'case_id'})
    feats = [c for c in W.columns if c != 'case_id']
    d = d.merge(W, on='case_id', how='left')
    print(f'habitatfeature {len(feats)} ({tx["source"].nunique()} source × {len(feat_cols)})')

    baseX = np.column_stack([d[c].values for c in BASE])
    folds = [list(StratifiedKFold(5, shuffle=True, random_state=20261119 + r).split(baseX, y))
             for r in range(repeats)]

    def oof(make, col):
        P = np.zeros((repeats, len(y)))
        for r, fs in enumerate(folds):
            for tr, te in fs:
                Xtr, Xte = baseX[tr].copy(), baseX[te].copy()
                if col is not None:
                    mu, sd = np.nanmean(col[tr]), np.nanstd(col[tr], ddof=1)
                    sd = sd if sd > 1e-9 else 1.0
                    Xtr = np.column_stack([Xtr, np.nan_to_num((col[tr] - mu) / sd)])
                    Xte = np.column_stack([Xte, np.nan_to_num((col[te] - mu) / sd)])
                c = make()
                c.fit(Xtr, yord[tr] if isinstance(c, m11.OrdinalClf) else y[tr])
                P[r, te] = c.predict_proba(Xte)[:, 1]
        return P.mean(0)

    allc = m11.classifiers()
    clfs = {n: allc[n] for n in clf_names if n in allc}
    basep, base_auc = {}, {}
    for n, mk in clfs.items():
        basep[n] = oof(mk, None)
        base_auc[n] = roc_auc_score(y, basep[n])
    print('baseline AUC: ' + ' '.join(f'{k}={v:.4f}' for k, v in base_auc.items()), flush=True)

    out_fp = os.path.join(OUTM, 'texture_habitat_models.csv')
    done = set()
    if os.path.exists(out_fp):
        d0 = pd.read_csv(out_fp)
        done = set(zip(d0['feature'], d0['classifier'])) if 'classifier' in d0.columns else set()

    rows = []
    for i, f in enumerate(feats, 1):
        v = pd.to_numeric(d[f], errors='coerce')
        if v.notna().sum() < 80 or v.nunique() < 3:
            continue
        vv = v.fillna(v.median()).values
        for n, mk in clfs.items():
            if (f, n) in done:
                continue
            p = oof(mk, vv)
            auc = roc_auc_score(y, p)
            _, _, pv = m8.delong_test(y, p, basep[n])
            rows.append(dict(source=f.split('_')[0], feature=f, classifier=n, AUC=auc,
                             AUC_baseline=base_auc[n], ΔAUC=auc - base_auc[n], DeLong_P=pv))
        if i % 50 == 0:
            print(f' {i}/{len(feats)}', flush=True)
        if i % 100 == 0 and rows:
            pd.DataFrame(rows).to_csv(out_fp, mode='a', index=False,
                                      header=not os.path.exists(out_fp), encoding='utf-8-sig')
            rows = []
    if rows:
        pd.DataFrame(rows).to_csv(out_fp, mode='a', index=False,
                                  header=not os.path.exists(out_fp), encoding='utf-8-sig')
    out = pd.read_csv(out_fp)
    out['FDR'] = m11.bh(out['DeLong_P'].fillna(1).values)
    out.to_csv(out_fp, index=False, encoding='utf-8-sig')
    print(out.sort_values('ΔAUC', ascending=False).head(8).round(4).to_string(index=False))
    print(f'\n {len(out)}; FDR<0.05: {int((out.FDR<0.05).sum())}; '
          f'ΔAUC≥0.05: {int((out["ΔAUC"]>=0.05).sum())}')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='ALL')
    ap.add_argument('--sources', default='')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--clfs', default='Firth,,Ridge,,,,CatBoost,XGBoost,LightGBM')
    args = ap.parse_args()
    srcs = [s.strip() for s in args.sources.split(',') if s.strip()] or ALL_SRC
    clf_names = [s.strip() for s in args.clfs.split(',') if s.strip()]
    s = args.stage.upper()
    m8 = _load('m8', os.path.join(ROOT, 'scripts', '8_modeling.py'))
    names = list(m8.build()['case_id'].astype(str))
    if args.limit:
        names = names[:args.limit]
    if s in ('A', 'ALL'):
        stage_a(names, srcs)
    if 'B' in s:
        stage_b(srcs)
    if 'C' in s:
        stage_c(args.repeats, clf_names)

if __name__ == '__main__':
    main()
