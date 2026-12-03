# -*- coding: utf-8 -*-
#!/usr/bin/env python3
import argparse
import importlib.util
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
ROOT = os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'models')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
BASE = ['HER2pos', 'TNBC', 'platinum', 'Z_ki67']

def _load(n, p):
    sp = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m

m8 = _load('m8', os.path.join(ROOT, 'scripts', '8_modeling.py'))
m11 = _load('m11', os.path.join(ROOT, 'scripts', '11_all_features_all_classifiers.py'))

def wide_texture():
    r = pd.read_csv(os.path.join(ROOT, 'data', 'features', 'radiomics_k2.csv'))
    feats = [c for c in r.columns if c.startswith('original_')]
    r['habitat'] = r['habitat'].map({1: 'H1', 2: 'H2'})
    r['k'] = r['source'].astype(str) + '_' + r['habitat']
    cols = {}
    for _, row in r.iterrows():
        pre = row['k']
        key = row['patient']
        if key not in cols:
            cols[key] = {}
        for f in feats:
            cols[key][f'{pre}_{f}'] = row[f]
    w = pd.DataFrame.from_dict(cols, orient='index')
    w.index.name = 'case_id'
    w = w.reset_index()
    return w, feats

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--clfs', default='Firth,,')
    args = ap.parse_args()

    d = m8.build()
    y5 = d['y'].values
    yord = d['MP'].values.astype(int)
    Z = lambda v: (v - np.nanmean(v)) / (np.nanstd(v, ddof=1) if np.nanstd(v, ddof=1) > 1e-9 else 1)
    d['Z_ki67'] = Z(d['Ki67'].values.astype(float))

    w, feats = wide_texture()
    feats = [c for c in w.columns if c != 'case_id']
    print(f' {w.shape}; feature {len(feats)} (12 source × 2 habitat × {len([c for c in w.columns if c.startswith("DCE01_H1_")])} feature)')
    d = d.merge(w, on='case_id', how='left')
    miss = d[feats].isna().all(1).sum()
    print(f' case {miss} (= 0)')

    allc = m11.classifiers()
    names = [s.strip() for s in args.clfs.split(',') if s.strip()]
    clfs = {n: allc[n] for n in names if n in allc}
    print('classifier: ' + ', '.join(clfs))

    baseX = np.column_stack([d[c].values for c in BASE])
    folds = []
    for r in range(args.repeats):
        skf = StratifiedKFold(args.folds, shuffle=True, random_state=20261119 + r)
        folds.append(list(skf.split(baseX, y5)))

    def oof(make, col):
        P = np.zeros((args.repeats, len(y5)))
        for r, fs in enumerate(folds):
            for tr, te in fs:
                Xtr, Xte = baseX[tr].copy(), baseX[te].copy()
                if col is not None:
                    v = col
                    mu, sd = np.nanmean(v[tr]), np.nanstd(v[tr], ddof=1)
                    sd = sd if sd > 1e-9 else 1.0
                    Xtr = np.column_stack([Xtr, np.nan_to_num((v[tr] - mu) / sd)])
                    Xte = np.column_stack([Xte, np.nan_to_num((v[te] - mu) / sd)])
                sc = StandardScaler().fit(Xtr)
                A, B = sc.transform(Xtr), sc.transform(Xte)
                clf = make()
                clf.fit(A, yord[tr] if isinstance(clf, m11.OrdinalClf) else y5[tr])
                P[r, te] = clf.predict_proba(B)[:, 1]
        return P.mean(0)

    basep, base_auc = {}, {}
    for name, mk in clfs.items():
        p = oof(mk, None)
        basep[name] = p
        base_auc[name] = float(roc_auc_score(y5, p))
    print('baseline AUC: ' + ' '.join(f'{k}={v:.4f}' for k, v in base_auc.items()), flush=True)

    out_fp = os.path.join(OUT, 'texture_models.csv')
    done = set()
    if os.path.exists(out_fp):
        d0 = pd.read_csv(out_fp)
        done = set(zip(d0['feature'], d0['classifier']))
        print(f'[RESUME] done {len(done)} ')

    t0 = time.time()
    rows = []
    for i, f in enumerate(feats, 1):
        v = pd.to_numeric(d[f], errors='coerce')
        if v.notna().sum() < 80 or v.nunique() < 3:
            continue
        v = v.fillna(v.median()).values
        for name, mk in clfs.items():
            if (f, name) in done:
                continue
            try:
                p = oof(mk, v)
                auc = float(roc_auc_score(y5, p))
                _, _, pv = m8.delong_test(y5, p, basep[name])
            except Exception:
                continue
            src, hab = f.split('_')[0], f.split('_')[1]
            rows.append(dict(source=src, habitat=hab, feature=f, classifier=name, AUC=auc,
                             AUC_baseline=base_auc[name], ΔAUC=auc - base_auc[name], DeLong_P=pv))
        if i % 50 == 0 or i == len(feats):
            el = time.time() - t0
            print(f' {i}/{len(feats)} {el:.0f}s {el/i*(len(feats)-i):.0f}s', flush=True)
            if rows:
                pd.DataFrame(rows).to_csv(out_fp, mode='a', index=False,
                                          header=not os.path.exists(out_fp), encoding='utf-8-sig')
                rows = []
    if rows:
        pd.DataFrame(rows).to_csv(out_fp, mode='a', index=False,
                                  header=not os.path.exists(out_fp), encoding='utf-8-sig')

    d2 = pd.read_csv(out_fp)
    d2['FDR'] = m11.bh(d2['DeLong_P'].fillna(1).values)
    d2.to_csv(out_fp, index=False, encoding='utf-8-sig')
    print(f'\n {len(d2)}; FDR<0.05: {int((d2.FDR<0.05).sum())}; '
          f'ΔAUC≥0.05: {int((d2["ΔAUC"]>=0.05).sum())}')
    print(f'-> {out_fp}')

if __name__ == '__main__':
    main()
