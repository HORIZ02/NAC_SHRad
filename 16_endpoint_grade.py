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
OUTM = os.path.join(ROOT, 'results', 'models')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from io_util import read_csv_fix

FILES = {2: 'habitat_spatial_features.csv', 3: 'habitat_spatial_features_k3.csv',
         4: 'habitat_spatial_features_k4.csv', 5: 'habitat_spatial_features_k5.csv'}
SRC = ['DCE01', 'DCE02', 'DCE03', 'DCE04', 'DCE05', 'DCE06',
       'T1', 'T2FS', 'T2NOFS', 'DWIB0', 'DWIHB', 'ADC']
BASE = ['HER2pos', 'TNBC', 'platinum', 'Z_ki67']

def _load(n, p):
    sp = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', default='2')
    ap.add_argument('--clfs', default='Firth')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--folds', type=int, default=5)
    args = ap.parse_args()

    m8 = _load('m8', os.path.join(ROOT, 'scripts', '8_modeling.py'))
    m11 = _load('m11', os.path.join(ROOT, 'scripts', '11_all_features_all_classifiers.py'))

    d = m8.build()
    Z = lambda v: (v - np.nanmean(v)) / (np.nanstd(v, ddof=1) if np.nanstd(v, ddof=1) > 1e-9 else 1)
    d['Z_ki67'] = Z(d['Ki67'].values.astype(float))
    d = d[d['Grade'].notna()].reset_index(drop=True)
    grade = d['Grade'].values.astype(int)
    print(f'case {len(d)}; Grade {pd.Series(grade).value_counts().sort_index().to_dict()}')

    ENDPOINTS = {'grade3': (grade >= 3).astype(int), 'grade_ord': grade}
    baseX = np.column_stack([pd.to_numeric(d[c], errors='coerce').values for c in BASE])

    ks = [2, 3, 4, 5] if args.k == 'all' else [int(args.k)]
    allc = m11.classifiers()
    names = [s.strip() for s in args.clfs.split(',') if s.strip()]
    clfs = {n: allc[n] for n in names if n in allc}
    if not clfs:
        raise SystemExit(f'noneavailableclassifier: {names}')
    print('classifier: ' + ', '.join(clfs))

    out_fp = os.path.join(OUTM, 'grade_models.csv')
    done = set()
    if os.path.exists(out_fp):
        d0 = pd.read_csv(out_fp)
        done = set(zip(d0[''], d0['feature'], d0['classifier']))
        print(f'[RESUME] done {len(done)} ')

    rows = []
    for k in ks:
        h = read_csv_fix(os.path.join(ROOT, 'data', 'features', FILES[k]))
        if 'case_id' not in h.columns:
            h = h.rename(columns={h.columns[0]: 'case_id'})
        feats = [c for c in h.columns if c.split('_')[0] in SRC]
        dd = d.merge(h[['case_id'] + feats], on='case_id', how='left')
        print(f'K={k}: feature {len(feats)}')

        for ep, y in ENDPOINTS.items():
            if len(np.unique(y)) < 2:
                continue
            folds = [list(StratifiedKFold(args.folds, shuffle=True,
                                          random_state=20261119 + r).split(baseX, y))
                     for r in range(args.repeats)]

            def oof(make, col):
                P = np.zeros((args.repeats, len(y)))
                for r, fs in enumerate(folds):
                    for tr, te in fs:
                        Xtr, Xte = baseX[tr].copy(), baseX[te].copy()
                        if col is not None:
                            mu, sd = np.nanmean(col[tr]), np.nanstd(col[tr], ddof=1)
                            sd = sd if sd > 1e-9 else 1.0
                            Xtr = np.column_stack([Xtr, np.nan_to_num((col[tr] - mu) / sd)])
                            Xte = np.column_stack([Xte, np.nan_to_num((col[te] - mu) / sd)])
                        sc = StandardScaler().fit(Xtr)
                        c = make()
                        t = y[tr] + 1 if isinstance(c, m11.OrdinalClf) else y[tr]
                        c.fit(sc.transform(Xtr), t)
                        P[r, te] = c.predict_proba(sc.transform(Xte))[:, 1]
                return P.mean(0)

            basep, base_auc = {}, {}
            for n, mk in clfs.items():
                try:
                    basep[n] = oof(mk, None)
                    base_auc[n] = float(roc_auc_score(y, basep[n]))
                except Exception as e:
                    print(f' baselinefailed {ep}/{n}: {type(e).__name__}')
            print(f' {ep} baseline: ' + ' '.join(f'{a}={b:.4f}' for a, b in base_auc.items()), flush=True)

            t0 = time.time()
            for i, f in enumerate(feats, 1):
                v = pd.to_numeric(dd[f], errors='coerce')
                if v.notna().sum() < 80 or v.nunique() < 3:
                    continue
                v = v.fillna(v.median()).values
                for n, mk in clfs.items():
                    if (ep, f, n) in done or n not in base_auc:
                        continue
                    try:
                        p = oof(mk, v)
                        auc = float(roc_auc_score(y, p))
                        _, _, pv = m8.delong_test(y, p, basep[n])
                    except Exception:
                        continue
                    rows.append(dict(endpoint=ep, K=k, feature=f, classifier=n, AUC=auc,
                                     AUC_baseline=base_auc[n], ΔAUC=auc - base_auc[n], DeLong_P=pv))
                if i % 50 == 0:
                    el = time.time() - t0
                    print(f' K={k} {ep} {i}/{len(feats)} {el:.0f}s', flush=True)
                    if rows:
                        pd.DataFrame(rows).to_csv(out_fp, mode='a', index=False,
                                                  header=not os.path.exists(out_fp),
                                                  encoding='utf-8-sig')
                        rows = []
            if rows:
                pd.DataFrame(rows).to_csv(out_fp, mode='a', index=False,
                                          header=not os.path.exists(out_fp), encoding='utf-8-sig')
                rows = []

    out = pd.read_csv(out_fp)
    out['FDR'] = m11.bh(out['DeLong_P'].fillna(1).values)
    out.to_csv(out_fp, index=False, encoding='utf-8-sig')
    print(f'\n {len(out)}; FDR<0.05: {int((out.FDR<0.05).sum())}; '
          f'ΔAUC≥0.05: {int((out["ΔAUC"]>=0.05).sum())}')
    print(out.sort_values('ΔAUC', ascending=False).head(8).round(4).to_string(index=False))

if __name__ == '__main__':
    main()
