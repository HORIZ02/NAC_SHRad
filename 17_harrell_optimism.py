# -*- coding: utf-8 -*-
#!/usr/bin/env python3
import argparse
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
ROOT = os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTM = os.path.join(ROOT, 'results', 'models')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
BASE = ['HER2pos', 'TNBC', 'platinum', 'Z_ki67']

def _load(n, p):
    sp = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--B', type=int, default=200)
    ap.add_argument('--seed', type=int, default=20261119)
    args = ap.parse_args()

    m8 = _load('m8', os.path.join(ROOT, 'scripts', '8_modeling.py'))
    m11 = _load('m11', os.path.join(ROOT, 'scripts', '11_all_features_all_classifiers.py'))
    d = m8.build()
    y = d['y'].values
    Z = lambda v: (v - np.nanmean(v)) / (np.nanstd(v, ddof=1) if np.nanstd(v, ddof=1) > 1e-9 else 1)
    d['Z_ki67'] = Z(d['Ki67'].values.astype(float))

    models = {'M1_clinical': BASE,
              'M2_clin_SHS': BASE + ['SHS'],
              'M3_clin_HCC': BASE + ['HCC'],
              'M4_clin_EHE': BASE + ['EHE']}
    b2p = os.path.join(ROOT, 'data', 'features', 'image_level_metrics_b2.csv')
    if os.path.exists(b2p):
        b2 = pd.read_csv(b2p)[['case_id', 'HCC_b2']]
        d = d.merge(b2, on='case_id', how='left')
        if d['HCC_b2'].notna().sum() > 90:
            models['M3b_clin_HCC_b2'] = BASE + ['HCC_b2']

    def mat(cols):
        X = np.column_stack([pd.to_numeric(d[c], errors='coerce').values for c in cols])
        return X

    rng = np.random.default_rng(args.seed)
    n = len(y)
    boots = [rng.integers(0, n, n) for _ in range(args.B)]

    rows = []
    for name, cols in models.items():
        X = mat(cols)
        X = np.nan_to_num(X)
        sc = StandardScaler().fit(X)
        A = sc.transform(X)
        # apparent
        clf = m11.FirthClf().fit(A, y)
        p_app = clf.predict_proba(A)[:, 1]
        auc_app = roc_auc_score(y, p_app)

        opts, test_aucs = [], []
        for bi, idx in enumerate(boots, 1):
            if len(np.unique(y[idx])) < 2:
                continue
            Ab, yb = A[idx], y[idx]
            try:
                c = m11.FirthClf().fit(Ab, yb)
                p_tr = c.predict_proba(Ab)[:, 1]
                if len(np.unique(yb)) < 2:
                    continue
                a_tr = roc_auc_score(yb, p_tr)
                p_or = c.predict_proba(A)[:, 1]
                a_or = roc_auc_score(y, p_or)
            except Exception:
                continue
            opts.append(a_tr - a_or)
            test_aucs.append(a_or)
            if bi % 50 == 0:
                print(f' {name} {bi}/{args.B}', flush=True)

        opt = float(np.mean(opts)) if opts else np.nan
        rows.append(dict(model=name, n_var=len(cols), AUC_apparent=auc_app,
                         optimism=opt, AUC_corrected=auc_app - opt if opt == opt else np.nan,
                         n_boot=len(opts),
                         boot_test_mean=float(np.mean(test_aucs)) if test_aucs else np.nan))
        print(f'{name}: apparent {auc_app:.4f} optimism {opt:.4f} corrected {auc_app-opt:.4f}', flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUTM, 'harrell_optimism.csv'), index=False, encoding='utf-8-sig')
    print('\n' + out.round(4).to_string(index=False))
    print(f'\n-> {os.path.join(OUTM, "harrell_optimism.csv")}')

if __name__ == '__main__':
    main()
