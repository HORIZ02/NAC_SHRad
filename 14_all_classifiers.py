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
from sklearn.ensemble import RandomForestClassifier
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, WhiteKernel
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

warnings.filterwarnings('ignore')
ROOT = os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'models')
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from io_util import read_csv_fix

FILES = {2: 'habitat_spatial_features.csv',
         3: 'habitat_spatial_features_k3.csv',
         4: 'habitat_spatial_features_k4.csv',
         5: 'habitat_spatial_features_k5.csv'}
SRC = ['DCE01', 'DCE02', 'DCE03', 'DCE04', 'DCE05', 'DCE06',
       'T1', 'T2FS', 'T2NOFS', 'DWIB0', 'DWIHB', 'ADC']
BASE = ['HER2pos', 'TNBC', 'platinum', 'Z_ki67']

def _load(n, p):
    sp = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m

m8 = _load('m8', os.path.join(ROOT, 'scripts', '8_modeling.py'))
m8b = _load('m8b', os.path.join(ROOT, 'scripts', '8b_sensitivity_models.py'))

class FirthClf:
    def fit(self, X, y):
        self.b = m8.firth_fit(np.column_stack([np.ones(len(X)), X]), y)
        return self

    def predict_proba(self, X):
        p = m8.firth_predict(np.column_stack([np.ones(len(X)), X]), self.b)
        return np.column_stack([1 - p, p])

class OrdinalClf:
    def fit(self, X, y):
        self.par, self.K = m8b.ordinal_fit(X, y)
        return self

    def predict_proba(self, X):
        p = np.clip(m8b.ordinal_pmax5(self.par, X, self.K), 1e-9, 1 - 1e-9)
        return np.column_stack([1 - p, p])

def classifiers():
    c = {'Firth': FirthClf,
         'Ridge': lambda: LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', max_iter=2000),
         '': lambda: Pipeline([('spl', SplineTransformer(n_knots=4, degree=3, include_bias=False)),
                                   ('sc', StandardScaler()),
                                   ('lr', LogisticRegression(C=1.0, max_iter=3000))]),
         '': lambda: RandomForestClassifier(n_estimators=500, max_depth=3,
                                                    min_samples_leaf=10, random_state=0, n_jobs=1),
         '': lambda: GaussianProcessClassifier(
             kernel=1.0 * RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
             random_state=0, n_jobs=1),
         '': OrdinalClf}
    try:
        from catboost import CatBoostClassifier
        c['CatBoost'] = lambda: CatBoostClassifier(depth=3, iterations=300, learning_rate=0.05,
                                                   verbose=0, random_seed=0, allow_writing_files=False)
    except Exception:
        pass
    try:
        from lightgbm import LGBMClassifier
        c['LightGBM'] = lambda: LGBMClassifier(num_leaves=4, min_child_samples=10,
                                               n_estimators=300, learning_rate=0.05,
                                               random_state=0, verbose=-1)
    except Exception:
        pass
    try:
        from xgboost import XGBClassifier
        c['XGBoost'] = lambda: XGBClassifier(max_depth=2, n_estimators=300, learning_rate=0.05,
                                             reg_lambda=1.0, random_state=0, eval_metric='logloss',
                                             verbosity=0)
    except Exception:
        pass
    return c

def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    q = np.empty(n)
    q[o] = np.minimum.accumulate((p[o] * n / (np.arange(n) + 1))[::-1])[::-1]
    return np.clip(q, 0, 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=2)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--folds', type=int, default=5)
    args = ap.parse_args()

    d = m8.build()
    y5 = d['y'].values
    yord = d['MP'].values.astype(int)
    Z = lambda v: (v - np.nanmean(v)) / (np.nanstd(v, ddof=1) if np.nanstd(v, ddof=1) > 1e-9 else 1)
    d['Z_ki67'] = Z(d['Ki67'].values.astype(float))

    h = read_csv_fix(os.path.join(ROOT, 'data', 'features', FILES[args.k]))
    if 'case_id' not in h.columns:
        h = h.rename(columns={h.columns[0]: 'case_id'})
    feats = [c for c in h.columns if c.split('_')[0] in SRC]
    d = d.merge(h[['case_id'] + feats], on='case_id', how='left')
    print(f'K={args.k}: feature {len(feats)}; classifier {len(classifiers())}; '
          f'{args.repeats} × {args.folds} kw_175= {args.repeats*args.folds} ')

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
                clf.fit(A, yord[tr] if isinstance(clf, OrdinalClf) else y5[tr])
                P[r, te] = clf.predict_proba(B)[:, 1]
        return P.mean(0)

    clfs = classifiers()
    out_fp = os.path.join(OUT, f'allfeat_clf_k{args.k}.csv')
    done = set()
    if os.path.exists(out_fp):
        d0 = pd.read_csv(out_fp)
        done = set(zip(d0['feature'], d0['classifier']))
        print(f'[RESUME] done {len(done)} feature×classifier ')

    pass
    basep, base_auc = {}, {}
    for name, mk in clfs.items():
        p = oof(mk, None)
        basep[name] = p
        base_auc[name] = float(roc_auc_score(y5, p))
    print('baseline AUC: ' + ' '.join(f'{k}={v:.4f}' for k, v in base_auc.items()))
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
            rows.append(dict(K=args.k, feature=f, classifier=name, AUC=auc,
                             AUC_baseline=base_auc[name], ΔAUC=auc - base_auc[name],
                             DeLong_P=pv))
        if i % 5 == 0 or i == len(feats):
            el = time.time() - t0
            print(f' {i}/{len(feats)} {el:.0f}s {el/i*(len(feats)-i):.0f}s', flush=True)
            if rows:
                pd.DataFrame(rows).to_csv(out_fp, mode='a', index=False, header=not os.path.exists(out_fp),
                                          encoding='utf-8-sig')
                rows = []

    if rows:
        pd.DataFrame(rows).to_csv(out_fp, mode='a', index=False, header=not os.path.exists(out_fp),
                                  encoding='utf-8-sig')
    d = pd.read_csv(out_fp)
    d['FDR'] = bh(d['DeLong_P'].fillna(1).values)
    d.to_csv(out_fp, index=False, encoding='utf-8-sig')
    print(f'\n {len(d)}; FDR<0.05 ΔAUC≥0.05: '
          f'{int(((d.FDR<0.05)&(d["ΔAUC"]>=0.05)).sum())} ')
    print(f'-> {out_fp}')

if __name__ == '__main__':
    main()
