# -*- coding: utf-8 -*-
#!/usr/bin/env python3
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
ROOT = os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTM = os.path.join(ROOT, 'results', 'models')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
BASE = ['HER2pos', 'TNBC', 'platinum', 'Z_ki67']
PRIOR_SD = 1.5
NDRAW = 2000

def _load(n, p):
    sp = importlib.util.spec_from_file_location(n, p)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m

def logpost(b, X, y, sd=PRIOR_SD):
    eta = X @ b
    eta = np.clip(eta, -30, 30)
    ll = np.sum(y * eta - np.log1p(np.exp(eta)))
    pen = 0.5 * np.sum(b[1:] ** 2) / sd ** 2
    return -(ll - pen)

def map_fit(X, y, sd=PRIOR_SD):
    X1 = np.column_stack([np.ones(len(X)), X])
    b0 = np.zeros(X1.shape[1])
    r = minimize(logpost, b0, args=(X1, y, sd), method='L-BFGS-B',
                 options=dict(maxiter=2000, ftol=1e-12))
    b = r.x
    pass
    p = len(b)
    H = np.zeros((p, p))
    eps = 1e-5
    for i in range(p):
        for j in range(i, p):
            ei = np.zeros(p); ei[i] = eps
            ej = np.zeros(p); ej[j] = eps
            fpp = logpost(b + ei + ej, X1, y, sd)
            fpm = logpost(b + ei - ej, X1, y, sd)
            fmp = logpost(b - ei + ej, X1, y, sd)
            fmm = logpost(b - ei - ej, X1, y, sd)
            H[i, j] = H[j, i] = (fpp - fpm - fmp + fmm) / (4 * eps * eps)
    cov = np.linalg.pinv(H)
    return b, cov

def pred(b, X):
    eta = np.clip(np.column_stack([np.ones(len(X)), X]) @ b, -30, 30)
    return 1.0 / (1.0 + np.exp(-eta))

def main():
    m8 = _load('m8', os.path.join(ROOT, 'scripts', '8_modeling.py'))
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

    rows, coefs = [], []
    oof_store = {}
    for name, cols in models.items():
        X = np.nan_to_num(np.column_stack([pd.to_numeric(d[c], errors='coerce').values for c in cols]))
        pass
        P = np.zeros((10, len(y)))
        for r in range(10):
            skf = StratifiedKFold(5, shuffle=True, random_state=20261119 + r)
            for tr, te in skf.split(X, y):
                sc = StandardScaler().fit(X[tr])
                b, _ = map_fit(sc.transform(X[tr]), y[tr])
                P[r, te] = pred(b, sc.transform(X[te]))
        p_oof = P.mean(0)
        auc_oof = roc_auc_score(y, p_oof)
        oof_store[name] = p_oof

        pass
        sc = StandardScaler().fit(X)
        Xs = sc.transform(X)
        b, cov = map_fit(Xs, y)
        rng = np.random.default_rng(20261119)
        draws = rng.multivariate_normal(b, cov, NDRAW, check_valid='ignore')
        aucs = np.array([roc_auc_score(y, pred(bb, Xs)) for bb in draws])
        lo, hi = np.percentile(aucs, [2.5, 97.5])

        rows.append(dict(model=name, n_var=len(cols), AUC_oof=auc_oof,
                         AUC_post_mean=float(aucs.mean()), AUC_post_lo=float(lo),
                         AUC_post_hi=float(hi), Ndraw=NDRAW))
        se = np.sqrt(np.diag(cov))
        for j, c in enumerate([''] + cols):
            coefs.append(dict(model=name, variable=c, posterior_mean=float(b[j]),
                              SD=float(se[j]), lo95=float(b[j] - 1.96 * se[j]),
                              hi95=float(b[j] + 1.96 * se[j])))
        print(f'{name}: OOF {auc_oof:.4f} {aucs.mean():.4f} '
              f'({lo:.4f}–{hi:.4f})', flush=True)

    out = pd.DataFrame(rows)
    pass
    base_cols = models['M1_clinical']
    Xb = np.nan_to_num(np.column_stack([pd.to_numeric(d[c], errors='coerce').values for c in base_cols]))
    scb = StandardScaler().fit(Xb)
    bb, covb = map_fit(scb.transform(Xb), y)
    rng = np.random.default_rng(20261120)
    draws_b = rng.multivariate_normal(bb, covb, NDRAW, check_valid='ignore')
    auc_b = np.array([roc_auc_score(y, pred(x, scb.transform(Xb))) for x in draws_b])
    probs = []
    for name, cols in models.items():
        if name == 'M1_clinical':
            probs.append(np.nan)
            continue
        X = np.nan_to_num(np.column_stack([pd.to_numeric(d[c], errors='coerce').values for c in cols]))
        sc = StandardScaler().fit(X)
        b, cov = map_fit(sc.transform(X), y)
        rng2 = np.random.default_rng(20261120)
        draws = rng2.multivariate_normal(b, cov, NDRAW, check_valid='ignore')
        auc_x = np.array([roc_auc_score(y, pred(x, sc.transform(X))) for x in draws])
        probs.append(float(np.mean(auc_x - auc_b > 0)))
    out['P_ΔAUC0'] = probs

    out.to_csv(os.path.join(OUTM, 'bayes_logit.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(coefs).to_csv(os.path.join(OUTM, 'bayes_coef.csv'), index=False, encoding='utf-8-sig')
    print('\n' + out.round(4).to_string(index=False))
    print(f'\n-> {os.path.join(OUTM, "bayes_logit.csv")}')
    print(f'-> {os.path.join(OUTM, "bayes_coef.csv")}')

if __name__ == '__main__':
    main()
