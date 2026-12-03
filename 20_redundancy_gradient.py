# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd

ROOT = os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
META = ['case_id', 'MP', 'Grade', 'HER2pos', 'TNBC', 'platinum', 'Ki67', 'Z_ki67', 'y']
RNG = np.random.default_rng(20261130)
N_PA = 500

def clean(X):
    X = X.apply(pd.to_numeric, errors='coerce')
    X = X.dropna(axis=1, how='all')
    X = X.fillna(X.median())
    Z = (X - X.mean()) / X.std(ddof=1).replace(0, np.nan)
    return Z.dropna(axis=1)

def eig_of(A):
    C = np.corrcoef(A.T)
    e = np.sort(np.linalg.eigvalsh(C))[::-1]
    return e[e > 1e-9]

def analyse(path):
    df = pd.read_csv(path, encoding='utf-8-sig')
    feat = [c for c in df.columns if c not in META]
    Z = clean(df[feat])
    n, p = Z.shape
    eig = eig_of(Z.values)
    var = eig / eig.sum()
    cum = np.cumsum(var)
    n90 = int(np.searchsorted(cum, 0.90) + 1)
    eff = (eig.sum() ** 2) / (eig ** 2).sum()

    eff_r, lam = [], []
    for _ in range(N_PA):
        R = RNG.standard_normal((n, p))
        er = eig_of(R)
        eff_r.append((er.sum() ** 2) / (er ** 2).sum())
        lam.append(er[:min(15, len(er))])
    lam95 = np.percentile(np.array(lam), 95, axis=0)
    n_pa = int(np.sum(eig[:len(lam95)] > lam95))
    return dict(p=p, n90=n90, eff=eff, eff_r=np.mean(eff_r), n_pa=n_pa, pc1=100 * var[0])

rows = []
for k in (2, 3, 4, 5):
    fp = os.path.join(ROOT, 'k_analysis_results', 'K%d' % k, 't1wi_subanalysis', '01_data',
                      'T1WI_K%d_101x%s.csv' % (k, {2: 27, 3: 45, 4: 66, 5: 90}[k]))
    d = analyse(fp)
    rows.append((k, d))
    print('K=%d %2d | 90%% %2d | %.1f (%.1f)| %d'
          % (k, d['p'], d['n90'], d['eff'], d['eff_r'], d['n_pa']))

base = rows[0][1]
print('\n K=2: ')
for k, d in rows:
    print(' K=%d ×%.2f ×%.2f ×%.2f'
          % (k, d['p'] / base['p'], (d['p'] * 12 * 9) / (base['p'] * 12 * 9),
             d['n_pa'] / base['n_pa'] if base['n_pa'] else float('nan')))

pd.DataFrame([dict(K=k, **d) for k, d in rows]).to_csv(
    os.path.join(ROOT, 'results', 'models', 'redundancy_gradient.csv'), index=False)
print('\nsaved results/models/redundancy_gradient.csv')
