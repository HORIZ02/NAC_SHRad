# -*- coding: utf-8 -*-
#!/usr/bin/env python3
import os
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

import importlib.util

warnings.filterwarnings('ignore')
ROOT = os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'results', 'models')
os.makedirs(OUT, exist_ok=True)

spec = importlib.util.spec_from_file_location('m8', os.path.join(ROOT, 'scripts', '8_modeling.py'))
m8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m8)

CONT = ['ki67', 'SHS', 'HCC', 'EHE']
BASE = ['HER2pos', 'TNBC', 'platinum', 'ki67']
MODELS = {'M1_clinical': BASE,
          'M2_clin_SHS': BASE + ['SHS'],
          'M3_clin_HCC': BASE + ['HCC'],
          'M4_clin_EHE': BASE + ['EHE']}
REPEATS, FOLDS, SEED = 10, 5, 20261118

pass
def ordinal_fit(X, y, lam=1.0, max_iter=500):
    pass
    X = np.asarray(X, float)
    y = np.asarray(y, int)
    n, p = X.shape
    K = int(y.max())

    def unpack(par):
        beta = par[:p]
        th = np.empty(K - 1)
        th[0] = par[p]
        for k in range(1, K - 1):
            th[k] = th[k - 1] + np.exp(par[p + k])
        return beta, th

    def nll(par):
        beta, th = unpack(par)
        eta = X @ beta
        # P(Y <= k) = sigmoid(th_k - eta)
        cum = 1.0 / (1.0 + np.exp(-(th[None,:] - eta[:, None])))
        cum = np.clip(cum, 1e-9, 1 - 1e-9)
        lower = np.where(y[:, None] > 1, np.concatenate([np.zeros((n, 1)), cum], axis=1)[
            np.arange(n), y - 1], 0.0)
        upper = np.concatenate([cum, np.ones((n, 1))], axis=1)[np.arange(n), y - 1]
        prob = np.clip(upper - lower, 1e-12, None)
        return -np.sum(np.log(prob)) + lam * np.sum(beta ** 2)

    par0 = np.concatenate([np.zeros(p), [-2.0], np.log(np.ones(K - 2) * 0.8)])
    res = optimize.minimize(nll, par0, method='L-BFGS-B',
                            options={'maxiter': max_iter})
    return res.x, y.max()

def ordinal_pmax5(par, X, K):
    beta = par[:len(X[0])]
    th = np.empty(K - 1)
    th[0] = par[len(beta)]
    for k in range(1, K - 1):
        th[k] = th[k - 1] + np.exp(par[len(beta) + k])
    eta = X @ beta
    p_le = 1.0 / (1.0 + np.exp(-(th[-1] - eta)))
    return 1.0 - p_le

pass
def cv_run(d, feats, strategy):
    y5 = d['y'].values
    yord = d['MP'].values.astype(int)
    strat = y5 if strategy != 'ordinal' else yord
    oof = np.zeros((REPEATS, len(d)))
    for r in range(REPEATS):
        skf = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED + r)
        for tr, te in skf.split(d, strat):
            Xtr = d.iloc[tr][feats].astype(float).copy()
            Xte = d.iloc[te][feats].astype(float).copy()
            for c in CONT:
                if c in feats:
                    mu, sd = Xtr[c].mean(), Xtr[c].std(ddof=1)
                    sd = sd if sd > 1e-9 else 1.0
                    Xtr[c] = (Xtr[c] - mu) / sd
                    Xte[c] = (Xte[c] - mu) / sd

            if strategy == 'ridge':
                clf = LogisticRegression(penalty='l2', C=1.0, solver='lbfgs',
                                         max_iter=2000)
                clf.fit(Xtr.values, y5[tr])
                oof[r, te] = clf.predict_proba(Xte.values)[:, 1]
            elif strategy == 'spline':
                cont_feats = [c for c in feats if c in CONT]
                lin_feats = [c for c in feats if c not in CONT]
                pipe = Pipeline([
                    ('spl', SplineTransformer(n_knots=4, degree=3,
                                              include_bias=False)),
                    ('sc', StandardScaler()),
                    ('lr', LogisticRegression(penalty='l2', C=1.0, max_iter=3000))])
                if cont_feats and lin_feats:
                    pipe.fit(Xtr[cont_feats].values, y5[tr])
                    p_cont = pipe.predict_proba(Xte[cont_feats].values)[:, 1]
                    clf2 = LogisticRegression(penalty='l2', C=1.0, max_iter=3000)
                    clf2.fit(Xtr[lin_feats].values, y5[tr])
                    p_lin = clf2.predict_proba(Xte[lin_feats].values)[:, 1]
                    oof[r, te] = 0.5 * (p_cont + p_lin)
                else:
                    pipe.fit(Xtr.values, y5[tr])
                    oof[r, te] = pipe.predict_proba(Xte.values)[:, 1]
            elif strategy == 'ordinal':
                par, K = ordinal_fit(Xtr.values, yord[tr])
                oof[r, te] = ordinal_pmax5(par, Xte.values, K)
    return oof.mean(axis=0)

def main():
    d = m8.build()
    y = d['y'].values
    print(f'case {len(d)} | MP5 {int(y.sum())}')

    rows = []
    pass
    for name, feats in MODELS.items():
        p_firth = m8.run_cv(d, feats, REPEATS, FOLDS)[0]
        rows.append(dict(model=name, strategy='Firth', auc=roc_auc_score(y, p_firth)))
        print(f' {name:14s} Firth AUC={rows[-1]["auc"]:.4f}')
    for strat in ['ridge', 'spline', 'ordinal']:
        for name, feats in MODELS.items():
            p = cv_run(d, feats, strat)
            auc = roc_auc_score(y, p)
            rows.append(dict(model=name, strategy=strat, auc=auc))
            print(f' {name:14s} {strat:8s} AUC={auc:.4f}')

    out = pd.DataFrame(rows)
    piv = out.pivot(index='model', columns='strategy', values='auc')
    piv['Δridge_vs_Firth'] = piv['ridge'] - piv['Firth']
    piv['Δspline_vs_Firth'] = piv['spline'] - piv['Firth']
    piv['Δordinal_vs_Firth'] = piv['ordinal'] - piv['Firth']
    piv.to_csv(os.path.join(OUT, 'sensitivity_models.csv'), encoding='utf-8-sig')

    md = ['#: ', '',
          f'case {len(d)}, MP5 {int(y.sum())}; 5 × {REPEATS}. ', '',
          '| | Firth | Ridge | | (P(MP=5)) |', '|---|---|---|---|---|']
    for m in piv.index:
        md.append(f"| {m} | {piv.loc[m,'Firth']:.4f} | {piv.loc[m,'ridge']:.4f} | "
                  f"{piv.loc[m,'spline']:.4f} | {piv.loc[m,'ordinal']:.4f} |")
    md += ['', '| | ΔRidge | Δ | Δ |', '|---|---|---|---|']
    for m in piv.index:
        md.append(f"| {m} | {piv.loc[m,'Δridge_vs_Firth']:+.4f} | "
                  f"{piv.loc[m,'Δspline_vs_Firth']:+.4f} | {piv.loc[m,'Δordinal_vs_Firth']:+.4f} |")
    md += ['', ': MP 1–5, P(MP=5) and MP5 AUC; ',
           ' (Ki67 and),. ']
    open(os.path.join(ROOT, 'reports', '.md'), 'w', encoding='utf-8').write('\n'.join(md))

    print('\n' + piv.round(4).to_string())
    print(f'\n-> {OUT}/sensitivity_models.csv')

if __name__ == '__main__':
    main()
