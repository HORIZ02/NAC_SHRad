# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd

ROOT = os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(ROOT, 'k_analysis_results', 'k5_analysis', 't1wi_subanalysis', '01_data',
                 'T1WI_K5_101x90.csv')
META = ['case_id', 'MP', 'Grade', 'HER2pos', 'TNBC', 'platinum', 'Ki67', 'Z_ki67', 'y']
RNG = np.random.default_rng(20261130)

def clean(X):
    X = X.apply(pd.to_numeric, errors='coerce')
    X = X.dropna(axis=1, how='all')
    X = X.fillna(X.median())
    Z = (X - X.mean()) / X.std(ddof=1).replace(0, np.nan)
    return Z.dropna(axis=1)

def eig_of(Z):
    C = np.corrcoef(Z.values.T)
    e = np.sort(np.linalg.eigvalsh(C))[::-1]
    return e[e > 1e-9]

def summary(X, label, nrand=1000):
    Z = clean(X)
    n, p = Z.shape
    eig = eig_of(Z)
    var = eig / eig.sum()
    cum = np.cumsum(var)
    n90 = int(np.searchsorted(cum, 0.90) + 1)
    n95 = int(np.searchsorted(cum, 0.95) + 1)
    eff = (eig.sum() ** 2) / (eig ** 2).sum()

    pass
    eff_rand, eig_rand = [], []
    for _ in range(nrand):
        R = RNG.standard_normal((n, p))
        er = eig_of(pd.DataFrame(R))
        eff_rand.append((er.sum() ** 2) / (er ** 2).sum())
        if len(eig_rand) < 100:
            eig_rand.append(er[:min(20, len(er))])
    eff_rand = np.array(eff_rand)
    pctl = (eff_rand < eff).mean() * 100
    lam95 = np.percentile(np.array(eig_rand), 95, axis=0) if eig_rand else None
    n_pa = 0
    if lam95 is not None:
        n_pa = int(np.sum(eig[:len(lam95)] > lam95))

    print('\n%s' % label)
    print(' feature %d, %d' % (p, n))
    print(' 90%% %d (feature %.0f%%); 95%% %d ' % (n90, 100*n90/p, n95))
    print(' (and): %.1f baseline %.1f (%d, %.0f)'
          % (eff, eff_rand.mean(), nrand, pctl))
    print(' Kaiser λ>1: %d' % int((eig > 1).sum()))
    print(': %d' % n_pa)
    print(' PC1 %.1f%%, 3 %.1f%%' % (100*var[0], 100*cum[2]))
    return dict(p=p, n90=n90, eff=eff, eff_rand=eff_rand.mean(), n_pa=n_pa)

def main():
    df = pd.read_csv(P, encoding='utf-8-sig')
    feat = [c for c in df.columns if c not in META]
    print(':', len(feat), ' (= 90)')

    summary(df[feat], 'T1WI K=5: all 90 ')

    intra = [c for c in feat if '_h_' in c]
    inter = [c for c in feat if '_p_' in c]
    print('\nhabitat %d, habitat %d ' % (len(intra), len(inter)))
    summary(df[intra], 'habitat (%d)' % len(intra))
    summary(df[inter], 'habitat (%d)' % len(inter))

if __name__ == '__main__':
    main()
