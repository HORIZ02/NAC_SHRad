# -*- coding: utf-8 -*-
#!/usr/bin/env python3
import argparse
import os
import time

import numpy as np
import pandas as pd
import nibabel as nib
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

ROOT = os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, 'nifti', 'raw')
ROI = os.path.join(ROOT, 'nifti', 'roi')
HAB = os.path.join(ROOT, 'data', 'habitat')

SOURCES = ['DCE01', 'DCE02', 'DCE03', 'DCE04', 'DCE05', 'DCE06',
           'T1', 'T2FS', 'T2NOFS', 'DWIB0', 'DWIHB', 'ADC']
SUFFIX = {'T1': 'T1WI', 'T2FS': 'T2FS', 'T2NOFS': 'T2NoFS',
          'DWIB0': 'DWI_b0', 'ADC': 'ADC'}
ROI_SUFFIX = {'T1': 'T1WI', 'T2FS': 'T2FS', 'T2NOFS': 'T2NoFS',
              'DWIB0': 'DWI_b0', 'ADC': 'ADC'}

SEEDS = 20
ARI_MIN = 0.75
MAX_FIT = 3000
MAX_SIL = 2000

def img_path(n, s):
    if s.startswith('DCE'):
        return os.path.join(RAW, f'{n}_DCE_ph{s[-2:]}.nii.gz')
    if s == 'DWIHB':
        for b in ('b1000', 'b800'):
            p = os.path.join(RAW, f'{n}_DWI_{b}.nii.gz')
            if os.path.exists(p):
                return p
        return os.path.join(RAW, f'{n}_DWI_b1000.nii.gz')
    return os.path.join(RAW, f'{n}_{SUFFIX[s]}.nii.gz')

def roi_path(n, s):
    if s.startswith('DCE'):
        return os.path.join(ROI, f'{n}_ROI_DCE_ph{s[-2:]}.nii.gz')
    if s == 'DWIHB':
        return os.path.join(ROI, f'{n}_ROI_DWI_highb.nii.gz')
    return os.path.join(ROI, f'{n}_ROI_{ROI_SUFFIX[s]}.nii.gz')

def case_source_k(z, rng):
    pass
    n = z.size
    idx_fit = rng.choice(n, MAX_FIT, replace=False) if n > MAX_FIT else np.arange(n)
    zf = z[idx_fit].reshape(-1, 1)
    idx_sil = rng.choice(n, MAX_SIL, replace=False) if n > MAX_SIL else np.arange(n)
    zs = z[idx_sil].reshape(-1, 1)

    res = {}
    for k in (2, 3, 4, 5):
        labs = []
        for sd in range(SEEDS):
            km = KMeans(n_clusters=k, n_init=1, random_state=1000 + sd)
            labs.append(km.fit_predict(zf))
        aris = [adjusted_rand_score(labs[i], labs[j])
                for i in range(len(labs)) for j in range(i + 1, len(labs))]
        ari = float(np.median(aris))
        pass
        km = KMeans(n_clusters=k, n_init=10, random_state=20261023)
        lb = km.fit_predict(zs)
        sil = float(silhouette_score(zs, lb)) if len(np.unique(lb)) > 1 else -1.0
        res[k] = (ari, sil)

    stable = [k for k in res if res[k][0] >= ARI_MIN]
    if stable:
        k_best = max(stable, key=lambda k: (res[k][1], -k))
        return k_best, res[k_best][0], res[k_best][1], 'ok', k_best
    k_max = max(res, key=lambda k: res[k][0])
    return 2, res[2][0], res[2][1], f'no_stable(best_ariK={k_max})', k_max

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    names = sorted({f.split('_DCE_ph01')[0] for f in os.listdir(RAW)
                    if '_DCE_ph01' in f})
    if args.limit:
        names = names[:args.limit]
    print(f'[INFO] case {len(names)}, source {len(SOURCES)}')

    fp = os.path.join(HAB, 'k_per_case.csv')
    rows, done = [], set()
    if os.path.exists(fp):
        d0 = pd.read_csv(fp)
        rows = d0.to_dict('records')
        done = set(zip(d0['case_id'], d0['source']))
        print(f'[RESUME] {len(rows)} ')

    rng = np.random.default_rng(20261117)
    t0 = time.time()
    for i, n in enumerate(names, 1):
        for s in SOURCES:
            if (n, s) in done:
                continue
            ip, rp = img_path(n, s), roi_path(n, s)
            if not (os.path.exists(ip) and os.path.exists(rp)):
                continue
            try:
                a = np.asarray(nib.load(ip).dataobj, dtype=np.float32)
                m = np.asarray(nib.load(rp).dataobj) > 0.5
                v = a[m]
                v = v[np.isfinite(v)]
                if v.size < 200:
                    continue
                lo, hi = np.percentile(v, [1, 99])
                z = np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1)
                k, ari, sil, flag, alt = case_source_k(z, rng)
                rows.append(dict(case_id=n, source=s, K=k, ari_med=round(ari, 4),
                                 silhouette=round(sil, 4), flag=flag, alt_K=alt))
            except Exception as e:
                rows.append(dict(case_id=n, source=s, K='', ari_med='', silhouette='',
                                 flag=f'error:{type(e).__name__}', alt_K=''))
        if i % 5 == 0 or i == len(names):
            el = time.time() - t0
            print(f' {i}/{len(names)} {el:.0f}s {el / i * (len(names) - i):.0f}s',
                  flush=True)
            pd.DataFrame(rows).to_csv(fp, index=False, encoding='utf-8-sig')

    d = pd.DataFrame(rows)
    d.to_csv(fp, index=False, encoding='utf-8-sig')
    ok = d[d['K'] != '']
    print(f'\n-> {fp} ({len(ok)})')
    print('\nsource K:')
    print(pd.crosstab(ok['source'], ok['K']).to_string())
    print('\nflag:', ok['flag'].value_counts().to_dict())
    print(f'ARI: {pd.to_numeric(ok["ari_med"], errors="coerce").median():.3f}')

if __name__ == '__main__':
    main()
