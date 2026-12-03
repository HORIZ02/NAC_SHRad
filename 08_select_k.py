# -*- coding: utf-8 -*-
#!/usr/bin/env python3
import os
import numpy as np
import pandas as pd

ROOT = os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HAB = os.path.join(ROOT, 'data', 'habitat')

SRC_ORDER = ['DCE01', 'DCE02', 'DCE03', 'DCE04', 'DCE05', 'DCE06',
             'T1', 'T2FS', 'T2NOFS', 'DWIB0', 'DWIHB', 'ADC']

def main():
    fp = os.path.join(HAB, 'multi_k_selection.csv')
    d = pd.read_csv(fp)
    need = d.groupby(['case_id', 'source'])['K'].size()
    full = set(need[need == d['K'].nunique()].index)
    d = d[[t in full for t in zip(d['case_id'], d['source'])]]
    if d.empty:
        raise SystemExit('no complete case-source combinations')

    rows = []
    for src in SRC_ORDER:
        s = d[d['source'] == src]
        if s.empty:
            rows.append(dict(source=src, K='', silhouette_median='', SE='', n_cases=0, criterion='none'))
            continue
        g = s.groupby('K')['silhouette']
        med = g.median()
        n = g.size()
        sd = g.std(ddof=1)
        se = sd / np.sqrt(n)
        k_best = int(med.idxmax())
        thr = med.max() - se.loc[k_best]
        cand = [int(k) for k in med.index if med[k] >= thr]
        k_sel = min(cand)
        note = f'1-SE: {k_sel} ({thr:.4f})'
        if med.loc[k_sel] < 0.10:
            note += '; silhouette <0.10, = K=2'
            k_sel = 2
        rows.append(dict(source=src, K=k_sel,
                         silhouette_median=round(float(med.loc[k_sel]), 4),
                         SE=round(float(se.loc[k_sel]), 4),
                         n_cases=int(n.loc[k_sel]), criterion=note,
                         Kdistribution='/'.join(f'K{k}:{n.loc[k]}' for k in sorted(med.index)),
                         median_sequence='/'.join(f'{k}:{med[k]:.3f}' for k in sorted(med.index))))

    out = pd.DataFrame(rows)
    fp_out = os.path.join(HAB, 'k_selection_final.csv')
    out.to_csv(fp_out, index=False, encoding='utf-8-sig')
    print(out[['source', 'K', 'silhouette', 'cases', '']].to_string(index=False))
    print(f'\n-> {fp_out}')

    pass
    tot = 0
    for _, r in out.iterrows():
        if r['K'] == '' or pd.isna(r['K']):
            continue
        k = int(r['K'])
        tot += 12 * k + 3 * k * (k - 1) // 2
    print(f'feature (Σ 12K+3C(K,2))= {tot}')

    md = ['# K (source)\n',
          '| source | K | silhouette | SE | cases | K | |',
          '|---|---|---|---|---|---|---|']
    for _, r in out.iterrows():
        md.append(f"| {r['source']} | {r['K']} | {r['silhouette']} | {r['SE']} | {r['cases']} | "
                  f"{r['']} | {r['']} |")
    md.append(f'\nn_features= Σ[11·K + 3·C(K,2)] = **{tot}** (12 source K)\n')
    md.append(': CH and 20 ARI = (scripts/6b_k_stability.py), '
              ' and K; ARI<0.75, source K feature. ')
    open(os.path.join(ROOT, 'reports', 'K.md'), 'w', encoding='utf-8').write('\n'.join(md))
    print('-> reports/K.md')

if __name__ == '__main__':
    main()
