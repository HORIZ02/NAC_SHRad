# -*- coding: utf-8 -*-
#!/usr/bin/env python3
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import nibabel as nib
from scipy import ndimage
from skimage import measure

warnings.filterwarnings('ignore')

ROOT = os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, 'nifti', 'raw')
ROI = os.path.join(ROOT, 'nifti', 'roi')
HAB = os.path.join(ROOT, 'data', 'habitat')
OUTD = os.path.join(ROOT, 'data', 'features')
os.makedirs(OUTD, exist_ok=True)

SOURCES = ['DCE01', 'DCE02', 'DCE03', 'DCE04', 'DCE05', 'DCE06',
           'T1', 'T2FS', 'T2NOFS', 'DWIB0', 'DWIHB', 'ADC']

pass
SUFFIX = {'T1': 'T1WI', 'T2FS': 'T2FS', 'T2NOFS': 'T2NoFS',
          'DWIB0': 'DWI_b0', 'ADC': 'ADC'}
ROI_SUFFIX = {'T1': 'T1WI', 'T2FS': 'T2FS', 'T2NOFS': 'T2NoFS',
              'DWIB0': 'DWI_b0', 'ADC': 'ADC'}

STRUCT26 = np.ones((3, 3, 3), dtype=bool)
TOP_Q = 2.0 / 3.0
GRID = 19
EPS = 1e-8

def img_path(name, src):
    if src.startswith('DCE'):
        ph = 'ph' + src[-2:]
        return os.path.join(RAW, f'{name}_DCE_{ph}.nii.gz')
    if src == 'DWIHB':
        for b in ('b1000', 'b800'):
            p = os.path.join(RAW, f'{name}_DWI_{b}.nii.gz')
            if os.path.exists(p):
                return p
        return os.path.join(RAW, f'{name}_DWI_b1000.nii.gz')
    return os.path.join(RAW, f'{name}_{SUFFIX[src]}.nii.gz')

def roi_path(name, src):
    if src.startswith('DCE'):
        ph = 'ph' + src[-2:]
        return os.path.join(ROI, f'{name}_ROI_DCE_{ph}.nii.gz')
    if src == 'DWIHB':
        return os.path.join(ROI, f'{name}_ROI_DWI_highb.nii.gz')
    return os.path.join(ROI, f'{name}_ROI_{ROI_SUFFIX[src]}.nii.gz')

def hab_path(name, src, k):
    return os.path.join(HAB, f'{name}_{src}_k{k}_habitat.nii.gz')

def surface_area(mask, spacing):
    pass
    if mask.sum() < 4:
        return 0.0
    pad = np.pad(mask.astype(np.float32), 1)
    try:
        v, f, _, _ = measure.marching_cubes(pad, level=0.5, spacing=spacing)
        return float(measure.mesh_surface_area(v, f))
    except Exception:
        return float(face_area(mask, spacing))

def face_area(mask, spacing):
    pass
    a = mask
    s1, s2, s3 = spacing
    n = 0.0
    n += np.sum(a[1:,:,:] ^ a[:-1,:,:]) * s2 * s3
    n += np.sum(a[:, 1:,:] ^ a[:,:-1,:]) * s1 * s3
    n += np.sum(a[:,:, 1:] ^ a[:,:,:-1]) * s1 * s2
    return n

def interface_area(mi, mj, spacing):
    pass
    di = ndimage.binary_dilation(mi, structure=STRUCT26)
    inter = di & mj
    n = int(inter.sum())
    if n == 0:
        return 0.0
    s = np.sort(np.asarray(spacing, dtype=float))
    return float(n * s[0] * s[1])

def js(p, q):
    p = np.asarray(p, float) + EPS
    q = np.asarray(q, float) + EPS
    p /= p.sum()
    q /= q.sum()
    m = 0.5 * (p + q)

    def kl(a, b):
        return float(np.sum(a * np.log(a / b)))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)

def occupancy_curve2(ranges, weights):
    t = (np.arange(1, GRID + 1)) / (GRID + 1.0)
    f = np.zeros_like(t)
    for (a, b), p in zip(ranges, weights):
        width = max(b - a, 1e-6)
        inside = (t >= a) & (t < b)
        f[inside] += p / width
    if f.sum() <= 0:
        f[:] = 1.0 / len(t)
    return f / f.sum()

def process_case(name, k_of):
    pass
    per = []
    curves, I_list, ftop = {}, {}, {}

    for src in SOURCES:
        k = k_of(name, src)
        if k is None:
            per.append(dict(case_id=name, source=src, status='noneK'))
            continue
        ip, rp, hp = img_path(name, src), roi_path(name, src), hab_path(name, src, k)
        if not (os.path.exists(ip) and os.path.exists(rp) and os.path.exists(hp)):
            per.append(dict(case_id=name, source=src, status='missing', K=k))
            continue
        try:
            im = nib.load(ip)
            arr = np.asarray(im.dataobj, dtype=np.float32)
            ro = nib.load(rp)
            m = np.asarray(ro.dataobj) > 0.5
            hb = nib.load(hp)
            lab = np.asarray(hb.dataobj).astype(np.int16)

            if m.shape != arr.shape or lab.shape != arr.shape:
                per.append(dict(case_id=name, source=src, status='mismatch', K=k))
                continue

            spacing = tuple(float(z) for z in im.header.get_zooms()[:3])
            voxvol = float(np.prod(spacing))

            if not m.any():
                per.append(dict(case_id=name, source=src, status='ROI = ', K=k))
                continue

            vals = arr[m]
            lo, hi = np.percentile(vals, [1, 99])
            rng = max(hi - lo, 1e-6)
            zn_all = np.zeros_like(arr, dtype=np.float32)
            zn_all[m] = np.clip((vals - lo) / rng, 0, 1)

            V = int(m.sum())
            R_eq = (3.0 * V * voxvol / (4 * np.pi)) ** (1.0 / 3.0)

            labs = [l for l in np.unique(lab[m]) if l > 0]
            if len(labs) < 2:
                I_s = 0.0
            else:
                masks, areas, counts = {}, {}, {}
                for l in labs:
                    mm_ = (lab == l) & m
                    masks[l] = mm_
                    counts[l] = int(mm_.sum())
                    areas[l] = max(surface_area(mm_, spacing), EPS)
                norms = []
                for ii in range(len(labs)):
                    for jj in range(ii + 1, len(labs)):
                        A_, B_ = labs[ii], labs[jj]
                        iface = interface_area(masks[A_], masks[B_], spacing)
                        norms.append(iface / ((areas[A_] + areas[B_]) / 2.0))
                I_s = float(np.mean(norms)) if norms else 0.0

            pass
            ranges, weights = [], []
            for l in labs:
                zs = zn_all[lab == l]
                if zs.size < 5:
                    continue
                a, b = np.percentile(zs, [1, 99])
                ranges.append((float(a), float(b)))
                weights.append(counts[l] / V)
            curves[src] = occupancy_curve2(ranges, weights) if ranges else None
            I_list[src] = I_s

            ftop[src] = float((zn_all[m] >= TOP_Q).mean())

            per.append(dict(case_id=name, source=src, status='OK', K=k, n_voxels=V,
                            voxel_volume_mm3=round(voxvol, 4), I_s=round(I_s, 6),
                            f_top=round(ftop[src], 6), R_eq_mm=round(R_eq, 3),
                            nhabitat=len(labs)))
        except Exception as e:
            per.append(dict(case_id=name, source=src, status=f':{type(e).__name__}', K=k))

    if not I_list:
        return per, None

    SHS = float(np.median(list(I_list.values())))

    ok = [s for s in curves if curves[s] is not None]
    if len(ok) >= 2:
        ds = [js(curves[ok[i]], curves[ok[j]])
              for i in range(len(ok)) for j in range(i + 1, len(ok))]
        HCC = float(1.0 - np.mean(ds))
    else:
        HCC = np.nan

    ehe = np.nan
    if 'DCE02' in ftop and 'DCE06' in ftop:
        ehe = float(ftop['DCE06'] - ftop['DCE02'])

    pass
    dc, rr = np.nan, np.nan
    try:
        cen, vol = {}, {}
        for ph in ('DCE02', 'DCE06'):
            ip = img_path(name, ph)
            im = nib.load(ip)
            arr = np.asarray(im.dataobj, dtype=np.float32)
            m = np.asarray(nib.load(roi_path(name, ph)).dataobj) > 0.5
            sp = np.array(im.header.get_zooms()[:3], float)
            lo, hi = np.percentile(arr[m], [1, 99])
            zn = np.clip((arr[m] - lo) / max(hi - lo, 1e-6), 0, 1)
            top = zn >= TOP_Q
            idx = np.argwhere(m)[top]
            vol[ph] = float(top.mean())
            cen[ph] = (idx * sp).mean(0) if len(idx) else None
        V = int(m.sum())
        R_eq = (3.0 * V * float(np.prod(sp)) / (4 * np.pi)) ** (1.0 / 3.0)
        if cen['DCE02'] is not None and cen['DCE06'] is not None:
            dc = float(np.linalg.norm(cen['DCE06'] - cen['DCE02']) / R_eq)
        if vol['DCE02'] > 1e-6:
            rr = float(vol['DCE06'] / vol['DCE02'])
    except Exception:
        pass

    summ = dict(case_id=name, SHS=round(SHS, 6), HCC=round(HCC, 6) if HCC == HCC else '',
                EHE=round(ehe, 6) if ehe == ehe else '',
                d_c=round(dc, 6) if dc == dc else '',
                r_top=round(rr, 6) if rr == rr else '',
                nsource_ok=len(I_list))
    for s in SOURCES:
        summ[f'I_{s}'] = round(I_list[s], 6) if s in I_list else ''
        summ[f'K_{s}'] = k_of(name, s) or ''
    return per, summ

def load_kmap(args):
    if args.kset and os.path.exists(args.kset):
        d = pd.read_csv(args.kset)
        if 'case_id' in d.columns:
            ks = {(str(r['case_id']), str(r['source']).upper()): int(r['K'])
                  for _, r in d.iterrows() if pd.notna(r['K'])}
            kc = pd.Series([v for (_, _), v in ks.items()]).value_counts().to_dict()
            print(f'[K] cases K {args.kset}: {len(ks)} case-source, K {kc}')
            return (lambda n, s: ks.get((str(n), str(s).upper()))), 'percase'
        k = {str(r['source']).upper(): int(r['K']) for _, r in d.iterrows()}
        print(f'[K] K {args.kset}: ' + ', '.join(f'{a}={b}' for a, b in k.items()))
        return (lambda n, s: k.get(str(s).upper())), 'kset'
    f = os.path.join(HAB, 'multi_k_selection.csv')
    d = pd.read_csv(f)
    g = d.groupby(['case_id', 'source'])['K'].size()
    full = set(g[g == d['K'].nunique()].index)
    d = d[[t in full for t in zip(d['case_id'], d['source'])]]
    best = d.loc[d.groupby(['case_id', 'source'])['silhouette'].idxmax()]
    k = best.groupby('source')['K'].median().astype(int).to_dict()
    print('[K] none K, silhouette casemedian (): '
          + ', '.join(f'{a}={b}' for a, b in sorted(k.items())))
    return (lambda n, s: k.get(str(s).upper())), 'provisional'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kset', default=os.path.join(HAB, 'k_selection_final.csv'))
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--tag', default='', help='output, _percase')
    args = ap.parse_args()

    k_of, ksrc = load_kmap(args)

    names = sorted({f.split('_T2FS')[0] for f in os.listdir(RAW) if f.endswith('_T2FS.nii.gz')})
    if args.limit:
        names = names[:args.limit]
    print(f'[INFO] case {len(names)}')

    tag = args.tag if args.tag else ''
    fp_main = os.path.join(OUTD, f'image_level_metrics{tag}.csv')
    fp_src = os.path.join(OUTD, f'image_level_per_source{tag}.csv')
    done = set()
    if args.resume and os.path.exists(fp_main):
        done = set(pd.read_csv(fp_main)['case_id'].tolist())
        print(f'[RESUME] done {len(done)} cases')

    t0 = time.time()
    first = not os.path.exists(fp_main) or not args.resume
    for i, name in enumerate(names, 1):
        if name in done:
            continue
        per, summ = process_case(name, k_of)
        if per:
            pd.DataFrame(per).to_csv(fp_src, mode='a', header=first,
                                     index=False, encoding='utf-8-sig')
        if summ:
            pd.DataFrame([summ]).to_csv(fp_main, mode='a', header=first,
                                        index=False, encoding='utf-8-sig')
        first = False
        if True:
            el = time.time() - t0
            print(f' {i}/{len(names)} {el:.0f}s {el / max(i, 1) * (len(names) - i):.0f}s',
                  flush=True)

    print(f'\n-> {fp_main}')
    print(f'-> {fp_src}')
    if os.path.exists(fp_main):
        d = pd.read_csv(fp_main)
        print(f'done {len(d)} cases | SHS {d.SHS.median():.4f} | '
              f'HCC {d.HCC.median():.4f} | EHE {d.EHE.median():.4f}')
        print(f'K source: {ksrc}')

if __name__ == '__main__':
    main()
