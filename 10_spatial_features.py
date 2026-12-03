# -*- coding: utf-8 -*-
import os, sys, csv, itertools, warnings
import numpy as np
import nibabel as nib
from scipy import ndimage
from skimage import measure
from skimage.measure import euler_number

warnings.filterwarnings("ignore")

HAB = os.path.join(os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data/habitat')
OUT = os.path.join(os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data/features')
os.makedirs(OUT, exist_ok=True)
STRUCT26 = np.ones((3, 3, 3), dtype=bool)
LABELS = {2: ["L", "H"],
          3: ["L", "M", "H"],
          4: ["L", "ML", "MH", "H"],
          5: ["L", "ML", "M", "MH", "H"]}

def surface_area(mask, spacing):
    if not mask.any():
        return 0.0
    try:
        pad = np.pad(mask.astype(np.float32), 1)
        v, f, _, _ = measure.marching_cubes(pad, level=0.5, spacing=spacing)
        return float(measure.mesh_surface_area(v, f))
    except Exception:
        return np.nan

def fractal_dim(mask):
    pass
    if not mask.any():
        return np.nan
    c = np.argwhere(mask)
    mn, mx = c.min(0), c.max(0) + 1
    crop = mask[mn[0]:mx[0], mn[1]:mx[1], mn[2]:mx[2]]
    counts, sizes = [], []
    for box in (2, 4, 8, 16):
        if any(s < box for s in crop.shape):
            continue
        d = [crop.shape[i] // box * box for i in range(3)]
        if min(d) == 0:
            continue
        sub = crop[:d[0],:d[1],:d[2]]
        counts.append(sub.reshape(d[0] // box, box, d[1] // box, box, d[2] // box, box)
                      .max(axis=(1, 3, 5)).sum())
        sizes.append(box)
    if len(counts) < 2:
        return np.nan
    return float(np.polyfit(np.log(1.0 / np.array(sizes, float)),
                            np.log(np.array(counts, float)), 1)[0])

FEATS = ["n_voxels", "vol_frac", "n_components", "largest_frac", "euler", "surface",
         "sphericity", "fractal_dim", "centroid_dist", "radial_mean", "radial_sd",
         "edge_dist_mean"]

def process_case(p, mod, k):
    fp = os.path.join(HAB, "%s_%s_k%d_habitat.nii.gz" % (p, mod, k))
    if not os.path.exists(fp):
        return None
    img = nib.load(fp)
    lab = np.asarray(img.dataobj).astype(np.int16)
    spacing = tuple(float(s) for s in img.header.get_zooms()[:3])
    tumor = lab > 0
    nv_t = int(tumor.sum())
    if nv_t < 50:
        return None

    cs = np.argwhere(tumor)
    mn = np.clip(cs.min(0) - 2, 0, None).astype(int)
    mx = (cs.max(0) + 3).astype(int)
    sl = tuple(slice(int(mn[i]), int(mx[i])) for i in range(3))
    lab = lab[sl]
    Tc = lab > 0
    vox_vol = spacing[0] * spacing[1] * spacing[2]
    R_eq = (3 * nv_t * vox_vol / (4 * np.pi)) ** (1 / 3)
    tcent = (np.argwhere(Tc) * np.array(spacing)).mean(axis=0)

    boundary = Tc & ~ndimage.binary_erosion(Tc, structure=STRUCT26)
    dmap = ndimage.distance_transform_edt(~boundary, sampling=spacing) if boundary.any() else None

    labs = LABELS[k]
    rec = {"patient": p, "modality": mod.upper(), "k": k, "n_voxels_tumor": nv_t,
           "tumor_volume_cm3": round(nv_t * vox_vol / 1000.0, 3)}
    masks, surf = {}, {}
    for i, L in enumerate(labs, start=1):
        m = lab == i
        masks[L] = m
        nv = int(m.sum())
        pref = "h_%s_" % L
        if nv == 0:
            for f in FEATS:
                rec[pref + f] = 0 if f in ("n_voxels", "n_components", "euler") else np.nan
            surf[L] = 0.0
            continue
        cc, ncomp = ndimage.label(m, structure=STRUCT26)
        sizes = ndimage.sum(m, cc, range(1, ncomp + 1))
        sa = surface_area(m, spacing)
        surf[L] = sa if sa == sa else 0.0
        Rh = (3 * nv * vox_vol / (4 * np.pi)) ** (1 / 3)
        coords_mm = np.argwhere(m) * np.array(spacing)
        d = np.linalg.norm(coords_mm - tcent, axis=1)
        rec[pref + "n_voxels"] = nv
        rec[pref + "vol_frac"] = round(nv / float(nv_t), 4)
        rec[pref + "n_components"] = int(ncomp)
        rec[pref + "largest_frac"] = round(float(sizes.max()) / nv, 4)
        rec[pref + "euler"] = float(euler_number(m, connectivity=3))
        rec[pref + "surface"] = round(sa, 3) if sa == sa else np.nan
        rec[pref + "sphericity"] = round((4 * np.pi * Rh ** 2) / sa, 4) if (sa and sa > 0) else np.nan
        fd = fractal_dim(m)
        rec[pref + "fractal_dim"] = round(fd, 4) if fd == fd else np.nan
        rec[pref + "centroid_dist"] = round(float(np.linalg.norm(coords_mm.mean(0) - tcent) / R_eq), 4)
        rec[pref + "radial_mean"] = round(float(d.mean() / R_eq), 4)
        rec[pref + "radial_sd"] = round(float(d.std(ddof=1) / R_eq), 4) if d.size > 1 else np.nan
        rec[pref + "edge_dist_mean"] = round(float(dmap[m].mean()), 4) if dmap is not None else np.nan

    sp2 = sorted(spacing)
    for A, B in itertools.combinations(labs, 2):
        Ad = ndimage.binary_dilation(masks[A], structure=STRUCT26)
        iface = int(np.sum(Ad & masks[B])) * sp2[0] * sp2[1]
        avg_s = (surf.get(A, 0) + surf.get(B, 0)) / 2
        pref = "p_%s_%s_" % (A, B)
        rec[pref + "interface"] = round(iface, 3)
        rec[pref + "interface_norm"] = round(iface / avg_s, 4) if avg_s > 0 else np.nan
        if masks[A].any() and masks[B].any():
            ca = (np.argwhere(masks[A]) * np.array(spacing)).mean(0)
            cb = (np.argwhere(masks[B]) * np.array(spacing)).mean(0)
            rec[pref + "centroid_dist"] = round(float(np.linalg.norm(ca - cb) / R_eq), 4)
        else:
            rec[pref + "centroid_dist"] = np.nan
    return rec

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--all" in sys.argv:
        ks = [2, 3, 4, 5]
        mods = ["dce", "dwi", "adc", "t1", "t2"]
    else:
        ks = [int(args[0])] if args and args[0].isdigit() else [3]
        mods = [a.lower() for a in args if not a.isdigit()] or ["dce"]
    pats = sorted({f.split("_")[0] for f in os.listdir(HAB) if f.endswith("_habitat.nii.gz")})
    print(" %d cases; K=%s; modality=%s" % (len(pats), ks, mods))
    for k in ks:
        for mod in mods:
            out = os.path.join(OUT, "spatial_k%d_%s.csv" % (k, mod))
            rows, done = [], set()
            if os.path.exists(out):
                with open(out, encoding="utf-8-sig") as f:
                    rows = list(csv.DictReader(f))
                done = {r["patient"] for r in rows}
            cols = None
            for p in pats:
                if p in done:
                    continue
                try:
                    r = process_case(p, mod.upper(), k)
                except Exception as e:
                    print(" [%s/%s] failed: %s" % (p, mod, e))
                    continue
                if r is None:
                    continue
                if cols is None:
                    cols = list(r.keys())
                rows.append({c: r.get(c, "") for c in cols})
                with open(out, "w", newline="", encoding="utf-8-sig") as f:
                    w = csv.DictWriter(f, fieldnames=cols)
                    w.writeheader(); w.writerows(rows)
            print(" K=%d %-3s done %d -> %s" % (k, mod, len(rows), os.path.basename(out)), flush=True)

if __name__ == "__main__":
    main()
