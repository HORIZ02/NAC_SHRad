# -*- coding: utf-8 -*-
import os, sys, csv
import numpy as np
import nibabel as nib
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

RAW = os.path.join(os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'nifti/raw')
ROI = os.path.join(os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'nifti/roi')
OUT = os.path.join(os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data/habitat')
os.makedirs(OUT, exist_ok=True)

LABELS = {2: ["L", "H"], 3: ["L", "M", "H"],
          4: ["L", "ML", "MH", "H"], 5: ["L", "ML", "M", "MH", "H"]}

MODALITY = "DCE"
KS = [2, 3, 4, 5]
if "--modality" in sys.argv:
    MODALITY = sys.argv[sys.argv.index("--modality") + 1].upper()
if "--ks" in sys.argv:
    KS = [int(x) for x in sys.argv[sys.argv.index("--ks") + 1].split(",")]
PATS = [a for a in sys.argv[1:] if not a.startswith("--")]

def dce_phases(p):
    fs = []
    for i in range(1, 10):
        f = os.path.join(RAW, "%s_DCE_ph%02d.nii.gz" % (p, i))
        if os.path.exists(f):
            fs.append(f)
    return fs

def roi_path(p):
    if MODALITY in ("DCE",):
        return os.path.join(ROI, "%s_ROI_DCE.nii.gz" % p)
    if MODALITY in ("DWI",):
        f = os.path.join(ROI, "%s_ROI_DWI_highb.nii.gz" % p)
        return f if os.path.exists(f) else os.path.join(ROI, "%s_ROI_DWI_b0.nii.gz" % p)
    if MODALITY == "ADC":
        return os.path.join(ROI, "%s_ROI_ADC.nii.gz" % p)
    if MODALITY == "T2NOFS":
        return os.path.join(ROI, "%s_ROI_T2NoFS.nii.gz" % p)
    if MODALITY == "T2FS":
        return os.path.join(ROI, "%s_ROI_T2FS.nii.gz" % p)
    if MODALITY == "T1":
        f = os.path.join(ROI, "%s_ROI_T1WI.nii.gz" % p)
        return f if os.path.exists(f) else None
    return None

def image_path(p, mask):
    pass
    if MODALITY == "DCE":
        best, bestv = None, -np.inf
        for f in dce_phases(p):
            a = np.asarray(nib.load(f).dataobj, dtype=np.float32)
            if a.shape != mask.shape:
                continue
            v = float(a[mask].mean())
            if v > bestv:
                best, bestv = f, v
        return best
    if MODALITY == "DWI":
        for b in ("b1000", "b800", "b0"):
            f = os.path.join(RAW, "%s_DWI_%s.nii.gz" % (p, b))
            if os.path.exists(f):
                return f
        return None
    if MODALITY == "ADC":
        f = os.path.join(RAW, "%s_ADC.nii.gz" % p)
        return f if os.path.exists(f) else None
    if MODALITY == "T1":
        f = os.path.join(RAW, "%s_T1WI.nii.gz" % p)
        return f if os.path.exists(f) else None
    if MODALITY == "T2NOFS":
        f = os.path.join(RAW, "%s_T2NoFS.nii.gz" % p)
        return f if os.path.exists(f) else None
    if MODALITY == "T2FS":
        f = os.path.join(RAW, "%s_T2FS.nii.gz" % p)
        return f if os.path.exists(f) else None
    return None

def pick_dce(p):
    pass
    best, bestv = (None, None), -np.inf
    for f in dce_phases(p):
        tag = os.path.basename(f).replace(".nii.gz", "").split("_DCE_")[-1]
        r = os.path.join(ROI, "%s_ROI_DCE_%s.nii.gz" % (p, tag))
        if not os.path.exists(r):
            continue
        m = np.asarray(nib.load(r).dataobj) > 0
        if m.sum() < 50:
            continue
        a = np.asarray(nib.load(f).dataobj, dtype=np.float32)
        if a.shape != m.shape:
            continue
        v = float(a[m].mean())
        if v > bestv:
            best, bestv = (f, r), v
    return best

def cluster_one(p, k):
    if MODALITY == "DCE":
        ip, rp = pick_dce(p)
        if not rp or not os.path.exists(rp):
            return None
    else:
        rp = roi_path(p)
        if not rp or not os.path.exists(rp):
            return None
        m = np.asarray(nib.load(rp).dataobj) > 0
        if m.sum() < 50:
            return None
        ip = image_path(p, m)
    if not ip:
        return None
    m = np.asarray(nib.load(rp).dataobj) > 0
    if m.sum() < 50:
        return None
    img = nib.load(ip)
    a = img.get_fdata(dtype=np.float32)
    if a.shape != m.shape:
        return None
    v = a[m]
    lo, hi = np.percentile(v, [1, 99])
    if hi <= lo:
        return None
    vn = np.clip((v - lo) / (hi - lo), 0, 1).reshape(-1, 1)
    km = KMeans(n_clusters=k, n_init=20, random_state=20261023).fit(vn)
    raw_lab = km.labels_
    order = np.argsort(km.cluster_centers_.ravel())
    remap = {int(o): i + 1 for i, o in enumerate(order)}
    lab = np.zeros(a.shape, dtype=np.uint8)
    idx = np.nonzero(m)
    lab[idx] = np.array([remap[int(x)] for x in raw_lab], dtype=np.uint8)
    sil = silhouette_score(vn, raw_lab) if len(np.unique(raw_lab)) > 1 else np.nan
    nib.save(nib.Nifti1Image(lab, img.affine, img.header),
             os.path.join(OUT, "%s_%s_k%d_habitat.nii.gz" % (p, MODALITY, k)))
    for i, L in enumerate(LABELS[k], start=1):
        mm = (lab == i).astype(np.uint8)
        nib.save(nib.Nifti1Image(mm, img.affine, img.header),
                 os.path.join(OUT, "%s_%s_k%d_%s.nii.gz" % (p, MODALITY, k, L)))
    sizes = [int((lab == i).sum()) for i in range(1, k + 1)]
    return {"k": k, "sil": sil, "n": int(m.sum()), "img": os.path.basename(ip),
            "centers": [float(km.cluster_centers_.ravel()[i]) for i in order],
            "sizes": sizes}

if __name__ == "__main__":
    if not PATS:
        PATS = sorted({f.split("_")[0] for f in os.listdir(RAW) if f.endswith(".nii.gz")})
    csvp = os.path.join(OUT, "k_selection.csv")
    new = not os.path.exists(csvp)
    rows, done = [], set()
    if not new:
        with open(csvp, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                rows.append([r["case_id"], r["modality"], r["K"], r["ROIvoxel_count"], r["silhouette"],
                             r[""], r["habitat()"], r["habitatvoxel_count"]])
                done.add((r["case_id"], r["modality"], r["K"]))
    for i, p in enumerate(PATS, 1):
        for k in KS:
            if (p, MODALITY, str(k)) in done:
                continue
            try:
                r = cluster_one(p, k)
            except Exception as e:
                print("FAIL %s K=%d %s" % (p, k, e), flush=True)
                continue
            if r is None:
                continue
            rows.append([p, MODALITY, r["k"], r["n"], round(r["sil"], 4), r["img"],
                         ";".join("%.3f" % c for c in r["centers"]),
                         ";".join(str(s) for s in r["sizes"])])
        with open(csvp, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["case_id", "modality", "K", "ROIvoxel_count", "silhouette", "",
                        "habitat()", "habitatvoxel_count"])
            w.writerows(rows)
        if i % 10 == 0:
            print(" %d/%d" % (i, len(PATS)), flush=True)
    print("\ndone: %d " % len(rows))
