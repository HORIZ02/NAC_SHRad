# -*- coding: utf-8 -*-
import os, sys, struct
import numpy as np
import pydicom
import nibabel as nib

BASE = os.path.join(os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'raw_dicom')
OUT = os.path.join(os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'nifti/raw')
os.makedirs(OUT, exist_ok=True)

PIXTAG = bytes([0xE0, 0x7F, 0x10, 0x00]) # (7FE0,0010) little-endian

def _pixel_fallback(fp, d):
    b = open(fp, "rb").read()
    rows, cols = int(d.Rows), int(d.Columns)
    bits = int(getattr(d, "BitsAllocated", 16) or 16)
    need = rows * cols * (bits // 8)
    i = b.find(PIXTAG)
    while i != -1:
        try:
            ln = struct.unpack("<I", b[i + 8:i + 12])[0]
        except Exception:
            ln = 0
        if ln >= need:
            data = b[i + 12:i + 12 + need]
            if len(data) == need:
                dt = np.uint16 if bits == 16 else np.uint8
                return np.frombuffer(data, dtype=dt).reshape(rows, cols).astype(np.float32)
        i = b.find(PIXTAG, i + 1)
    raise ValueError("not found: " + os.path.basename(fp))

def read_slice(fp):
    d = pydicom.dcmread(fp, force=True)
    try:
        arr = d.pixel_array.astype(np.float32)
    except Exception:
        arr = _pixel_fallback(fp, d)
    slope = float(getattr(d, "RescaleSlope", 1) or 1)
    inter = float(getattr(d, "RescaleIntercept", 0) or 0)
    return d, arr * slope + inter

def build_volume(files, out_path):
    slices = []
    for fp in files:
        try:
            d, arr = read_slice(fp)
        except Exception:
            continue
        iop = [float(x) for x in d.ImageOrientationPatient]
        ipp = np.array([float(x) for x in d.ImagePositionPatient])
        r, c = np.array(iop[:3]), np.array(iop[3:])
        n = np.cross(r, c)
        slices.append((float(ipp @ n), arr, d, ipp, r, c, n))
    if len(slices) < 2:
        return None
    slices.sort(key=lambda x: x[0])
    pass
    diffs = np.diff([s[0] for s in slices])
    diffs = diffs[diffs > 1e-6]
    step = float(np.median(diffs)) if diffs.size else 1.0
    tol = max(1e-3, 0.25 * step)
    uniq = []
    for s in slices:
        if uniq and abs(s[0] - uniq[-1][0]) <= tol:
            continue
        uniq.append(s)
    shape = uniq[0][1].shape
    uniq = [u for u in uniq if u[1].shape == shape]
    if len(uniq) < 2:
        return None
    vol = np.stack([u[1] for u in uniq], axis=-1)
    d0, ipp0, r, c, n = uniq[0][2], uniq[0][3], uniq[0][4], uniq[0][5], uniq[0][6]
    ps = [float(x) for x in d0.PixelSpacing]
    dz = float(np.median(np.diff([u[0] for u in uniq]))) if len(uniq) > 1 else 1.0
    if not (0 < dz < 20):
        dz = float(getattr(d0, "SliceThickness", 1.0) or 1.0)
    pass
    lps2ras = np.array([-1.0, -1.0, 1.0])
    r = r * lps2ras
    c = c * lps2ras
    n = n * lps2ras
    ipp0 = ipp0 * lps2ras
    aff = np.eye(4)
    pass
    aff[:3, 0] = c * ps[0]
    aff[:3, 1] = r * ps[1]
    aff[:3, 2] = n * dz
    aff[:3, 3] = ipp0
    pass
    vol = np.transpose(vol, (1, 0, 2))
    aff[:, [0, 1]] = aff[:, [1, 0]]
    nib.save(nib.Nifti1Image(vol, aff), out_path)
    return {"path": out_path, "shape": vol.shape, "spacing": (ps[0], ps[1], round(dz, 3))}

def list_series(cat_dir):
    out = {}
    if not os.path.isdir(cat_dir):
        return out
    for ser in sorted(os.listdir(cat_dir)):
        sp = os.path.join(cat_dir, ser)
        if not os.path.isdir(sp):
            continue
        info = {"dir": sp, "subs": {}, "files": []}
        for sub in sorted(os.listdir(sp)):
            sd = os.path.join(sp, sub)
            if os.path.isdir(sd):
                info["subs"][sub] = [os.path.join(sd, f) for f in sorted(os.listdir(sd))]
            else:
                info["files"].append(os.path.join(sp, sub))
        out[ser] = info
    return out

def count_files(p):
    return sum(len(f) for _, _, f in os.walk(p))

def process(pat):
    made = []
    root = os.path.join(BASE, pat)

    # ---- T2WI ----
    t2 = list_series(os.path.join(root, "T2WI"))
    cand = [(count_files(v["dir"]), "TSE" in k.upper(), k, v) for k, v in t2.items()]
    if cand:
        cand.sort(reverse=True)
        _, _, k, v = cand[0]
        files = v["files"] or [f for sub in v["subs"].values() for f in sub]
        r = build_volume(files, os.path.join(OUT, "%s_T2WI.nii.gz" % pat))
        if r:
            r["series"] = k
            made.append(r)

    # ---- DWI ----
    dwi = list_series(os.path.join(root, "DWI"))
    best = None
    for k, v in dwi.items():
        subs = v["subs"]
        if not subs:
            continue
        has0 = any(s.lower().startswith("b0") for s in subs)
        high = [s for s in subs if s.lower().startswith("b") and not s.lower().startswith("b0")
                and "na" not in s.lower()]
        if (has0 and high) or (high and not has0):
            score = (len(subs), sum(len(subs[s]) for s in subs))
            if best is None or score > best[0]:
                best = (score, k, v, high, has0)
    if best:
        _, k, v, high, has0 = best
        if has0:
            r = build_volume(v["subs"]["b0"], os.path.join(OUT, "%s_DWI_b0.nii.gz" % pat))
            if r:
                r["series"] = k + "/b0"
                made.append(r)
        if high:
            hb = sorted(high, key=lambda s: (0 if "1000" in s else 1, s))[0]
            r = build_volume(v["subs"][hb], os.path.join(OUT, "%s_DWI_%s.nii.gz" % (pat, hb)))
            if r:
                r["series"] = k + "/" + hb
                made.append(r)

    # ---- DCE ----
    dce = list_series(os.path.join(root, "DCE"))
    best = None
    pool = [(k, v) for k, v in dce.items() if "vdyn" not in k.lower() and v["subs"]]
    if not pool:
        pool = [(k, v) for k, v in dce.items() if v["subs"]]
    for k, v in pool:
        subs = v["subs"]
        phases = [s for s in subs if s.startswith("phase_")]
        if not phases:
            continue
        score = (len(phases), sum(len(subs[s]) for s in phases))
        if best is None or score > best[0]:
            best = (score, k, v, phases)
    if best:
        _, k, v, phases = best
        for ph in sorted(phases):
            r = build_volume(v["subs"][ph],
                             os.path.join(OUT, "%s_DCE_%s.nii.gz" % (pat, ph.replace("phase_", "ph"))))
            if r:
                r["series"] = k + "/" + ph
                made.append(r)
    return made

if __name__ == "__main__":
    pats = [sys.argv[1]] if len(sys.argv) > 1 else sorted(
        d for d in os.listdir(BASE) if os.path.isdir(os.path.join(BASE, d)))
    for p in pats:
        made = process(p)
        print("== %s wrote %d NIfTI" % (p, len(made)))
        for m in made:
            print(" %-42s %-14s spacing=%s %s" % (os.path.basename(m["path"]), str(m["shape"]),
                                                     tuple(round(x, 2) for x in m["spacing"]), m["series"][:34]))
