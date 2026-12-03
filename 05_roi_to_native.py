# -*- coding: utf-8 -*-
import os, sys, csv, tempfile, shutil
import numpy as np
import nibabel as nib
import SimpleITK as sitk

RAW = os.path.join(os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'nifti/raw')
REG = os.path.join(os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'nifti/reg')
ROI = os.path.join(os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'nifti/roi')
LOG = os.path.join(ROI, "ROI.csv")

def nib_to_sitk(path, as_mask=False):
    img = nib.load(path)
    data = np.transpose(img.get_fdata(dtype=np.float32), (2, 1, 0))
    if as_mask:
        data = (data > 0.5).astype(np.uint8)
    aff = img.affine
    r = aff[:3,:3]
    sp = np.linalg.norm(r, axis=0)
    im = sitk.GetImageFromArray(data)
    im.SetSpacing(tuple(float(x) for x in sp))
    im.SetOrigin(tuple(float(x) for x in aff[:3, 3]))
    im.SetDirection(tuple(float(x) for x in (r / sp).flatten()))
    return im, aff

def run(pat):
    roi_path = os.path.join(ROI, "%s_ROI_DCE.nii.gz" % pat)
    if not os.path.exists(roi_path):
        return None
    roi, _ = nib_to_sitk(roi_path, as_mask=True)
    if int(sitk.GetArrayFromImage(roi).sum()) == 0:
        return None
    out = []
    for tag in ("T1WI", "T2WI"):
        nat = os.path.join(RAW, "%s_%s.nii.gz" % (pat, tag))
        tfm = os.path.join(REG, "%s_%s.tfm" % (pat, tag))
        if not (os.path.exists(nat) and os.path.exists(tfm)):
            continue
        ref, ref_aff = nib_to_sitk(nat)
        tmp = os.path.join(tempfile.gettempdir(), "rd_%s.tfm" % os.getpid())
        shutil.copyfile(tfm, tmp)
        tx = sitk.ReadTransform(tmp)
        os.remove(tmp)
        res = sitk.Resample(roi, ref, tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        arr = np.transpose(sitk.GetArrayFromImage(res), (2, 1, 0)).astype(np.uint8)
        dst = os.path.join(ROI, "%s_ROI_%s_native.nii.gz" % (pat, tag))
        nib.save(nib.Nifti1Image(arr, ref_aff), dst)
        sp = nib.load(nat).header.get_zooms()[:3]
        v_native = arr.sum() * float(np.prod(sp)) / 1000.0
        out.append((tag, int(arr.sum()), round(v_native, 2), dst))
    return out

if __name__ == "__main__":
    pats = [a for a in sys.argv[1:] if not a.startswith("--")] or \
           sorted({f.split("_")[0] for f in os.listdir(RAW) if f.endswith("_DCE_ph01.nii.gz")})
    rows = []
    for p in pats:
        r = run(p)
        if not r:
            continue
        for tag, n, v, dst in r:
            print("%-5s %-4s ROI %6d volume %.2f cm³" % (p, tag, n, v))
            rows.append([p, tag, n, v, dst])
    if rows:
        new = not os.path.exists(LOG)
        with open(LOG, "a", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["case_id", "modality", "voxel_count", "volume_cm3", "output"])
            w.writerows(rows)
    print("\ndone %d " % len(rows))
