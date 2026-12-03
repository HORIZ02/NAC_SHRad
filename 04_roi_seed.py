# -*- coding: utf-8 -*-
import os, sys
import numpy as np
import nibabel as nib
import SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW = os.path.join(os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'nifti/raw')
ROI = os.path.join(os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'nifti/roi')
os.makedirs(ROI, exist_ok=True)
PCT = 98.0
MINMM3 = 300.0
if "--pct" in sys.argv:
    PCT = float(sys.argv[sys.argv.index("--pct") + 1])
if "--minmm3" in sys.argv:
    MINMM3 = float(sys.argv[sys.argv.index("--minmm3") + 1])
pats = [a for a in sys.argv[1:] if not a.startswith("--") and a not in (str(PCT), str(MINMM3))]

def load(p):
    im = nib.load(p)
    return im.get_fdata(dtype=np.float32), im.affine, im.header.get_zooms()[:3]

def body_mask(a):
    v = a[a > 0]
    thr = np.percentile(v, 65) if v.size else 1
    m = a > thr
    mimg = sitk.GetImageFromArray(np.transpose(m.astype(np.uint8), (2, 1, 0)))
    mimg = sitk.BinaryFillhole(mimg)
    lab = sitk.ConnectedComponent(mimg)
    st = sitk.LabelShapeStatisticsImageFilter()
    st.Execute(lab)
    best, sz = 0, 0
    for lb in st.GetLabels():
        n = st.GetNumberOfPixels(lb)
        if n > sz:
            best, sz = lb, n
    m2 = sitk.BinaryThreshold(lab, best, best, 1, 0)
    return np.transpose(sitk.GetArrayFromImage(m2), (2, 1, 0)).astype(bool)

def largest_component(mask, spacing):
    mimg = sitk.GetImageFromArray(np.transpose(mask.astype(np.uint8), (2, 1, 0)))
    mimg.SetSpacing(tuple(float(x) for x in spacing))
    lab = sitk.ConnectedComponent(mimg)
    st = sitk.LabelShapeStatisticsImageFilter()
    st.Execute(lab)
    vox_vol = float(np.prod(spacing))
    best, sz = 0, 0
    for lb in st.GetLabels():
        n = st.GetNumberOfPixels(lb)
        if n * vox_vol >= MINMM3 and n > sz:
            best, sz = lb, n
    if best == 0:
        return None
    m2 = sitk.BinaryThreshold(lab, best, best, 1, 0)
    m2 = sitk.BinaryMorphologicalClosing(m2, [3] * 3)
    m2 = sitk.BinaryFillhole(m2)
    return np.transpose(sitk.GetArrayFromImage(m2), (2, 1, 0)).astype(bool)

for pat in pats:
    p1 = os.path.join(RAW, "%s_DCE_ph01.nii.gz" % pat)
    p3 = os.path.join(RAW, "%s_DCE_ph03.nii.gz" % pat)
    if not (os.path.exists(p1) and os.path.exists(p3)):
        print("skipped (DCE):", pat)
        continue
    pre, aff, sp = load(p1)
    post, _, _ = load(p3)
    bm = body_mask(pre)
    enh = post - pre
    vals = enh[bm]
    if vals.size < 1000:
        print("skipped ():", pat)
        continue
    thr = np.percentile(vals, PCT)
    seed = bm & (enh > thr)
    pass
    ii, jj, kk = np.meshgrid(np.arange(pre.shape[0]), np.arange(pre.shape[1]),
                             np.arange(pre.shape[2]), indexing="ij")
    Y = aff[1, 0] * ii + aff[1, 1] * jj + aff[1, 2] * kk + aff[1, 3]
    y_body = Y[bm]
    if y_body.size == 0:
        print("skipped (=):", pat); continue
    y_thr = np.percentile(y_body, 55)
    breast = bm & (Y > y_thr)
    pass
    bi = sitk.GetImageFromArray(np.transpose(breast.astype(np.uint8), (2, 1, 0)))
    bi.SetSpacing(tuple(float(x) for x in sp))
    bi = sitk.BinaryErode(bi, [10] * 3)
    breast = np.transpose(sitk.GetArrayFromImage(bi), (2, 1, 0)).astype(bool)
    seed = seed & breast
    comp = largest_component(seed, sp)
    if comp is None:
        print("not foundvolume:", pat, " (--pct or --minmm3)")
        continue
    out = os.path.join(ROI, "%s_ROI_seed.nii.gz" % pat)
    nib.save(nib.Nifti1Image(comp.astype(np.uint8), aff), out)
    vol = comp.sum() * float(np.prod(sp)) / 1000.0
    print("%-5s volume %.1f cm³ %d -> %s" % (pat, vol, int(comp.sum()), out))

    pass
    zs = np.argsort(comp.sum(axis=(0, 1)))[-3:][::-1]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    for ax, z in zip(axes, zs):
        ax.imshow(post[:,:, z], cmap="gray", vmin=np.percentile(post, 5), vmax=np.percentile(post, 99))
        ax.contour(comp[:,:, z], levels=[0.5], colors="r", linewidths=0.8)
        ax.set_title("z=%d %d mm²" % (z, int(comp[:,:, z].sum() * sp[0] * sp[1])), fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    qc = os.path.join(ROI, "QC_%s_.png" % pat)
    plt.savefig(qc, dpi=110)
    plt.close()
    print(" QC:", qc)
