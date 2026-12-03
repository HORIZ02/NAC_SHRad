# -*- coding: utf-8 -*-
import os, sys, csv, time
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from scipy import ndimage
from scipy.signal import fftconvolve

RAW = os.path.join(os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'nifti/raw')
REG = os.path.join(os.environ.get('NAC_ROOT', os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'nifti/reg')
os.makedirs(REG, exist_ok=True)

SUB = "T2NoFS"
if "--variant" in sys.argv:
    SUB = sys.argv[sys.argv.index("--variant") + 1]
FORCE_TRANS = "--force-translation" in sys.argv
LOG = os.path.join(REG, "registration_log_%s%s.csv" % (SUB, "_force_translation" if "--force-translation" in sys.argv else ""))
if "--force-translation" in sys.argv:
    FORCE_TRANS = True

def nib_to_sitk(path):
    img = nib.load(path)
    a = np.transpose(np.asanyarray(img.dataobj).astype(np.float32), (2, 1, 0))
    aff = img.affine
    r = aff[:3,:3]
    sp = np.linalg.norm(r, axis=0)
    im = sitk.GetImageFromArray(a)
    im.SetSpacing(tuple(float(x) for x in sp))
    im.SetOrigin(tuple(float(x) for x in aff[:3, 3]))
    im.SetDirection(tuple(float(x) for x in (r / sp).flatten()))
    return im, aff

def mi_score(a, b, m, bins=48, stride=3):
    x = a[m][::stride]
    y = b[m][::stride]
    if x.size < 500:
        return -np.inf
    h, _, _ = np.histogram2d(x, y, bins=bins)
    p = h / max(h.sum(), 1)
    px, py = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    return float(np.sum(p[nz] * np.log(p[nz] / (px @ py)[nz])))

def body_mask(a, frac=0.08):
    m = a > frac * a.max()
    m = ndimage.binary_opening(m, np.ones((3, 3, 3)))
    m = ndimage.binary_closing(m, np.ones((5, 5, 5)))
    m = ndimage.binary_fill_holes(m)
    lab, n = ndimage.label(m)
    if n > 1:
        s = ndimage.sum(m, lab, range(1, n + 1))
        m = lab == (np.argmax(s) + 1)
    return m

def search_z(fixed, mov):
    best, bz = -np.inf, 0
    fa = sitk.GetArrayFromImage(fixed)
    m = body_mask(fa)
    for k in range(-12, 13):
        t = sitk.Euler3DTransform()
        t.SetTranslation([0.0, 0.0, k * fixed.GetSpacing()[2]])
        res = sitk.Resample(mov, fixed, t, sitk.sitkLinear, 0.0, mov.GetPixelID())
        v = mi_score(fa, sitk.GetArrayFromImage(res), m)
        if v > best:
            best, bz = v, k
    return bz, best

def search_xy(fixed, mov, z_mm):
    t = sitk.Euler3DTransform()
    t.SetTranslation([0.0, 0.0, float(z_mm)])
    res = sitk.Resample(mov, fixed, t, sitk.sitkLinear, 0.0, mov.GetPixelID())
    fa = sitk.GetArrayFromImage(fixed)
    ra = sitk.GetArrayFromImage(res)
    fb, rb = body_mask(fa), body_mask(ra)
    ov = fftconvolve(fb.astype(np.float32), rb[::-1,::-1,::-1].astype(np.float32), mode="same")
    center = np.array(ov.shape) // 2
    lim = 60
    sl = tuple(slice(max(0, c - lim), min(ov.shape[i], c + lim + 1)) for i, c in enumerate(center))
    sub = ov[sl]
    k = np.unravel_index(np.argmax(sub), sub.shape)
    d = np.array(k) + np.array([s.start for s in sl]) - center
    return int(d[2]), int(d[1])

def rigid_refine(fixed, mov, init_t):
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=48)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.15, seed=20261024)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(learningRate=0.3, minStep=1e-4,
                                                 numberOfIterations=250,
                                                 gradientMagnitudeTolerance=1e-8,
                                                 relaxationFactor=0.7)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([2, 1, 1])
    reg.SetSmoothingSigmasPerLevel([4, 2, 1])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(init_t, inPlace=False)
    return reg.Execute(fixed, mov)

def save_tf(tx, path):
    import tempfile, shutil, uuid
    tmp = os.path.join(tempfile.gettempdir(), "tf_%s.tfm" % uuid.uuid4().hex[:8])
    sitk.WriteTransform(tx, tmp)
    shutil.move(tmp, path)

def run(p):
    f1 = os.path.join(RAW, "%s_T1WI.nii.gz" % p)
    f2 = os.path.join(RAW, "%s_%s.nii.gz" % (p, SUB))
    if not (os.path.exists(f1) and os.path.exists(f2)):
        return None
    fixed, aff1 = nib_to_sitk(f1)
    mov, _ = nib_to_sitk(f2)
    sp = fixed.GetSpacing()
    fa = sitk.GetArrayFromImage(fixed)
    m = body_mask(fa)

    lz, mi_z = search_z(fixed, mov)
    z_mm = lz * sp[2]
    dx, dy = search_xy(fixed, mov, z_mm)

    trans_only = sitk.Euler3DTransform()
    trans_only.SetTranslation([-dx * sp[0], -dy * sp[1], float(z_mm)])
    res_t = sitk.Resample(mov, fixed, trans_only, sitk.sitkLinear, 0.0, mov.GetPixelID())
    mi_t = mi_score(fa, sitk.GetArrayFromImage(res_t), m)

    pass
    ident = sitk.Euler3DTransform()
    res_i = sitk.Resample(mov, fixed, ident, sitk.sitkLinear, 0.0, mov.GetPixelID())
    mi_i = mi_score(fa, sitk.GetArrayFromImage(res_i), m)

    if FORCE_TRANS:
        if mi_t >= mi_i:
            tx, res_r, mi_r, how = trans_only, res_t, mi_t, "translation_only(forced)"
        else:
            tx, res_r, mi_r, how = ident, res_i, mi_i, "identity(forced)"
    else:
        tx = rigid_refine(fixed, mov, trans_only)
        res_r = sitk.Resample(mov, fixed, tx, sitk.sitkLinear, 0.0, mov.GetPixelID())
        mi_r = mi_score(fa, sitk.GetArrayFromImage(res_r), m)
        if mi_r < mi_t:
            tx, res_r, mi_r, how = trans_only, res_t, mi_t, "translation_only"
        else:
            how = "rigid"

    par = tx.GetParameters()
    tfm = os.path.join(REG, "%s_%s_to_T1WI.tfm" % (p, SUB))
    save_tf(tx, tfm)
    arr = np.transpose(sitk.GetArrayFromImage(res_r), (2, 1, 0))
    nib.save(nib.Nifti1Image(arr.astype(np.float32), aff1),
             os.path.join(REG, "%s_%s_inT1.nii.gz" % (p, SUB)))
    return [p, how, int(lz), dx, dy,
            round(float(np.degrees(par[0])), 2), round(float(np.degrees(par[1])), 2),
            round(float(np.degrees(par[2])), 2), round(float(par[3]), 1),
            round(float(par[4]), 1), round(float(par[5]), 1),
            round(mi_z, 4), round(mi_i, 4), round(mi_t, 4), round(mi_r, 4), tfm]

if __name__ == "__main__":
    pats = [a for a in sys.argv[1:] if not a.startswith("--") and a != SUB]
    if not pats:
        pats = sorted({f.split("_")[0] for f in os.listdir(RAW)
                       if f.endswith("_%s.nii.gz" % SUB)})
    new = not os.path.exists(LOG)
    t0 = time.time()
    n = 0
    with open(LOG, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["case_id", "method", "zshift_slices", "dx", "dy", "rot_x", "rot_y", "rot_z",
                        "tx", "ty", "tz", "zsearch_MI", "identity_MI", "translation_MI", "final_MI", "tfm"])
        for i, p in enumerate(pats, 1):
            try:
                r = run(p)
            except Exception as e:
                print("FAIL %s %s" % (p, str(e)[:100]), flush=True)
                continue
            if r:
                w.writerow(r); f.flush(); n += 1
            if i % 5 == 0:
                print("[%d/%d] %d cases elapsed %.0fs" % (i, len(pats), n, time.time() - t0), flush=True)
    print("done %d cases (%s), elapsed %.0f s" % (n, SUB, time.time() - t0))
