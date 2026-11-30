"""Open3DSOT one-pass metrics. Success = AUC of fraction(IoU >= th), th in
linspace(0,1,21); Precision = AUC of fraction(dist <= th), th in linspace(0,2,21);
both x100. The trapezoid AUC is linear in the indicator, so the score of a frame
set equals the mean of per-frame contributions (used for exact strata and bootstrap)."""
import numpy as np

ST = np.linspace(0, 1, 21)
PT = np.linspace(0, 2, 21)


def _trapz(y, x):
    return np.trapezoid(y, x, axis=-1)


IOU_TOL = 1e-9  # identical boxes give IoU 1 - O(1e-10) in floating point


def frame_success(iou, tol=IOU_TOL):
    o = np.asarray(iou, float)[..., None]
    return _trapz((o + tol >= ST).astype(float), ST) * 100.0 / ST[-1]


def frame_precision(d):
    d = np.asarray(d, float)[..., None]
    return _trapz((d <= PT).astype(float), PT) * 100.0 / PT[-1]


def success_auc(ious, tol=IOU_TOL):
    o = np.asarray(ious, float)
    curve = np.array([(o + tol >= t).mean() for t in ST])
    return float(_trapz(curve, ST) * 100.0 / ST[-1])
