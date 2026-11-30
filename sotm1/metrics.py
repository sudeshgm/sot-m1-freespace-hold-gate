"""Open3DSOT one-pass metrics. Success = AUC of fraction(IoU >= th), th in
linspace(0,1,21); Precision = AUC of fraction(dist <= th), th in linspace(0,2,21);
both x100. The trapezoid AUC is linear in the indicator, so the score of a frame
set equals the mean of per-frame contributions (used for exact strata and bootstrap)."""
import numpy as np

ST = np.linspace(0, 1, 21)
PT = np.linspace(0, 2, 21)


def _trapz(y, x):
    return np.trapezoid(y, x, axis=-1)


def frame_success(iou):
    o = np.asarray(iou, float)[..., None]
    return _trapz((o >= ST).astype(float), ST) * 100.0 / ST[-1]


def frame_precision(d):
    d = np.asarray(d, float)[..., None]
    return _trapz((d <= PT).astype(float), PT) * 100.0 / PT[-1]


def success_auc(ious):
    o = np.asarray(ious, float)
    curve = np.array([(o >= t).mean() for t in ST])
    return float(_trapz(curve, ST) * 100.0 / ST[-1])
