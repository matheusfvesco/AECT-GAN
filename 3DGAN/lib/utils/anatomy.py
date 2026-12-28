# ------------------------------------------------------------------------------
# Direct anatomical measures for the revision (Asana D09).
#
# Reviewer 2, point 1: "PSNR, SSIM and LPIPS ... do not show whether anatomy is
# intact. Please add a direct measure for all 20 test cases, for example lung
# and body outline segmentation with Dice or surface distance".
#
# We segment the body outline and the lungs in BOTH the reference CT and the
# generated volume with the same fixed HU thresholds, then compare the masks
# (Dice, 95th percentile Hausdorff distance, average symmetric surface distance,
# relative volume difference). Thresholding is used instead of a pretrained
# lung network because the generated 128^3 volumes are out of distribution for
# such networks; the thresholds are standard values and are the same for every
# model, so the comparison between models is fair.
#
# Volumes are [D, H, W] (D = axial), in stored units (HU + 1024).
# ------------------------------------------------------------------------------

import numpy as np
from scipy import ndimage

HU_OFFSET = 1024.0
BODY_HU = -500.0  # soft tissue / air boundary
LUNG_HU = -400.0  # aerated lung is below about -500 HU; -400 is the usual cut


def to_hu(vol, offset=HU_OFFSET):
    return np.asarray(vol, dtype=np.float32) - offset


def _largest_components(mask, k=1, min_fraction=0.0):
    lab, n = ndimage.label(mask)
    if n == 0:
        return np.zeros_like(mask, dtype=bool)
    sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
    order = np.argsort(sizes)[::-1]
    keep = [i + 1 for i in order[:k] if sizes[i] >= min_fraction * sizes[order[0]]]
    return np.isin(lab, keep)


def _fill_axial(mask):
    out = np.zeros_like(mask, dtype=bool)
    for z in range(mask.shape[0]):
        out[z] = ndimage.binary_fill_holes(mask[z])
    return out


def body_mask(hu, threshold=BODY_HU):
    """Largest connected component above `threshold`, holes filled per slice."""
    m = hu > threshold
    m = ndimage.binary_opening(m, iterations=1)
    m = _largest_components(m, k=1)
    return _fill_axial(m)


def lung_mask(hu, body=None, threshold=LUNG_HU, min_fraction=0.1):
    """Air inside the body below `threshold`; keeps the (up to) two lungs.

    Components touching the in-plane border (first/last row or column of an
    axial slice) are discarded: that is outside air the body mask did not
    close. The first and last axial slices are NOT treated as border: the
    128^3 crops often cut the lungs/trachea at the top (or bottom) of the field
    of view, and dropping those components removed the whole true lung in 16 of
    20 real test cases (pilot run, 28/12). Components smaller than `min_fraction` of the
    largest one (e.g. bowel gas) are dropped. The trachea and main bronchi stay
    attached to the lungs; this is the same for every model.
    """
    if body is None:
        body = body_mask(hu)
    m = (hu < threshold) & body
    m = ndimage.binary_opening(m, iterations=1)
    lab, n = ndimage.label(m)
    if n == 0:
        return np.zeros_like(m, dtype=bool)
    border = np.unique(
        np.concatenate(
            [lab[:, 0].ravel(), lab[:, -1].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()]
        )
    )
    for b in border:
        if b != 0:
            m[lab == b] = False
    return _largest_components(m, k=2, min_fraction=min_fraction)


def dice(a, b):
    a = np.asarray(a, bool)
    b = np.asarray(b, bool)
    s = a.sum() + b.sum()
    if s == 0:
        return float("nan")
    return float(2.0 * np.logical_and(a, b).sum() / s)


def _surface(mask):
    return mask & ~ndimage.binary_erosion(mask, border_value=0)


def surface_distances(a, b, spacing=(1.0, 1.0, 1.0)):
    """Distances (in units of `spacing`) from each surface voxel of a to b and b to a."""
    a = np.asarray(a, bool)
    b = np.asarray(b, bool)
    if not a.any() or not b.any():
        return None, None
    sa, sb = _surface(a), _surface(b)
    dt_b = ndimage.distance_transform_edt(~sb, sampling=spacing)
    dt_a = ndimage.distance_transform_edt(~sa, sampling=spacing)
    return dt_b[sa], dt_a[sb]


def hd95(a, b, spacing=(1.0, 1.0, 1.0)):
    d_ab, d_ba = surface_distances(a, b, spacing)
    if d_ab is None:
        return float("nan")
    return float(max(np.percentile(d_ab, 95), np.percentile(d_ba, 95)))


def assd(a, b, spacing=(1.0, 1.0, 1.0)):
    d_ab, d_ba = surface_distances(a, b, spacing)
    if d_ab is None:
        return float("nan")
    return float((d_ab.sum() + d_ba.sum()) / (len(d_ab) + len(d_ba)))


def volume_diff_pct(ref, pred):
    """(pred - ref) / ref, in percent."""
    r = float(np.asarray(ref, bool).sum())
    if r == 0:
        return float("nan")
    return 100.0 * (float(np.asarray(pred, bool).sum()) - r) / r


def anatomy_metrics(gt, pred, spacing=(1.0, 1.0, 1.0), offset=HU_OFFSET, return_masks=False):
    """Body and lung agreement between reference `gt` and generated `pred`."""
    hu_gt, hu_pr = to_hu(gt, offset), to_hu(pred, offset)
    body_gt, body_pr = body_mask(hu_gt), body_mask(hu_pr)
    lung_gt, lung_pr = lung_mask(hu_gt, body_gt), lung_mask(hu_pr, body_pr)
    voxel_ml = float(np.prod(spacing)) / 1000.0
    res = {}
    for name, (g, p) in {"body": (body_gt, body_pr), "lung": (lung_gt, lung_pr)}.items():
        res[name + "_Dice"] = dice(g, p)
        res[name + "_HD95"] = hd95(g, p, spacing)
        res[name + "_ASSD"] = assd(g, p, spacing)
        res[name + "_VolDiff_pct"] = volume_diff_pct(g, p)
        res[name + "_Vol_ref_ml"] = float(g.sum()) * voxel_ml
        res[name + "_Vol_pred_ml"] = float(p.sum()) * voxel_ml
    if return_masks:
        return res, {"body_gt": body_gt, "body_pred": body_pr, "lung_gt": lung_gt, "lung_pred": lung_pr}
    return res
