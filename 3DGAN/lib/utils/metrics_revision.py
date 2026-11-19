# ------------------------------------------------------------------------------
# Image-similarity metrics for the revision (Asana D08).
#
# Why this file exists (Reviewer 2, point 5a: "How was LPIPS, a 2D measure,
# applied to 3D volumes, and what intensity range was used for PSNR and SSIM?").
# Auditing lib/utils/metrics_np.py + test.py we found:
#
#   * PSNR used PIXEL_MAX=4095 while CT volumes live in [0, 2500]
#     (HU + 1024, clipped by CT_MIN_MAX). PSNR is therefore inflated by the
#     constant 20*log10(4095/2500) = 4.29 dB. Rankings and paired tests are not
#     affected (same offset for every case), but absolute values are.
#   * SSIM passed `multichannel=True` to skimage. In scikit-image >= 0.19 that
#     keyword is ignored, so the "per view" SSIM-TS/CS/SS were in fact the same
#     3D SSIM (7x7x7 window) of the whole volume (verified with 0.25.2, the DGX
#     environment). Reported SSIM = 3D SSIM.
#   * LPIPS was *summed* over the 128 slices of each view (not averaged) and fed
#     [0, 1] images, while LPIPS expects [-1, 1]. The reported values (~40-50)
#     are ~128x a per-slice LPIPS.
#
# This module implements explicit, documented versions. All arrays are a single
# volume shaped [D, H, W] (D = axial / transverse), in the stored CT units
# (HU + 1024, range [0, 2500]) unless stated otherwise.
# ------------------------------------------------------------------------------

import numpy as np
from skimage.metrics import structural_similarity

CT_DATA_RANGE = 2500.0  # CT_MIN_MAX = [0, 2500] in experiment/*.yml
HU_OFFSET = 1024.0  # NeX2ct-GAN _transform_to_lidc_format: stored = HU + 1024
LEGACY_PIXEL_MAX = 4095.0
VIEW_AXES = {"axial": 0, "coronal": 1, "sagittal": 2}


def _check(gt, pred):
    gt = np.asarray(gt, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if gt.shape != pred.shape:
        raise ValueError("shape mismatch {} vs {}".format(gt.shape, pred.shape))
    if gt.ndim != 3:
        raise ValueError("expected a [D, H, W] volume, got shape {}".format(gt.shape))
    return gt, pred


def mae(gt, pred):
    """Mean absolute error in stored units (= HU, the offset cancels)."""
    gt, pred = _check(gt, pred)
    return float(np.mean(np.abs(gt - pred)))


def rmse(gt, pred):
    gt, pred = _check(gt, pred)
    return float(np.sqrt(np.mean((gt - pred) ** 2)))


def _psnr_from_mse(mse, data_range):
    mse = np.maximum(np.asarray(mse, dtype=np.float64), 1e-10)
    return 20.0 * np.log10(data_range / np.sqrt(mse))


def psnr_3d(gt, pred, data_range=CT_DATA_RANGE):
    """PSNR of the whole volume (one MSE over all voxels)."""
    gt, pred = _check(gt, pred)
    return float(_psnr_from_mse(np.mean((gt - pred) ** 2), data_range))


def psnr_slicewise(gt, pred, axis=0, data_range=CT_DATA_RANGE):
    """Mean over slices of the 2D PSNR along `axis` (what test.py reported)."""
    gt, pred = _check(gt, pred)
    other = tuple(a for a in range(3) if a != axis)
    mse = np.mean((gt - pred) ** 2, axis=other)
    return float(np.mean(_psnr_from_mse(mse, data_range)))


def psnr_views(gt, pred, data_range=CT_DATA_RANGE):
    """Slice-wise PSNR for each view plus their mean ("PSNR-avg" in test.py)."""
    out = {v: psnr_slicewise(gt, pred, a, data_range) for v, a in VIEW_AXES.items()}
    out["mean"] = float(np.mean([out[v] for v in VIEW_AXES]))
    return out


def legacy_psnr_offset(old_max=LEGACY_PIXEL_MAX, new_max=CT_DATA_RANGE):
    """dB to subtract from a PSNR computed with PIXEL_MAX=old_max."""
    return float(20.0 * np.log10(old_max / new_max))


def ssim_3d(gt, pred, data_range=CT_DATA_RANGE, win_size=7):
    """3D SSIM (Gaussian-free 7x7x7 window, skimage defaults).

    This equals what test.py produced, given that `multichannel` is ignored by
    current scikit-image.
    """
    gt, pred = _check(gt, pred)
    return float(structural_similarity(gt, pred, data_range=data_range, win_size=win_size))


def ssim_slicewise(gt, pred, axis=0, data_range=CT_DATA_RANGE, win_size=7):
    """Mean of 2D SSIM over the slices along `axis` (what test.py intended)."""
    gt, pred = _check(gt, pred)
    g = np.moveaxis(gt, axis, -1)
    p = np.moveaxis(pred, axis, -1)
    return float(
        structural_similarity(
            g, p, data_range=data_range, win_size=win_size, channel_axis=-1
        )
    )


def ssim_views(gt, pred, data_range=CT_DATA_RANGE):
    out = {v: ssim_slicewise(gt, pred, a, data_range) for v, a in VIEW_AXES.items()}
    out["mean"] = float(np.mean([out[v] for v in VIEW_AXES]))
    return out


def lpips_slicewise(gt, pred, percept, axis=0, data_range=CT_DATA_RANGE, batch=32, device=None):
    """Mean per-slice LPIPS along `axis`.

    `percept` is lib.model.lpips.PerceptualLoss (or any callable taking two
    [N, C, H, W] tensors in [-1, 1] and returning N distances). Slices are
    scaled from [0, data_range] to [-1, 1] and repeated to 3 channels, which is
    what LPIPS was trained on.
    """
    import torch

    gt, pred = _check(gt, pred)
    g = np.moveaxis(gt, axis, 0) / data_range * 2.0 - 1.0
    p = np.moveaxis(pred, axis, 0) / data_range * 2.0 - 1.0
    g = np.clip(g, -1.0, 1.0).astype(np.float32)
    p = np.clip(p, -1.0, 1.0).astype(np.float32)
    vals = []
    with torch.no_grad():
        for i in range(0, g.shape[0], batch):
            tg = torch.from_numpy(g[i : i + batch])[:, None].repeat(1, 3, 1, 1)
            tp = torch.from_numpy(p[i : i + batch])[:, None].repeat(1, 3, 1, 1)
            if device is not None:
                tg, tp = tg.to(device), tp.to(device)
            d = percept(tp, tg)
            vals.append(np.asarray(d.detach().cpu().numpy(), dtype=np.float64).reshape(-1))
    return float(np.mean(np.concatenate(vals)))


def lpips_views(gt, pred, percept, data_range=CT_DATA_RANGE, **kw):
    out = {v: lpips_slicewise(gt, pred, percept, a, data_range, **kw) for v, a in VIEW_AXES.items()}
    out["mean"] = float(np.mean([out[v] for v in VIEW_AXES]))
    return out


def image_metrics(gt, pred, data_range=CT_DATA_RANGE, percept=None, lpips_device=None):
    """All image-similarity metrics for one case, as a flat dict."""
    res = {
        "MAE_HU": mae(gt, pred),
        "RMSE_HU": rmse(gt, pred),
        "PSNR_3D": psnr_3d(gt, pred, data_range),
        "SSIM_3D": ssim_3d(gt, pred, data_range),
    }
    for k, v in psnr_views(gt, pred, data_range).items():
        res["PSNR_slice_" + k] = v
    for k, v in ssim_views(gt, pred, data_range).items():
        res["SSIM_slice_" + k] = v
    # Same number as the manuscript's "PSNR-avg", for traceability.
    res["PSNR_legacy4095_mean"] = res["PSNR_slice_mean"] + legacy_psnr_offset()
    if percept is not None:
        for k, v in lpips_views(gt, pred, percept, data_range, device=lpips_device).items():
            res["LPIPS_slice_" + k] = v
    return res
