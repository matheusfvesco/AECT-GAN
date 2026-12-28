# Unit tests for the revision metrics/anatomy code. Run from 3DGAN/:
#   python -m pytest tests -q
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lib.utils import anatomy as an  # noqa: E402
from lib.utils import metrics_revision as mr  # noqa: E402


def phantom(shape=(64, 64, 64), lung_shift=0, body_r=0.8):
    """Chest-like phantom in stored units (HU + 1024): air, body, two lungs."""
    d, h, w = np.meshgrid(*[np.linspace(-1, 1, s) for s in shape], indexing="ij")
    hu = np.full(shape, -1000.0)
    body = (h / body_r) ** 2 + (w / body_r) ** 2 <= 1
    body &= np.abs(d) < 0.9
    hu[body] = 40.0
    for cx in (-0.4, 0.4):
        lung = ((d) / 0.6) ** 2 + ((h) / 0.4) ** 2 + ((w - cx) / 0.25) ** 2 <= 1
        lung = np.roll(lung, lung_shift, axis=2)
        hu[lung & body] = -850.0
    return (hu + 1024.0).astype(np.float32)


def test_identical_volumes():
    v = phantom()
    a = an.anatomy_metrics(v, v)
    assert a["lung_Dice"] == pytest.approx(1.0)
    assert a["body_Dice"] == pytest.approx(1.0)
    assert a["lung_HD95"] == pytest.approx(0.0)
    assert a["lung_VolDiff_pct"] == pytest.approx(0.0)
    assert mr.ssim_3d(v, v) == pytest.approx(1.0)
    assert mr.mae(v, v) == 0.0


def test_lungs_found_and_outside_air_excluded():
    v = phantom()
    hu = an.to_hu(v)
    body = an.body_mask(hu)
    lungs = an.lung_mask(hu, body)
    from scipy import ndimage

    assert ndimage.label(lungs)[1] == 2
    assert not lungs[:, 0, :].any() and not lungs[:, :, 0].any()
    # lung mask covers the lung voxels of the phantom (> 90 %)
    true_lung = (hu < -800) & (hu > -900)  # lung voxels (-850 HU), not outside air
    assert (lungs & true_lung).sum() / true_lung.sum() > 0.9


def test_lungs_kept_when_cut_by_first_axial_slice():
    """Lungs + trachea reaching the top slice (crop of the field of view) must
    be kept; before the 28/12 fix they were dropped as 'border' air."""
    v = phantom()
    hu = an.to_hu(v)
    hu[: hu.shape[0] // 4] = an.to_hu(v)[hu.shape[0] // 4]  # body and lungs reach slice 0
    hu[:, 30:34, 30:34][: hu.shape[0] // 2] = -1000.0  # trachea from slice 0 into the chest
    body = an.body_mask(hu)
    lungs = an.lung_mask(hu, body)
    assert lungs[0].any()
    true_lung = (hu < -800) & (hu > -900)
    assert (lungs & true_lung).sum() / true_lung.sum() > 0.9
    a = an.anatomy_metrics(hu + an.HU_OFFSET, hu + an.HU_OFFSET)
    assert a["lung_Dice"] == pytest.approx(1.0)


def test_shift_lowers_dice_and_raises_hd95():
    ref = phantom()
    a1 = an.anatomy_metrics(ref, phantom(lung_shift=2))
    a2 = an.anatomy_metrics(ref, phantom(lung_shift=6))
    assert 1.0 > a1["lung_Dice"] > a2["lung_Dice"]
    assert 0 < a1["lung_HD95"] < a2["lung_HD95"]
    # 6-voxel shift with 2 mm voxels -> HD95 about 12 mm
    a3 = an.anatomy_metrics(ref, phantom(lung_shift=6), spacing=(2.0, 2.0, 2.0))
    assert a3["lung_HD95"] == pytest.approx(2 * a2["lung_HD95"])


def test_empty_prediction_gives_nan_distances():
    ref = phantom()
    empty = np.zeros_like(ref)
    a = an.anatomy_metrics(ref, empty)
    assert a["body_Dice"] == 0.0
    assert np.isnan(a["body_HD95"])


def test_psnr_offset_matches_legacy_code():
    """Our slice PSNR + 4.29 dB reproduces test.py's PIXEL_MAX=4095 PSNR."""
    sys.modules.setdefault("torchvision", types.ModuleType("torchvision"))
    tv = sys.modules["torchvision"]
    if not hasattr(tv, "transforms"):
        tv.transforms = types.SimpleNamespace(ToPILImage=None)
        sys.modules["torchvision.transforms"] = tv.transforms
    from lib.utils.metrics_np import Peak_Signal_to_Noise_Rate

    rng = np.random.default_rng(0)
    gt = phantom()
    pred = np.clip(gt + rng.normal(0, 80, gt.shape), 0, 2500).astype(np.float32)
    old = Peak_Signal_to_Noise_Rate(gt[None].astype(np.int32), pred[None].astype(np.int32), size_average=True, PIXEL_MAX=4095)
    new = mr.psnr_views(gt.astype(np.int32), pred.astype(np.int32))
    assert mr.legacy_psnr_offset() == pytest.approx(4.2853, abs=1e-3)
    assert old[3] == pytest.approx(new["mean"] + mr.legacy_psnr_offset(), abs=1e-6)
    assert old[0] == pytest.approx(new["axial"] + mr.legacy_psnr_offset(), abs=1e-6)


def test_legacy_ssim_equals_3d_ssim():
    """skimage ignores multichannel=True, so the old per-view SSIM is 3D SSIM."""
    from skimage.metrics import structural_similarity

    rng = np.random.default_rng(1)
    gt = phantom((32, 32, 32)) / 2500.0
    pred = np.clip(gt + rng.normal(0, 0.05, gt.shape), 0, 1)
    old = structural_similarity(np.transpose(gt, (1, 2, 0)), np.transpose(pred, (1, 2, 0)), data_range=1.0, multichannel=True)
    assert old == pytest.approx(mr.ssim_3d(gt, pred, data_range=1.0))
    # whereas the slice-wise SSIM that was intended is a different number
    assert abs(old - mr.ssim_slicewise(gt, pred, 0, data_range=1.0)) > 1e-4


def test_lpips_scaling_and_mean():
    torch = pytest.importorskip("torch")
    seen = {}

    def fake_percept(a, b):
        seen["min"], seen["max"], seen["c"] = float(a.min()), float(a.max()), a.shape[1]
        return (a - b).abs().mean(dim=(1, 2, 3))

    v = phantom((16, 16, 16))
    out = mr.lpips_slicewise(v, v + 100, fake_percept, axis=0)
    assert seen["c"] == 3 and seen["min"] >= -1 and seen["max"] <= 1
    assert out == pytest.approx(200 / 2500, rel=1e-3)


def test_stats_rank_biserial():
    import stats_revision as sr

    x = np.arange(10) + 1.0
    assert sr.rank_biserial_paired(x, x - 1) == pytest.approx(1.0)
    assert sr.rank_biserial_paired(x - 1, x) == pytest.approx(-1.0)
