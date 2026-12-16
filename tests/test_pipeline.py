"""Tests for the runner in trustfill.pipeline: it fixes harmless slips and reports real problems."""

import numpy as np
import pytest

from trustfill.interface import MASK_KINDS, ImageInfo, Prediction
from trustfill.pipeline import by_mask_kind, calibrated, check_prediction, pair, run_method

MASK = np.zeros((8, 8), dtype=bool)
MASK[2:5, 3:6] = True  # a small hole
IMAGE = np.arange(64, dtype=float).reshape(8, 8)
MASKED = np.where(MASK, np.nan, IMAGE)
INFO = ImageInfo(dataset="test", image_id="img", mask_kind="blobs", missing_fraction=float(MASK.mean()), seed=0)


def test_runner_fixes_observed_pixels_and_std_outside_the_mask():
    sloppy = Prediction(mean=np.zeros((8, 8)), std=np.ones((8, 8)))
    clean = check_prediction(sloppy, MASKED, MASK, method_name="sloppy", image_id="img")
    assert np.array_equal(clean.mean[~MASK], IMAGE[~MASK])
    assert (clean.std[~MASK] == 0).all()
    assert (clean.std[MASK] == 1).all()


def test_runner_errors_name_the_method_and_image():
    zero_std = Prediction(mean=np.zeros((8, 8)), std=np.zeros((8, 8)))
    with pytest.raises(ValueError, match="my_method on img: std must be greater than 0"):
        check_prediction(zero_std, MASKED, MASK, method_name="my_method", image_id="img")

    nan_mean = Prediction(mean=np.full((8, 8), np.nan), std=np.ones((8, 8)))
    with pytest.raises(ValueError, match="my_method on img: mean is NaN or infinite"):
        check_prediction(nan_mean, MASKED, MASK, method_name="my_method", image_id="img")

    wrong_shape = Prediction(mean=np.zeros((4, 4)), std=np.ones((8, 8)))
    with pytest.raises(ValueError, match="mean has shape"):
        check_prediction(wrong_shape, MASKED, MASK, method_name="my_method", image_id="img")


def test_runner_rejects_std_that_becomes_zero_when_sent_as_float32():
    tiny = Prediction(mean=np.zeros((8, 8)), std=np.full((8, 8), 1e-50))
    with pytest.raises(ValueError, match="std must be greater than 0"):
        check_prediction(tiny, MASKED, MASK, method_name="tiny", image_id="img")


def test_pair_gives_the_uq_method_the_known_observed_pixels():
    def reconstruct_with_nan_outside_the_hole(masked_image, mask, *, info):
        return np.where(mask, 0.0, np.nan)  # only fills the hole

    seen = {}

    def estimate_std(masked_image, mask, mean, *, info):
        seen["mean"] = mean
        return np.ones(mask.shape)

    predictor = pair(reconstruct_with_nan_outside_the_hole, estimate_std)
    run_method(predictor, {"img": {"masked": MASKED, "mask": MASK}}, {"img": INFO}, method_name="test")
    assert np.array_equal(seen["mean"][~MASK], IMAGE[~MASK])


def test_by_mask_kind_picks_the_method_for_the_mask_kind():
    def fill_with_one(masked_image, mask, *, info):
        return np.ones(mask.shape)

    def fill_with_two(masked_image, mask, *, info):
        return np.full(mask.shape, 2.0)

    reconstruct = by_mask_kind({"cutoff": fill_with_two}, default=fill_with_one)
    cutoff_info = ImageInfo(dataset="test", image_id="a", mask_kind="cutoff", missing_fraction=0.3, seed=0)
    assert (reconstruct(MASKED, MASK, info=cutoff_info) == 2).all()
    assert (reconstruct(MASKED, MASK, info=INFO) == 1).all()  # INFO is "blobs": the default

    with pytest.raises(ValueError, match="unknown mask kind"):
        by_mask_kind({"cut_off": fill_with_two}, default=fill_with_one)


def test_calibrated_scales_std_by_mask_kind_and_keeps_mean():
    def predictor(masked_image, mask, *, info):
        return Prediction(mean=np.full(mask.shape, 5.0), std=np.ones(mask.shape))

    scales = {kind: 1.0 for kind in MASK_KINDS}
    scales["blobs"] = 3.0
    mean, std = calibrated(predictor, scales)(MASKED, MASK, info=INFO)
    assert (mean == 5).all()
    assert (std == 3).all()

    del scales["lakes"]
    with pytest.raises(ValueError, match="no calibration scale"):
        calibrated(predictor, scales)
