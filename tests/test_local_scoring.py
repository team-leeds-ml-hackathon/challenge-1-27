"""Tests for the local self-supervised scorer, against known answers."""

import numpy as np

from trustfill.interface import ImageInfo, Prediction, Sample
from trustfill.local_scoring import image_fold, score_one_sample, score_rows, summarise, two_fold_calibrated_rows

SIZE = 200


def make_sample(image_id: str, mask_kind: str, true_std: float, seed: int) -> tuple[Sample, Prediction]:
    """A sample whose prediction errors are Gaussian with standard deviation true_std.

    The predicted std is always 1, so the right calibration scale is true_std.
    The truth's visible range is set to exactly 10 by two corner pixels.
    """
    rng = np.random.default_rng(seed)
    truth = rng.uniform(0, 1, (SIZE, SIZE))
    truth[0, 0], truth[0, 1] = -5.0, 5.0  # data range = 10
    eval_mask = np.zeros((SIZE, SIZE), dtype=bool)
    eval_mask[10:, :] = True
    mean = truth + rng.normal(0, true_std, (SIZE, SIZE))
    info = ImageInfo(dataset="test", image_id=image_id, mask_kind=mask_kind, missing_fraction=0.95, seed=seed)
    sample = Sample(masked_image=np.where(eval_mask, np.nan, truth), mask=eval_mask, info=info,
                    truth=truth, eval_mask=eval_mask)
    return sample, Prediction(mean=mean, std=np.where(eval_mask, 1.0, 0.0))


def test_well_calibrated_prediction_scores_as_expected():
    sample, (mean, std) = make_sample("img", "lakes", true_std=1.0, seed=0)
    scores = score_one_sample(sample, mean, std)
    assert abs(scores["coverage_90"] - 0.90) < 0.01
    assert scores["calib_error"] < 0.01
    # For a correct Gaussian forecast, the expected CRPS is std / sqrt(pi); divided by the range 10.
    assert abs(scores["crps"] - 1 / np.sqrt(np.pi) / 10) < 0.002
    assert abs(scores["nrmse"] - 0.1) < 0.002
    assert scores["unc_err_corr"] == 0.0  # constant std


def test_too_narrow_std_is_overconfident():
    sample, (mean, std) = make_sample("img", "lakes", true_std=3.0, seed=0)
    scores = score_one_sample(sample, mean, std)
    assert scores["coverage_90"] < 0.5


def test_two_fold_calibration_learns_the_scale_from_the_other_half():
    samples, predictions = [], []
    for number in range(20):
        sample, prediction = make_sample(f"img_{number}", "lakes", true_std=3.0, seed=number)
        samples.append(sample)
        predictions.append(prediction)
    # Every mask kind needs samples to fit scales; copy the lakes samples to the other kinds.
    for kind in ["scan_lines", "random_lines", "blobs", "dropped_pixels", "cutoff"]:
        for sample, prediction in list(zip(samples[:20], predictions[:20])):
            info = ImageInfo(dataset="test", image_id=sample.info.image_id, mask_kind=kind,
                             missing_fraction=0.95, seed=0)
            samples.append(Sample(sample.masked_image, sample.mask, info, sample.truth, sample.eval_mask))
            predictions.append(prediction)

    assert {image_fold(f"img_{n}") for n in range(20)} == {0, 1}  # both folds are used
    raw = summarise(score_rows(samples, predictions))
    calibrated = summarise(two_fold_calibrated_rows(samples, predictions))
    assert raw.loc["overall", "coverage_90"] < 0.5
    assert abs(calibrated.loc["overall", "coverage_90"] - 0.90) < 0.02
    assert calibrated.loc["overall", "n_samples"] == len(samples)
