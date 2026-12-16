"""Smoke test: every registered method runs on synthetic images and keeps the output contract.

No challenge data is needed. The images are small made-up surfaces, so the test
only checks that methods return sensible arrays, not that they are accurate.
"""

import importlib

import numpy as np
import pytest

from trustfill import JOINT_METHODS, ML_METHODS, RECONSTRUCTORS, TRAINED_METHODS, UQ_METHODS
from trustfill.calibration.samples import make_self_supervised_samples
from trustfill.interface import Prediction, Sample, make_infos
from trustfill.pipeline import pair, run_method

SIZE = 128  # big enough for calibration samples, which need 4096 visible pixels


def make_image():
    """A smooth made-up surface with a little noise, in arbitrary height units."""
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:SIZE, 0:SIZE] / SIZE
    surface = np.sin(6 * x) + 0.5 * np.cos(4 * y) + 2.0 * x * y
    return surface + 0.05 * rng.standard_normal((SIZE, SIZE))


def make_masks():
    """One simple mask per official mask kind. True means missing."""
    rng = np.random.default_rng(1)
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    masks = {}

    scan_lines = np.zeros((SIZE, SIZE), dtype=bool)
    scan_lines[::4, :] = True
    masks["scan_lines"] = scan_lines

    masks["random_lines"] = np.abs(y - x) <= 1  # one thin diagonal streak

    masks["lakes"] = (x - 30) ** 2 + (y - 25) ** 2 < 15**2  # one large hole

    blobs = np.zeros((SIZE, SIZE), dtype=bool)
    for cy, cx in [(10, 10), (40, 15), (20, 50), (50, 45)]:
        blobs |= (x - cx) ** 2 + (y - cy) ** 2 < 3**2
    masks["blobs"] = blobs

    masks["dropped_pixels"] = rng.random((SIZE, SIZE)) < 0.1

    cutoff = np.zeros((SIZE, SIZE), dtype=bool)
    cutoff[48:, :] = True  # the scan stopped three quarters of the way down
    masks["cutoff"] = cutoff

    return masks


def make_dataset():
    """A small synthetic dataset in the same format as trustfill.data.load_dataset.

    One image per mask kind. Returns (image, data, manifest).
    """
    image = make_image()
    data = {}
    manifest = {}
    for mask_kind, mask in make_masks().items():
        image_id = f"synthetic_{mask_kind}"
        data[image_id] = {"masked": np.where(mask, np.nan, image), "mask": mask}
        manifest[image_id] = {"dataset": "synthetic", "mask_kind": mask_kind, "missing_fraction": float(mask.mean())}
    return image, data, manifest


def check_contract(predictions, image, data, label):
    """Check the output rules on the predictions returned by run_method."""
    for image_id, sample in data.items():
        mask = sample["mask"]
        mean = predictions[image_id]["mean"]
        std = predictions[image_id]["std"]
        where = f"{label} on {image_id}"
        assert mean.shape == image.shape, f"{where}: wrong mean shape"
        assert std.shape == image.shape, f"{where}: wrong std shape"
        assert np.isfinite(mean).all(), f"{where}: mean has NaN or inf"
        assert np.isfinite(std).all(), f"{where}: std has NaN or inf"
        assert np.array_equal(mean[~mask], image[~mask]), f"{where}: observed pixels changed"
        assert (std[mask] > 0).all(), f"{where}: std must be > 0 at missing pixels"
        assert (std[~mask] == 0).all(), f"{where}: std must be 0 at observed pixels"


def test_every_reconstruction_and_uq_pair_keeps_the_output_contract():
    image, data, manifest = make_dataset()
    infos = make_infos("synthetic", manifest)
    assert RECONSTRUCTORS, "no reconstruction methods are registered"
    assert UQ_METHODS, "no UQ methods are registered"

    for reconstructor_name, reconstruct in RECONSTRUCTORS.items():
        for uq_name, estimate_std in UQ_METHODS.items():
            label = f"{reconstructor_name}+{uq_name}"
            predictor = pair(reconstruct, estimate_std)
            predictions = run_method(predictor, data, infos, method_name=label)
            check_contract(predictions, image, data, label)


def training_samples(image, data, manifest):
    """Samples for trained methods: the synthetic images with their true values."""
    infos = make_infos("synthetic", manifest)
    return [
        Sample(masked_image=d["masked"], mask=d["mask"], info=infos[i], truth=image, eval_mask=d["mask"])
        for i, d in data.items()
    ]


def check_joint_method(predict, name):
    image, data, manifest = make_dataset()
    predictions = run_method(predict, data, make_infos("synthetic", manifest), method_name=name)
    check_contract(predictions, image, data, name)


def check_trained_method(method_class, name):
    image, data, manifest = make_dataset()
    model = method_class()  # the pipeline creates trained methods with no arguments
    model.fit(training_samples(image, data, manifest))
    predictions = run_method(model.predict, data, make_infos("synthetic", manifest), method_name=name)
    check_contract(predictions, image, data, name)


def test_every_joint_and_trained_method_keeps_the_output_contract():
    for name, predict in JOINT_METHODS.items():
        check_joint_method(predict, name)
    for name, method_class in TRAINED_METHODS.items():
        check_trained_method(method_class, name)


def test_every_available_ml_method_keeps_the_output_contract():
    # ML methods need trained weights that are not in git, so only the ones
    # whose weights are on this machine can be run.
    available = {
        name: predict
        for name, predict in ML_METHODS.items()
        if importlib.import_module(predict.__module__).is_available()
    }
    if not available:
        pytest.skip("no ML method has its trained weights on this machine")
    for name, predict in available.items():
        check_joint_method(predict, name)


def test_the_checks_work_for_a_dummy_joint_and_trained_method():
    # The registries may be empty, so prove the checks above with tiny dummies
    # written the way the templates describe.
    def dummy_predict(masked_image, mask, *, info):
        mean = np.where(mask, np.nanmean(masked_image), masked_image)
        return Prediction(mean=mean, std=np.ones(mask.shape))

    class DummyTrained:
        def fit(self, samples):
            self.fill_value = float(np.mean([np.nanmean(s.masked_image) for s in samples]))

        def predict(self, masked_image, mask, *, info):
            return Prediction(mean=np.full(mask.shape, self.fill_value), std=np.ones(mask.shape))

    check_joint_method(dummy_predict, "dummy_joint")
    check_trained_method(DummyTrained, "dummy_trained")


def test_calibration_samples_hide_the_values_to_predict():
    # Guards against leaking the answer: a method must see NaN at every pixel
    # it is scored on, and at the image's own missing pixels.
    image, data, manifest = make_dataset()
    samples, _ = make_self_supervised_samples(data, manifest, rng=np.random.default_rng(0), seed=0)
    assert samples, "no calibration samples were made"
    for sample in samples:
        assert np.isnan(sample.masked_image[sample.mask]).all()
        assert np.isfinite(sample.masked_image[~sample.mask]).all()
        assert sample.eval_mask.any() and not (sample.eval_mask & ~sample.mask).any()
        assert np.isfinite(sample.truth[sample.eval_mask]).all()
