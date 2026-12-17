"""Tests for trustfill.analysis: model names, the scoring loop and the ratio tables (no real server)."""

import numpy as np
import pandas as pd
import pytest

from trustfill.analysis import runner
from trustfill.analysis.tables import best_by_group, metric_errors, ranking, ratios_to_reference, speed_table
from trustfill.interface import MASK_KINDS
from trustfill.scoring import OFFICIAL_METRICS


def fake_metrics(error: float) -> dict:
    """Server-style metrics for a model whose every error is about `error`."""
    return {"nrmse": error, "nmae": error, "psnr": -20 * np.log10(error), "ssim": 1 - error,
            "pearson": 1 - error, "crps": error, "calib_error": error, "coverage_90": 0.90 - error,
            "unc_err_corr": 1 - error, "n": 3}


def test_resolve_model_names():
    model = runner.resolve_model("biharmonic+distance")
    assert (model.reconstructor, model.uq, model.is_calibrated) == ("biharmonic", "distance+cal", True)
    assert runner.resolve_model("biharmonic+distance", use_calibration=False).uq == "distance"
    assert runner.resolve_model("gp").is_calibrated
    with pytest.raises(ValueError, match="Unknown model"):
        runner.resolve_model("no_such_model")
    with pytest.raises(ValueError, match="Unknown pair"):
        runner.resolve_model("biharmonic+no_such_uq")


def test_metric_errors_point_the_same_way():
    errors = metric_errors(pd.DataFrame([fake_metrics(0.2)]))
    assert np.allclose(errors[OFFICIAL_METRICS].to_numpy(), 0.2)


def test_ratios_and_ranking():
    rows = []
    for model, error in [("ref", 0.2), ("better", 0.1)]:
        for group in [*MASK_KINDS, "overall"]:
            rows.append({"model": model, "dataset": "topography", "group": group, **fake_metrics(error)})
    ratios = ratios_to_reference(pd.DataFrame(rows), "ref")
    assert np.allclose(ratios.loc[ratios["model"] == "ref", "score"], 1.0)
    assert np.allclose(ratios.loc[ratios["model"] == "better", "score"], 0.5)
    assert list(ranking(ratios).index) == ["better", "ref"]


def test_best_by_group_and_speed_table():
    rows = []
    for model, error in [("biharmonic+baseline", 0.2), ("gp", 0.1)]:
        for group in [*MASK_KINDS, "overall"]:
            rows.append({"model": model, "dataset": "topography", "group": group, **fake_metrics(error),
                         "seconds": 30.0})
    scores = pd.DataFrame(rows)
    best = best_by_group(scores, "topography")
    assert best.loc["overall", "best mean + std (crps)"].startswith("gp ")
    speed = speed_table(scores, "topography")
    assert list(speed.index) == ["gp", "biharmonic+baseline"]
    assert speed.loc["gp", "seconds per image"] == 10.0   # 30 s over n = 3 images


def test_all_pairs_are_every_combination():
    from trustfill import RECONSTRUCTORS, UQ_METHODS
    assert len(set(runner.all_pairs())) == len(RECONSTRUCTORS) * len(UQ_METHODS)


def test_score_models_saves_scores_and_skips_a_failing_model(monkeypatch, tmp_path):
    size = 16
    mask = np.zeros((size, size), dtype=bool)
    mask[4:8, 4:8] = True
    rng = np.random.default_rng(0)
    data = {f"img{i}": {"masked": np.where(mask, np.nan, rng.normal(size=(size, size))), "mask": mask}
            for i in range(2)}
    manifest = {sid: {"mask_type": "blobs", "missing_fraction": float(mask.mean())} for sid in data}

    calls = []

    def fake_score(predictions, dataset, *, maps_per_group):
        assert maps_per_group == 0   # no error maps unless asked for (they hold ground truth)
        calls.append(dataset)
        return {"overall": fake_metrics(0.1), "by_group": {"blobs": fake_metrics(0.1)}}

    def broken(masked_image, mask, *, info):
        raise RuntimeError("boom")

    good = runner.resolve_model("biharmonic+baseline")
    monkeypatch.setattr(runner, "resolve_model", lambda name, use_calibration: (
        runner.Model(name, broken, name, name, False) if name == "broken" else good))
    monkeypatch.setattr(runner, "load_dataset", lambda dataset, data_dir: (data, manifest))
    monkeypatch.setattr(runner, "make_infos", lambda dataset, manifest, seed: {
        sid: _info(sid, mask) for sid in data})
    monkeypatch.setattr(runner, "score_official", fake_score)
    monkeypatch.setattr(runner, "DATA_DIR", tmp_path)
    (tmp_path / "topography.npz").touch()

    scores, run_dir = runner.score_models(["biharmonic+baseline", "broken"], ["topography"], results_dir=tmp_path)

    assert set(scores["model"]) == {"biharmonic+baseline"}
    assert set(scores["group"]) == {"overall", "blobs"}
    assert runner.load_scores(run_dir).shape == scores.shape
    assert runner.latest_run_dir(tmp_path) == run_dir
    assert scores["seconds"].notna().all()

    # Carrying on in the same folder skips what is already scored.
    scores_again, _ = runner.score_models(["biharmonic+baseline"], ["topography"], run_dir=run_dir)
    assert len(calls) == 1
    assert scores_again.shape == scores.shape


def _info(image_id, mask):
    from trustfill.interface import ImageInfo
    return ImageInfo(dataset="topography", image_id=image_id, mask_kind="blobs",
                     missing_fraction=float(mask.mean()), seed=0)
