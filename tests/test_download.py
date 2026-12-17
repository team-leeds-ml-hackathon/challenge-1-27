"""Guard the weights download list (no network: nothing is downloaded here)."""

from trustfill import ML_METHODS
from trustfill.ml.download import UNET_MODELS_DIR, UNETS, files_to_fetch


def test_every_listed_unet_is_registered_and_has_its_calibration_in_git() -> None:
    for name in UNETS:
        assert name in ML_METHODS, name
        assert (UNET_MODELS_DIR / name / "calibration.json").is_file(), name


def test_files_to_fetch_lists_each_unet_and_ufrin() -> None:
    hub_files = [hub_file for hub_file, _ in files_to_fetch()]
    assert len(hub_files) == len(set(hub_files))
    assert "ufrin/best.pt" in hub_files
    assert all(f"{name}/model.pt" in hub_files for name in UNETS)
