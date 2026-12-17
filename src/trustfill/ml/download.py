"""Download the trained models' weights from the team's Hugging Face repository.

The weights are never committed to git. They live in one public model
repository, one folder per model:

    https://huggingface.co/team-leeds-ml-hackathon/trustfill-unets

``download_weights()`` copies every missing weights file to where the ML
methods look for it (the U-Nets' ``unet_implementations/models/<name>/`` and
U-FRIN's ``results/ufrin/cpu_seed0/``). Files already on this machine are left
alone, so it is quick to call at the start of a notebook or script.
From a terminal, at the repository root:

    python -m trustfill.ml.download

Nothing is downloaded on import, and the tests never call it.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from ..data import REPO_ROOT
from .ufrin import RUN_DIR as UFRIN_RUN_DIR

HF_REPO = "team-leeds-ml-hackathon/trustfill-unets"
UNET_MODELS_DIR = REPO_ROOT / "unet_implementations" / "models"

# The U-Nets on the hub: only model.pt is downloaded (calibration.json is in git).
UNETS = [
    "residual_learning_unet_crps",
    "residual_learning_unet_avg",
    "residual_learning_unet_150ep",
    "residual_learning_unet_150ep_avg",
    "residual_learning_unet_extra_data",
    "residual_learning_unet_extra_data_avg",
    "residual_learning_unet_synthetic_data",
    "residual_learning_unet_synthetic_data_avg",
]
UFRIN_FILES = ["best.pt", "run_config.json", "target_calibration.json"]


def files_to_fetch() -> list[tuple[str, Path]]:
    """Every (file in the hub repository, where it goes on this machine) pair."""
    pairs = [(f"{name}/model.pt", UNET_MODELS_DIR / name / "model.pt") for name in UNETS]
    pairs += [(f"ufrin/{name}", UFRIN_RUN_DIR / name) for name in UFRIN_FILES]
    return pairs


def download_weights() -> list[str]:
    """Download every missing weights file; return the names of the files downloaded.

    A file that can't be downloaded (no internet, or not on the hub yet) is
    reported and skipped: that method then shows as unavailable, as before.
    """
    from huggingface_hub import hf_hub_download  # only needed here

    downloaded = []
    for hub_file, target in files_to_fetch():
        if target.is_file():
            continue
        try:
            cached = hf_hub_download(repo_id=HF_REPO, filename=hub_file)
        except Exception as error:  # network errors and missing files come in many types
            print(f"could not download {hub_file}: {type(error).__name__}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(cached, target)
        downloaded.append(hub_file)
        print(f"downloaded {hub_file} -> {target}")
    return downloaded


if __name__ == "__main__":
    new = download_weights()
    print(f"{len(new)} file(s) downloaded; the rest were already here.")
