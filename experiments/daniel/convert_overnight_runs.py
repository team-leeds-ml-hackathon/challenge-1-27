"""Combine overnight comparison runs into one trustfill.analysis run folder.

The 2026-12-17 topography comparison was run with the overnight script
(Code/trustfill-overnight/run_overnight.py), before its features moved into
trustfill.analysis.runner. This writes its results in the runner's format, so
notebooks/04_method_comparison.ipynb can load them:

    official_scores.csv     with a "model" column and "seconds" (from run.log)
    experiment_config.json  runtime_seconds, source runs
    local_scores.csv        the local check ("method" renamed "model")

Error maps are not copied (they contain ground truth); the notebook's MAPS_RUN
setting points at the overnight folder that has them.

Usage (repo root):
    python experiments/daniel/convert_overnight_runs.py notebooks/comparison_results/topography_2026-12-17 \
        results/overnight_20261217_135142 results/overnight_20261217_142418
"""

import json
import re
import sys
from pathlib import Path

import pandas as pd


def model_name(reconstructor, uq):
    """biharmonic + distance+cal -> biharmonic+distance; gp + gp+cal -> gp; unet + unet -> unet."""
    uq = uq.removesuffix("+cal")
    return reconstructor if uq == reconstructor else f"{reconstructor}+{uq}"


def main(out_dir, run_dirs):
    out_dir.mkdir(parents=True, exist_ok=True)
    scores, local, runtimes, configs = [], [], {}, []
    for run_dir in run_dirs:
        table = pd.read_csv(run_dir / "official_scores.csv")
        table.insert(0, "model", [model_name(r, u) for r, u in zip(table.reconstructor, table.uq)])
        # "<time>    <model>: predicted in <N> s" lines of run.log
        seconds = {}
        for line in (run_dir / "run.log").read_text(encoding="utf-8").splitlines():
            found = re.search(r"\s(\S+): predicted in (\d+) s", line)
            if found:
                seconds[found.group(1)] = float(found.group(2))
        table["seconds"] = table["model"].map(seconds)
        scores.append(table)
        for dataset in table["dataset"].unique():
            for model in table.loc[table.dataset == dataset, "model"].unique():
                runtimes[f"{dataset}/{model}"] = seconds.get(model)
        if (run_dir / "local_scores.csv").is_file():
            local.append(pd.read_csv(run_dir / "local_scores.csv").rename(columns={"method": "model"}))
        configs += sorted(run_dir.glob("run_config_*.json"))

    scores = pd.concat(scores, ignore_index=True)
    # Same columns as trustfill.analysis.runner.SCORE_COLUMNS
    columns = ["model", "dataset", "group", "n", "nrmse", "nmae", "psnr", "ssim", "pearson", "crps",
               "calib_error", "coverage_90", "unc_err_corr", "seconds"]
    scores[columns].to_csv(out_dir / "official_scores.csv", index=False)
    if local:
        pd.concat(local, ignore_index=True).to_csv(out_dir / "local_scores.csv", index=False)

    first = json.loads(configs[0].read_text(encoding="utf-8"))
    config = {
        "timestamp": out_dir.name,
        "git_commit": first["git_commit"],
        "models": list(dict.fromkeys(scores["model"])),
        "datasets": list(dict.fromkeys(scores["dataset"])),
        "use_calibration": True,
        "base_seed": first["base_seed"],
        "maps_per_group": first["maps_per_group"],
        "runtime_seconds": runtimes,
        "failed": {},
        "source": "converted by experiments/daniel/convert_overnight_runs.py from "
                  + ", ".join(run_dir.name for run_dir in run_dirs),
    }
    (out_dir / "experiment_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"{len(config['models'])} models written to {out_dir}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]])
