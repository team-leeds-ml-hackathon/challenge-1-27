"""Held-out acquisition-group diagnostics for fixed fusion weights.

This reads the already-computed fusion rows and the harmonic-fill supplement.
It does not run U-FRIN or train anything.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def _group_holdout_ufrin_b0(fusion: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for corpus, frame in fusion.groupby("corpus"):
        frame = frame.copy()
        frame["cutoff_depth"] = frame["cutoff_depth"].astype("object")
        frame["cutoff_depth"] = frame["cutoff_depth"].where(
            frame["cutoff_depth"].notna(), ""
        )
        specs: list[tuple[str, str, pd.DataFrame]] = []
        for kind in sorted(frame.mask_kind.unique()):
            if kind != "cutoff":
                specs.append(("mask_kind", kind, frame[frame.mask_kind == kind]))
        cutoff = frame[frame.mask_kind == "cutoff"]
        if not cutoff.empty:
            specs.append(("mask_kind", "cutoff", cutoff))
            for depth, part in cutoff.groupby("cutoff_depth"):
                specs.append(("cutoff_depth", str(depth), part))
        for category_type, category, part in specs:
            for heldout in sorted(part.group.unique()):
                train = part[part.group != heldout]
                test = part[part.group == heldout]
                if train.empty or test.empty:
                    continue
                weight = float(train.groupby("weight").nrmse.mean().idxmin())
                rows.append(
                    {
                        "corpus": corpus,
                        "pair": "UFRIN-B0",
                        "category_type": category_type,
                        "category": category,
                        "heldout_group": heldout,
                        "selected_weight": weight,
                        "test_nrmse": float(test[test.weight == weight].nrmse.mean()),
                        "ufrin_nrmse": float(test[test.weight == 1.0].nrmse.mean()),
                        "other_nrmse": float(test[test.weight == 0.0].nrmse.mean()),
                    }
                )
    return rows


def _group_holdout_cutoff(raw: pd.DataFrame) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for corpus, frame in raw[raw.analysis != "candidate"].groupby("corpus"):
        for pair, pair_frame in frame.groupby("analysis"):
            other = pair.split("-")[1]
            if corpus == "external":
                specs = [
                    ("cutoff_depth", str(depth), part)
                    for depth, part in pair_frame.groupby("cutoff_depth")
                ]
            else:
                specs = [("mask_kind", "cutoff", pair_frame)]
            for category_type, category, part in specs:
                for heldout in sorted(part.group.unique()):
                    train = part[part.group != heldout]
                    test = part[part.group == heldout]
                    if train.empty or test.empty:
                        continue
                    weight = float(train.groupby("weight").nrmse.mean().idxmin())
                    rows.append(
                        {
                            "corpus": corpus,
                            "pair": pair,
                            "category_type": category_type,
                            "category": category,
                            "heldout_group": heldout,
                            "selected_weight": weight,
                            "test_nrmse": float(test[test.weight == weight].nrmse.mean()),
                            "ufrin_nrmse": float(test[test.weight == 1.0].nrmse.mean()),
                            "other_nrmse": float(test[test.weight == 0.0].nrmse.mean()),
                        }
                    )
    return rows


def run(out_dir: str | Path = "results/ufrin/reliability") -> dict[str, object]:
    root = Path(out_dir)
    fusion = pd.read_csv(root / "fusion_rows.csv")
    raw = pd.read_csv(root / "cutoff_harmonic_supplement_rows.csv")
    rows = _group_holdout_ufrin_b0(fusion) + _group_holdout_cutoff(raw)
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "fusion_group_cv.csv", index=False)
    return {"rows": len(frame), "output": str(root / "fusion_group_cv.csv")}


if __name__ == "__main__":
    print(run())
