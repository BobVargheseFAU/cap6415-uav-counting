r"""Step 6: average the two models' predictions. This is the final answer.

Steps 4 and 5 turn the same detector boxes into counts in two different ways:

  step 4 (scripts/count.py)       looks at per-image totals and corrects them
                                  with gradient boosting
  step 5 (scripts/boxweights.py)  weighs every box on its own with a small
                                  neural network and adds the weights up

They make partly different mistakes, so their plain average is more accurate
than either one alone. No weighting is tuned: each model simply gets half.

The comparison is scored on the same 5 grouped folds, using the out-of-fold
predictions the two steps saved.

Output: outputs/blend_report.txt
        outputs/predictions/blend_oof.csv
        outputs/predictions/blend_test.csv
        outputs/submissions/blend.csv       the file to submit

Run:    .venv\Scripts\python.exe scripts\blend.py
"""
import pandas as pd

from uavcount import paths
from uavcount.data import TARGETS, load_folds
from uavcount.features import available_runs, runs_label
from uavcount.scoring import add_placeholders, mae_report, write_submission


def load_predictions(model: str, part: str, images: pd.Series) -> pd.DataFrame:
    """One model's saved predictions ("oof" or "test"), put in the order of `images`."""
    file = paths.OUTPUTS / "predictions" / f"{model}_{part}.csv"
    if not file.exists():
        raise SystemExit(f"{file} is missing. Run that model's script first.")
    table = pd.read_csv(file).set_index("Image")
    missing = set(images) - set(table.index)
    if missing:
        raise SystemExit(f"{file} lacks {len(missing)} images. Run that model's script again.")
    return table.loc[images, TARGETS].reset_index()


def main() -> None:
    folds = load_folds()
    models = {
        "Gradient boosting (step 4)": "count_" + runs_label(available_runs()),
        "Box weights (step 5)": "boxweights",
    }

    def score(predictions: pd.DataFrame) -> dict:
        """Average over the folds of the MAE within each fold, on rounded predictions."""
        per_fold = [mae_report(folds[folds["fold"] == fold], predictions[folds["fold"] == fold].round())
                    for fold in sorted(folds["fold"].unique())]
        return pd.DataFrame(per_fold).mean().to_dict()

    # Training images: compare each model with their average.
    oof = {label: load_predictions(model, "oof", folds["Image"]) for label, model in models.items()}
    blend_oof = oof[next(iter(oof))][["Image"]].copy()
    for target in TARGETS:
        blend_oof[target] = sum(table[target] for table in oof.values()) / len(oof)
    summary = pd.DataFrame({**{label: score(table) for label, table in oof.items()},
                            "Average of the two (step 6)": score(blend_oof)}).T.round(2)

    # Test images: average the two models' predictions.
    first_test = pd.read_csv(paths.OUTPUTS / "predictions" / f"{next(iter(models.values()))}_test.csv")
    test = {label: load_predictions(model, "test", first_test["Image"]) for label, model in models.items()}
    blend_test = first_test[["Image"]].copy()
    for target in TARGETS:
        blend_test[target] = sum(table[target] for table in test.values()) / len(test)

    medians = {target: float(folds[target].median()) for target in TARGETS}
    complete, n_placeholders = add_placeholders(blend_test, medians)
    out_file = write_submission(complete, "blend")

    blend_oof.round(2).to_csv(paths.OUTPUTS / "predictions" / "blend_oof.csv", index=False)
    blend_test.round(2).to_csv(paths.OUTPUTS / "predictions" / "blend_test.csv", index=False)

    report = "\n".join([
        "Final answer: the average of the two models.",
        "Scored with mean absolute error (MAE) on 5 grouped folds; lower is better.",
        "",
        summary.to_string(),
        "",
        f"Test images: {len(blend_test)} predicted; {n_placeholders} are not released yet and hold the",
        f"training medians ({medians['vehicles']:.0f} vehicles, {medians['people']:.0f} people) as placeholders.",
        "",
    ])
    (paths.OUTPUTS / "blend_report.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"Submission saved to {out_file}")


if __name__ == "__main__":
    main()
