r"""Step 4: turn the detector's boxes into the two counts, and score the result.

The detector alone is a poor counter. It was never trained on drone images,
so it misses many small objects, it has no "van" class (vans are not vehicles
in this competition, but the detector calls them cars or trucks), and nobody
knows in advance which confidence level gives the right count.

So we learn the correction from the 6,471 training images, whose true counts
we know. Three methods are compared, all scored on the same 5 grouped folds:

  1. Median baseline: the same answer for every image (from step 2).
  2. Boxes above one confidence level: count car + truck + bus boxes for
     vehicles and person boxes for people. The only thing learned is the
     confidence level.
  3. Learned correction: a gradient-boosting model reads about 90 numbers
     describing the image's boxes (see uavcount/features.py) and predicts
     each count. It is trained to minimise absolute error, which is exactly
     what the competition scores.

Gradient boosting builds many small decision trees one after another; each
new tree corrects the mistakes the earlier ones still make.

Output: outputs/<name>_report.txt              the comparison table
        outputs/predictions/<name>_oof.csv     predictions for the training images,
                                               each made by a model that never saw
                                               that image's fold ("out of fold")
        outputs/predictions/<name>_test.csv    predictions for the test images
        outputs/submissions/<name>.csv         the same, in Kaggle's format

By default every detection run found in outputs/detections is used; the model
then sees the boxes from all image sizes side by side. --runs picks specific ones.

Run:    .venv\Scripts\python.exe scripts\count.py
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from uavcount import paths
from uavcount.data import TARGETS, load_folds, load_test_images
from uavcount.features import THRESHOLDS, available_runs, features_for_runs, runs_label
from uavcount.scoring import mae_report, write_submission

# Which detector classes are counted for each target by the simple method.
SIMPLE_CLASSES = {"vehicles": ["car", "truck", "bus"], "people": ["person"]}


def make_model() -> HistGradientBoostingRegressor:
    """The learned correction: gradient boosting trained on absolute error."""
    return HistGradientBoostingRegressor(
        loss="absolute_error",   # the competition's metric
        max_iter=400,            # number of small trees
        learning_rate=0.05,      # how much each tree is allowed to change the answer
        min_samples_leaf=40,     # every rule must be backed by at least 40 images
        random_state=0,          # same result on every run
    )


def simple_count(features: pd.DataFrame, target: str, level: float, prefix: str) -> pd.Series:
    """Number of boxes of the target's classes at or above one confidence level."""
    return sum(features[f"{prefix}n_{name}_{level}"] for name in SIMPLE_CLASSES[target])


def as_table(images, values: dict) -> pd.DataFrame:
    """Predictions as a table with the columns Image, vehicles, people."""
    return pd.DataFrame({"Image": list(images), **{target: np.asarray(values[target]) for target in TARGETS}})


def main() -> None:
    parser = argparse.ArgumentParser(description="Turn detector boxes into counts and score them.")
    parser.add_argument("--runs", nargs="+", default=None,
                        help="detection runs to use (default: every run found in outputs/detections)")
    parser.add_argument("--name", default="", help="name for the output files")
    args = parser.parse_args()
    runs = args.runs or available_runs()
    if not runs:
        raise SystemExit("No detection runs found. Run scripts/detect.py first.")
    name = args.name or "count_" + runs_label(runs)   # e.g. count_yolo26x_1920+2880+3840
    prefix = f"{runs[0]}:" if len(runs) > 1 else ""   # the simple method uses the first run

    folds = load_folds()
    features = features_for_runs(runs)
    missing = set(folds["Image"]) - set(features.index)
    if missing:
        raise RuntimeError(f"{len(missing)} training images have no detections. Finish scripts/detect.py first.")
    train_x = features.loc[folds["Image"]]

    # Out-of-fold predictions: every training image is predicted by a model
    # (or a setting) chosen without looking at that image's fold.
    oof = {method: {target: np.zeros(len(folds)) for target in TARGETS} for method in ("median", "simple", "learned")}
    chosen_levels = []
    for fold in sorted(folds["fold"].unique()):
        fit = (folds["fold"] != fold).to_numpy()
        test = ~fit
        for target in TARGETS:
            truth_fit = folds.loc[fit, target].to_numpy()

            oof["median"][target][test] = np.median(truth_fit)

            # Simple method: keep the confidence level with the smallest error on the fit folds.
            def error_at(level: float) -> float:
                return np.abs(simple_count(train_x, target, level, prefix).to_numpy()[fit] - truth_fit).mean()
            best_level = min(THRESHOLDS, key=error_at)
            chosen_levels.append({"fold": int(fold), "target": target, "level": best_level})
            oof["simple"][target][test] = simple_count(train_x, target, best_level, prefix).to_numpy()[test]

            # Learned correction.
            model = make_model().fit(train_x[fit], truth_fit)
            oof["learned"][target][test] = np.rint(np.clip(model.predict(train_x[test]), 0, None))

    # Score every method on every fold, then average over the folds.
    labels = {"median": "Median baseline (ignores the image)",
              "simple": "Boxes above one confidence level",
              "learned": "Learned correction (gradient boosting)"}
    summary_rows, learned_rows = [], []
    for method, label in labels.items():
        per_fold = []
        for fold in sorted(folds["fold"].unique()):
            rows = (folds["fold"] == fold).to_numpy()
            predicted = as_table(folds.loc[rows, "Image"], {t: oof[method][t][rows] for t in TARGETS})
            scores = mae_report(folds[rows], predicted)
            per_fold.append(scores)
            if method == "learned":
                learned_rows.append({"fold": int(fold), **scores})
        average = pd.DataFrame(per_fold).mean()
        summary_rows.append({"method": label, **average.to_dict()})
    summary = pd.DataFrame(summary_rows).set_index("method").round(2)
    learned_by_fold = pd.DataFrame(learned_rows).set_index("fold").round(2)
    levels = pd.DataFrame(chosen_levels).pivot(index="fold", columns="target", values="level")

    # Final models: trained on ALL training images, used for the test images.
    test_images = load_test_images()
    have_boxes = [image for image in test_images if image in features.index]
    final = {}
    for target in TARGETS:
        model = make_model().fit(train_x, folds[target])
        final[target] = np.rint(np.clip(model.predict(features.loc[have_boxes]), 0, None))
    test_predictions = as_table(have_boxes, final)

    # Test images that are not released yet get the training median for now.
    not_released = [image for image in test_images if image not in features.index]
    medians = {target: float(folds[target].median()) for target in TARGETS}
    placeholders = as_table(not_released, {t: np.full(len(not_released), medians[t]) for t in TARGETS})
    out_file = write_submission(pd.concat([test_predictions, placeholders], ignore_index=True), name)

    predictions_folder = paths.OUTPUTS / "predictions"
    predictions_folder.mkdir(parents=True, exist_ok=True)
    as_table(folds["Image"], oof["learned"]).astype({t: int for t in TARGETS}).to_csv(predictions_folder / f"{name}_oof.csv", index=False)
    test_predictions.astype({t: int for t in TARGETS}).to_csv(predictions_folder / f"{name}_test.csv", index=False)

    report = "\n".join([
        f"Counting from detector boxes. Detection runs used: {', '.join(runs)}",
        f"{features.shape[1]} numbers describe each image.",
        "Scored with mean absolute error (MAE) on 5 grouped folds; lower is better.",
        "",
        summary.to_string(),
        "",
        "Learned correction, fold by fold:",
        learned_by_fold.to_string(),
        "",
        "Confidence level picked by the simple method in each fold:",
        levels.to_string(),
        "",
        f"Test images: {len(have_boxes)} predicted from their boxes; {len(not_released)} are not released yet and",
        f"hold the training medians ({medians['vehicles']:.0f} vehicles, {medians['people']:.0f} people) as placeholders.",
        "",
    ])
    (paths.OUTPUTS / f"{name}_report.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"Submission saved to {out_file}")


if __name__ == "__main__":
    main()
