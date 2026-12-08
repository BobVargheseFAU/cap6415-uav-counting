"""Scoring predictions the way the competition does, and writing submission files."""
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths
from .data import TARGETS


def mae_report(truth: pd.DataFrame, predicted: pd.DataFrame) -> dict[str, float]:
    """Mean absolute error for each target, and overall.

    MAE is the average size of the miss: predicting 12 vehicles when there
    are 15 is an error of 3. Kaggle reports one number covering both
    columns. We assume it is the average of the two column errors, which is
    the usual definition; our first real submission will confirm it.

    Both tables must list the same images in the same order.
    """
    if list(truth["Image"]) != list(predicted["Image"]):
        raise ValueError("truth and predicted must list the same images in the same order")
    report = {}
    for target in TARGETS:
        misses = np.abs(truth[target].to_numpy(float) - predicted[target].to_numpy(float))
        report[target] = float(misses.mean())
    report["overall"] = float(np.mean([report[target] for target in TARGETS]))
    return report


def add_placeholders(predictions: pd.DataFrame, fallback: dict[str, float]) -> tuple[pd.DataFrame, int]:
    """Give every test image without a prediction the fallback counts.

    The final test images are only released on the last day. Until then they
    cannot be predicted, but Kaggle still wants a row for each of them.
    Returns the completed table and the number of placeholder rows added.
    """
    wanted = pd.read_csv(paths.SAMPLE_CSV)["Image"]
    missing = wanted[~wanted.isin(predictions["Image"])]
    placeholders = pd.DataFrame({"Image": missing.to_list(), **{target: fallback[target] for target in TARGETS}})
    return pd.concat([predictions[["Image", *TARGETS]], placeholders], ignore_index=True), len(missing)


def write_submission(predictions: pd.DataFrame, name: str) -> Path:
    """Write predictions to outputs/submissions/<name>.csv in Kaggle's format.

    `predictions` needs the columns Image, vehicles, people. The file is
    built from sample-solution.csv, so its rows and their order are always
    exactly what Kaggle expects. Anything Kaggle would reject, or that is
    plainly wrong, stops here with an error instead of costing a submission.
    """
    sample = pd.read_csv(paths.SAMPLE_CSV)

    if predictions["Image"].duplicated().any():
        raise ValueError("some images appear more than once in the predictions")
    missing = set(sample["Image"]) - set(predictions["Image"])
    if missing:
        raise ValueError(f"{len(missing)} test images have no prediction, e.g. {sorted(missing)[:3]}")

    # Take the images in sample-solution order and attach our numbers to them.
    result = sample[["Image"]].merge(predictions[["Image", *TARGETS]], on="Image", how="left")
    values = result[TARGETS].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("predictions contain empty or infinite values")
    if (values < 0).any():
        raise ValueError("predictions contain negative counts")

    # Counts are whole numbers, so round to the nearest one.
    result[TARGETS] = np.rint(values).astype(int)

    if list(result.columns) != list(sample.columns) or len(result) != len(sample):
        raise ValueError("the file would not match sample-solution.csv")

    paths.SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    out_file = paths.SUBMISSIONS / f"{name}.csv"
    result.to_csv(out_file, index=False)
    return out_file
