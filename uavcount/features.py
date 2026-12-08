"""Turning the detector's saved boxes into numbers that describe each image.

scripts/detect.py saves raw boxes. A model cannot learn from a variable-length
list of boxes, so this file summarises each image as one fixed row of numbers
("features"): how many boxes of each class at each confidence level, how big
the boxes are, and so on. scripts/count.py learns from these rows.
"""
import os

import numpy as np
import pandas as pd

from . import paths

# The six detector classes kept by scripts/detect.py, by their number in the
# detector's class list.
CLASS_NAMES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# Confidence levels at which boxes are counted.
THRESHOLDS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

# Size statistics only use boxes the detector is reasonably sure about.
SIZE_CONFIDENCE = 0.15


def available_runs() -> list[str]:
    """Names of the detection runs saved in outputs/detections, in alphabetical order."""
    return sorted(file.name.removesuffix("_images.csv") for file in paths.DETECTIONS.glob("*_images.csv"))


def runs_label(runs: list[str]) -> str:
    """A short label for a set of runs, e.g. yolo26x_1920+2880+3840.

    The part all run names start with is written only once.
    """
    shared = os.path.commonprefix(runs) if len(runs) > 1 else ""
    return shared + "+".join(run[len(shared):] for run in runs)


def load_detections(run: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read one detection run saved by scripts/detect.py.

    Returns two tables: images (one row per image) and boxes (one row per box).
    Repeated rows are dropped; they can only appear if a run was interrupted
    at exactly the wrong moment and then resumed.
    """
    images_file = paths.DETECTIONS / f"{run}_images.csv"
    if not images_file.exists():
        raise FileNotFoundError(f"{images_file} is missing. Run scripts/detect.py first.")
    images = pd.read_csv(images_file).drop_duplicates("Image").reset_index(drop=True)
    boxes = pd.read_csv(paths.DETECTIONS / f"{run}_boxes.csv.gz").drop_duplicates().reset_index(drop=True)
    boxes["name"] = boxes["cls"].map(CLASS_NAMES)
    return images, boxes


def build_features(images: pd.DataFrame, boxes: pd.DataFrame) -> pd.DataFrame:
    """One row per image, describing what the detector saw in it.

    Columns:
      n_<class>_<level>   number of boxes of that class at or above that confidence
      sum_<class>         the confidences of that class added up (a "soft" count)
      size_*, rel_*       how big the boxes are, in pixels and relative to the image.
                          Small boxes mean the drone was high up, where the
                          detector misses more, so the correction should be larger.
      conf_med_*          the typical confidence of the boxes
      area_frac           share of the image covered by boxes
      width, height       the image size

    Where an image has no boxes of a class, its size columns are left empty.
    """
    names = list(CLASS_NAMES.values())
    index = pd.Index(images["Image"], name="Image")
    columns = {}

    # Counts of each class at each confidence level.
    for level in THRESHOLDS:
        counts = boxes[boxes["conf"] >= level].groupby(["Image", "name"]).size().unstack(fill_value=0)
        for name in names:
            column = counts[name] if name in counts else pd.Series(0, index=index)
            columns[f"n_{name}_{level}"] = column.reindex(index, fill_value=0)

    # Soft counts: every box contributes its confidence.
    sums = boxes.groupby(["Image", "name"])["conf"].sum().unstack(fill_value=0.0)
    for name in names:
        column = sums[name] if name in sums else pd.Series(0.0, index=index)
        columns[f"sum_{name}"] = column.reindex(index, fill_value=0.0)

    # Box sizes.
    sized = boxes[boxes["conf"] >= SIZE_CONFIDENCE].merge(images[["Image", "width", "height"]], on="Image")
    box_area = (sized["x2"] - sized["x1"]) * (sized["y2"] - sized["y1"])
    image_area = sized["width"] * sized["height"]
    sized = sized.assign(size=np.sqrt(box_area), rel=np.sqrt(box_area / image_area), area=box_area / image_area)
    for name in ["person", "car"]:
        grouped = sized[sized["name"] == name].groupby("Image")
        columns[f"size_med_{name}"] = grouped["size"].median().reindex(index)
        columns[f"size_p10_{name}"] = grouped["size"].quantile(0.1).reindex(index)
        columns[f"size_p90_{name}"] = grouped["size"].quantile(0.9).reindex(index)
        columns[f"rel_med_{name}"] = grouped["rel"].median().reindex(index)
        columns[f"conf_med_{name}"] = grouped["conf"].median().reindex(index)
    grouped = sized.groupby("Image")
    columns["size_med_all"] = grouped["size"].median().reindex(index)
    columns["rel_med_all"] = grouped["rel"].median().reindex(index)
    columns["area_frac"] = grouped["area"].sum().reindex(index, fill_value=0.0)

    # Image size.
    sizes = images.set_index("Image")
    columns["width"] = sizes["width"].reindex(index)
    columns["height"] = sizes["height"].reindex(index)

    return pd.DataFrame(columns, index=index)


def features_for_runs(runs: list[str]) -> pd.DataFrame:
    """Features from one or more detection runs, side by side.

    With several runs, each column name is prefixed by its run, and only
    images present in every run are kept.
    """
    tables = []
    for run in runs:
        images, boxes = load_detections(run)
        table = build_features(images, boxes)
        if len(runs) > 1:
            table = table.add_prefix(f"{run}:")
        tables.append(table)
    return pd.concat(tables, axis=1, join="inner")
