"""Merging the boxes of several detection runs, and describing each merged box.

Every detection run (one image size) produces its own list of boxes, and the
same car is usually found by several runs. This file merges them: boxes of
the same kind that overlap enough are treated as one object, and we keep how
confident each run was about it. Each merged box is then described by a row
of numbers, which scripts/boxweights.py learns from.
"""
import numpy as np
import pandas as pd
import torch
from torchvision.ops import box_iou

from .features import CLASS_NAMES, load_detections

# Classes the detector mixes up with one another are merged as one kind:
# a car in one run may be called a truck in another, but never a person.
KINDS = ["person", "two_wheeler", "motor_vehicle"]
KIND_OF = {"person": 0, "bicycle": 1, "motorcycle": 1, "car": 2, "bus": 2, "truck": 2}

# Two boxes of the same kind are the same object if they overlap at least
# this much (intersection area divided by union area).
MERGE_OVERLAP = 0.5


def merge_runs(runs: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Merge the boxes of several detection runs into one list per image.

    Returns two tables:
      images   one row per image: Image, split, width, height
      boxes    one row per merged box, sorted by image:
                 Image, name, kind      class and kind of its most confident member
                 x1, y1, x2, y2         corners of its most confident member
                 conf_<run>             that run's confidence in it (0 if the run missed it)
                 vote_<class>           the members' confidences added up per class
    """
    parts = []
    images = None
    for run in runs:
        run_images, run_boxes = load_detections(run)
        parts.append(run_boxes.assign(run=run))
        images = run_images if images is None else images
    everything = pd.concat(parts, ignore_index=True)
    everything["kind"] = everything["name"].map(KIND_OF)
    # Most confident first, so each merged box is built around its best member.
    everything = everything.sort_values(["Image", "conf"], ascending=[True, False], kind="stable")

    class_names = list(CLASS_NAMES.values())
    run_position = {run: i for i, run in enumerate(runs)}
    class_position = {name: i for i, name in enumerate(class_names)}

    rows = []
    for image, group in everything.groupby("Image", sort=False):
        corners = group[["x1", "y1", "x2", "y2"]].to_numpy(np.float32)
        conf = group["conf"].to_numpy()
        kind = group["kind"].to_numpy()
        names = group["name"].to_numpy()
        run_of = group["run"].map(run_position).to_numpy()

        overlap = box_iou(torch.from_numpy(corners), torch.from_numpy(corners)).numpy()
        same_object = (overlap >= MERGE_OVERLAP) & (kind[:, None] == kind[None, :])

        taken = np.zeros(len(group), dtype=bool)
        for i in range(len(group)):
            if taken[i]:
                continue
            members = np.flatnonzero(same_object[i] & ~taken)
            taken[members] = True
            run_conf = np.zeros(len(runs))
            votes = np.zeros(len(class_names))
            for member in members:
                run_conf[run_of[member]] = max(run_conf[run_of[member]], conf[member])
                votes[class_position[names[member]]] += conf[member]
            rows.append((image, names[i], kind[i], *corners[i], *run_conf, *votes))

    columns = (["Image", "name", "kind", "x1", "y1", "x2", "y2"]
               + [f"conf_{run}" for run in runs] + [f"vote_{name}" for name in class_names])
    boxes = pd.DataFrame(rows, columns=columns)
    return images[["Image", "split", "width", "height"]].reset_index(drop=True), boxes


def describe_boxes(boxes: pd.DataFrame, images: pd.DataFrame, runs: list[str]) -> pd.DataFrame:
    """One row of numbers per merged box, in the same order as `boxes`.

    What the numbers say about a box:
      kind_*, class_*        what the detector thinks it is
      conf_*, found_*        how sure each run was, and whether it found the box at all
      conf_max, conf_mean, runs_found
      share_*                how the runs' votes split between the classes
                             (a "car" that some runs call a truck may be a van)
      log_w, log_h, log_aspect, log_rel
                             its size and shape; log_rel is its size relative to the image
      cx, cy                 where it sits in the image (0 to 1). Far-away objects sit
                             near the top of a tilted view.
      log_long_side          the image's size
      image_log_boxes, image_med_rel, rel_to_image_med
                             how many boxes the image has, their typical size, and how
                             this box compares to that
      log_neighbours         how many boxes of the same kind are close by (crowding)
    """
    class_names = list(CLASS_NAMES.values())
    sized = boxes.merge(images[["Image", "width", "height"]], on="Image", how="left")
    width = (sized["x2"] - sized["x1"]).clip(lower=1.0)
    height = (sized["y2"] - sized["y1"]).clip(lower=1.0)
    image_area = sized["width"] * sized["height"]

    out = pd.DataFrame(index=boxes.index)
    for i, kind in enumerate(KINDS):
        out[f"kind_{kind}"] = (boxes["kind"] == i).astype(float)
    for name in class_names:
        out[f"class_{name}"] = (boxes["name"] == name).astype(float)

    conf = boxes[[f"conf_{run}" for run in runs]]
    for run in runs:
        out[f"conf_{run}"] = boxes[f"conf_{run}"]
        out[f"found_{run}"] = (boxes[f"conf_{run}"] > 0).astype(float)
    out["conf_max"] = conf.max(axis=1)
    out["conf_mean"] = conf.mean(axis=1)
    out["runs_found"] = (conf > 0).mean(axis=1)

    votes = boxes[[f"vote_{name}" for name in class_names]]
    total_votes = votes.sum(axis=1).clip(lower=1e-6)
    for name in class_names:
        out[f"share_{name}"] = votes[f"vote_{name}"] / total_votes

    out["log_w"] = np.log(width)
    out["log_h"] = np.log(height)
    out["log_aspect"] = np.log(width / height)
    out["log_rel"] = 0.5 * np.log(width * height / image_area)
    out["cx"] = (sized["x1"] + sized["x2"]) / 2 / sized["width"]
    out["cy"] = (sized["y1"] + sized["y2"]) / 2 / sized["height"]
    out["log_long_side"] = np.log(np.maximum(sized["width"], sized["height"]))

    per_image = out["log_rel"].groupby(boxes["Image"])
    out["image_log_boxes"] = np.log(per_image.transform("size"))
    out["image_med_rel"] = per_image.transform("median")
    out["rel_to_image_med"] = out["log_rel"] - out["image_med_rel"]

    # Crowding: boxes of the same kind whose centre lies within three box-sizes.
    centre_x = ((boxes["x1"] + boxes["x2"]) / 2).to_numpy()
    centre_y = ((boxes["y1"] + boxes["y2"]) / 2).to_numpy()
    size = np.sqrt((width * height).to_numpy())
    kind = boxes["kind"].to_numpy()
    neighbours = np.zeros(len(boxes))
    start = 0
    for count in boxes.groupby("Image", sort=False).size():
        rows = slice(start, start + count)
        distance = np.hypot(centre_x[rows, None] - centre_x[None, rows], centre_y[rows, None] - centre_y[None, rows])
        close = (distance < 3 * size[rows, None]) & (kind[rows, None] == kind[None, rows])
        neighbours[rows] = close.sum(axis=1) - 1   # minus the box itself
        start += count
    out["log_neighbours"] = np.log1p(neighbours)

    return out
