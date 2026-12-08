r"""Step 5: give every detected box a learned weight; an image's count is the sum of its weights.

Why another model: step 4 only sees totals per image, such as "31 car boxes
above confidence 0.3". It cannot use what is known about each single box. A
box found at all three image sizes is more trustworthy than one found once.
A tiny box near the top of a tilted view is often too far away to have been
labelled. A box in a crowd may stand for more than one object. Here a small
neural network looks at each box on its own and decides how much it counts.

How it learns without box labels: nobody told us which boxes are right. We
only know each training image's two totals. So the network proposes a weight
for every box, the weights are added up per image, and the sum is compared
with the true count. The network is then adjusted to shrink that difference
(mean absolute error, the competition's metric). After many rounds, boxes
that tend to be real objects end up with weights near 1 and false alarms
near 0.

The network: about 35 numbers describing the box go in (see describe_boxes
in uavcount/boxes.py), two layers of 64 units follow, and two weights come
out, one towards the vehicle count and one towards the people count. Each
weight lies between 0 and 2.

Scoring uses the same 5 grouped folds as every other step.

Output: outputs/boxweights_report.txt
        outputs/predictions/boxweights_oof.csv    out-of-fold predictions, training images
        outputs/predictions/boxweights_test.csv   predictions for the test images
        outputs/submissions/boxweights.csv        the same, in Kaggle's format

Run:    .venv\Scripts\python.exe scripts\boxweights.py
"""
import time

import numpy as np
import pandas as pd
import torch

from uavcount import paths
from uavcount.boxes import describe_boxes, merge_runs
from uavcount.data import TARGETS, load_folds
from uavcount.features import available_runs
from uavcount.scoring import add_placeholders, mae_report, write_submission

MAX_WEIGHT = 2.0       # the most one box can count for
HIDDEN = 64            # units in each of the two hidden layers
EPOCHS = 40            # passes over the training images
BATCH = 128            # images per adjustment step
LEARNING_RATE = 2e-3
SEED = 0


class BoxWeights(torch.nn.Module):
    """Turns the numbers describing a box into two weights between 0 and MAX_WEIGHT."""

    def __init__(self, n_inputs: int) -> None:
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(n_inputs, HIDDEN), torch.nn.ReLU(),
            torch.nn.Linear(HIDDEN, HIDDEN), torch.nn.ReLU(),
            torch.nn.Linear(HIDDEN, len(TARGETS)),
        )

    def forward(self, box_numbers: torch.Tensor) -> torch.Tensor:
        # sigmoid squeezes any number into 0..1; times MAX_WEIGHT gives 0..2.
        return MAX_WEIGHT * torch.sigmoid(self.layers(box_numbers))


class Boxes:
    """All merged boxes as one big table of numbers, plus where each image's rows are."""

    def __init__(self, numbers: pd.DataFrame, image_of_box: pd.Series, image_names: list[str]) -> None:
        position = {name: i for i, name in enumerate(image_names)}
        self.image_names = image_names
        self.image_index = image_of_box.map(position).to_numpy()
        if (np.diff(self.image_index) < 0).any():
            raise ValueError("boxes must be sorted in the same order as the image list")
        self.numbers = torch.tensor(numbers.to_numpy(np.float32))
        # Rows first[i] .. last[i]-1 belong to image i (an empty range if it has no boxes).
        self.first = np.searchsorted(self.image_index, np.arange(len(image_names)), side="left")
        self.last = np.searchsorted(self.image_index, np.arange(len(image_names)), side="right")

    def rows_of(self, images: np.ndarray) -> np.ndarray:
        """Row numbers of all boxes belonging to the given images."""
        return np.concatenate([np.arange(self.first[i], self.last[i]) for i in images] + [np.empty(0, dtype=int)])

    def sums(self, model: BoxWeights, scale: tuple, images: np.ndarray) -> torch.Tensor:
        """Predicted counts for the given images: each image's box weights added up."""
        rows = self.rows_of(images)
        mean, spread = scale
        weights = model((self.numbers[rows] - mean) / spread)
        slot = np.full(len(self.image_names), -1)
        slot[images] = np.arange(len(images))            # which output row each image fills
        totals = torch.zeros(len(images), len(TARGETS))
        return totals.index_add_(0, torch.from_numpy(slot[self.image_index[rows]]), weights)


def train(boxes: Boxes, images: np.ndarray, truth: torch.Tensor, seed: int) -> tuple[BoxWeights, tuple]:
    """Train the network on the given images. `truth` holds the true counts of all images."""
    torch.manual_seed(seed)
    shuffler = np.random.default_rng(seed)

    # Put every input number on a comparable scale (average 0, spread 1),
    # measured on the training boxes only.
    train_numbers = boxes.numbers[boxes.rows_of(images)]
    scale = (train_numbers.mean(dim=0), train_numbers.std(dim=0).clamp(min=1e-6))

    model = BoxWeights(boxes.numbers.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    # Take big steps at first and ever smaller ones towards the end.
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)

    for _ in range(EPOCHS):
        shuffled = shuffler.permutation(images)
        for start in range(0, len(shuffled), BATCH):
            batch = np.sort(shuffled[start:start + BATCH])
            error = (boxes.sums(model, scale, batch) - truth[batch]).abs().mean()
            optimizer.zero_grad()
            error.backward()     # work out how each network number should change
            optimizer.step()     # change them a little
        schedule.step()
    model.eval()
    return model, scale


def main() -> None:
    started = time.time()
    runs = available_runs()
    if not runs:
        raise SystemExit("No detection runs found. Run scripts/detect.py first.")
    folds = load_folds()

    print(f"Merging the boxes of {len(runs)} detection runs: {', '.join(runs)} ...", flush=True)
    images, merged = merge_runs(runs)
    missing = set(folds["Image"]) - set(images["Image"])
    if missing:
        raise RuntimeError(f"{len(missing)} training images have no detections. Finish scripts/detect.py first.")

    # Image order: the training images as listed in folds.csv, then the test images.
    test_names = images.loc[images["split"] == "test", "Image"].tolist()
    image_names = folds["Image"].tolist() + test_names
    order = {name: i for i, name in enumerate(image_names)}
    merged = merged.sort_values("Image", key=lambda column: column.map(order), kind="stable").reset_index(drop=True)
    numbers = describe_boxes(merged, images, runs)
    boxes = Boxes(numbers, merged["Image"], image_names)
    print(f"{len(merged)} merged boxes, {numbers.shape[1]} numbers each ({time.time() - started:.0f} s)", flush=True)

    n_train = len(folds)
    truth = torch.zeros(len(image_names), len(TARGETS))
    truth[:n_train] = torch.tensor(folds[TARGETS].to_numpy(np.float32))
    fold_of = folds["fold"].to_numpy()
    train_images = np.arange(n_train)
    test_images = np.arange(n_train, len(image_names))

    # Out-of-fold predictions: each fold is predicted by a network trained on the other four.
    oof = np.zeros((n_train, len(TARGETS)))
    for fold in sorted(folds["fold"].unique()):
        held_out = train_images[fold_of == fold]
        model, scale = train(boxes, train_images[fold_of != fold], truth, seed=SEED + int(fold))
        with torch.no_grad():
            oof[held_out] = boxes.sums(model, scale, held_out).numpy()
        print(f"fold {fold} done ({time.time() - started:.0f} s)", flush=True)
    oof_table = pd.DataFrame({"Image": folds["Image"], **{t: oof[:, i] for i, t in enumerate(TARGETS)}})

    rows = []
    for fold in sorted(folds["fold"].unique()):
        mask = fold_of == fold
        rows.append({"fold": int(fold), **mae_report(folds[mask], oof_table[mask].round())})
    by_fold = pd.DataFrame(rows).set_index("fold")

    # Final network: trained on all training images, used for the test images.
    model, scale = train(boxes, train_images, truth, seed=SEED + 100)
    with torch.no_grad():
        test_sums = boxes.sums(model, scale, test_images).numpy()
    test_table = pd.DataFrame({"Image": test_names, **{t: test_sums[:, i] for i, t in enumerate(TARGETS)}})

    medians = {target: float(folds[target].median()) for target in TARGETS}
    complete, n_placeholders = add_placeholders(test_table, medians)
    out_file = write_submission(complete, "boxweights")

    predictions_folder = paths.OUTPUTS / "predictions"
    predictions_folder.mkdir(parents=True, exist_ok=True)
    oof_table.round(2).to_csv(predictions_folder / "boxweights_oof.csv", index=False)
    test_table.round(2).to_csv(predictions_folder / "boxweights_test.csv", index=False)

    average = by_fold.mean()
    report = "\n".join([
        f"Box-weight model. Detection runs used: {', '.join(runs)}",
        f"{len(merged)} merged boxes, each described by {numbers.shape[1]} numbers.",
        "Scored with mean absolute error (MAE) on 5 grouped folds; lower is better.",
        "",
        by_fold.round(2).to_string(),
        "",
        f"Average MAE:  vehicles {average['vehicles']:.2f}   people {average['people']:.2f}   overall {average['overall']:.2f}",
        "",
        f"Test images: {len(test_names)} predicted from their boxes; {n_placeholders} are not released yet and",
        f"hold the training medians ({medians['vehicles']:.0f} vehicles, {medians['people']:.0f} people) as placeholders.",
        "",
    ])
    (paths.OUTPUTS / "boxweights_report.txt").write_text(report, encoding="utf-8")
    print()
    print(report)
    print(f"Submission saved to {out_file}   (total time {time.time() - started:.0f} s)")


if __name__ == "__main__":
    main()
