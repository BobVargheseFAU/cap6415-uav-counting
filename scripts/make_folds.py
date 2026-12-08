r"""Step 1: split the training images into 5 folds for honest local testing.

Why: Kaggle allows very few submissions, so we need our own way to measure
how good a method is. We hold part of the training data back, predict it,
and compare with the known answers.

Why "grouped": many training images are neighbouring frames of one drone
video and look almost identical. If one frame were used for fitting and
its neighbour for testing, the test would be too easy and the score too
optimistic. So all images of one group always go into the same fold.

Output: outputs/folds.csv         the training table plus a 'fold' column (0 to 4)
        outputs/folds_report.txt  a summary of each fold

Run:    .venv\Scripts\python.exe scripts\make_folds.py
"""
import pandas as pd

from uavcount import paths
from uavcount.data import load_training

N_FOLDS = 5


def assign_folds(groups: pd.Series, n_folds: int) -> pd.Series:
    """Give every image a fold number, keeping groups whole and folds equal in size.

    The biggest groups are placed first, each into whichever fold currently
    holds the fewest images. Ties are settled by group name and fold number,
    not by chance, so the result is identical on every computer.
    """
    sizes = groups.value_counts()
    biggest_first = sorted(sizes.index, key=lambda group: (-sizes[group], group))

    images_in_fold = [0] * n_folds
    fold_of_group = {}
    for group in biggest_first:
        emptiest = min(range(n_folds), key=lambda fold: (images_in_fold[fold], fold))
        fold_of_group[group] = emptiest
        images_in_fold[emptiest] += int(sizes[group])
    return groups.map(fold_of_group)


def main() -> None:
    table = load_training()
    table["fold"] = assign_folds(table["group"], N_FOLDS)

    summary = table.groupby("fold").agg(
        images=("Image", "size"),
        groups=("group", "nunique"),
        vehicles_mean=("vehicles", "mean"),
        people_mean=("people", "mean"),
    ).round(1)
    report = (
        f"{len(table)} training images in {table['group'].nunique()} groups, "
        f"split into {N_FOLDS} folds\n\n{summary.to_string()}\n"
    )

    paths.OUTPUTS.mkdir(exist_ok=True)
    table.to_csv(paths.FOLDS_CSV, index=False)
    (paths.OUTPUTS / "folds_report.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved {paths.FOLDS_CSV}")


if __name__ == "__main__":
    main()
