r"""Step 2: the simplest possible predictor, as a reference point.

It never looks at the image. It answers with the same two numbers every
time: the median vehicle count and the median people count of the images
it was shown. Any real method has to beat this, and the size of the gap
tells us how much that method really learned from the pixels.

Why the median and not the average: the competition scores with mean
absolute error, and the single number with the smallest absolute error is
the median. A few images with hundreds of objects pull the average up.

The score is measured fold by fold: fit on four folds, test on the fifth,
five times over. Every later method will be measured the same way, so the
numbers are comparable.

The script also writes a submission file. That file only proves that our
code produces the format Kaggle wants. Do NOT upload it: the competition
allows only 4 submissions to the public leaderboard.

Output: outputs/baseline_report.txt
        outputs/submissions/baseline_median.csv

Run:    .venv\Scripts\python.exe scripts\baseline.py
"""
import pandas as pd

from uavcount import paths
from uavcount.data import TARGETS, load_folds, load_test_images
from uavcount.scoring import mae_report, write_submission


def same_answer_for_all(images, answer: dict) -> pd.DataFrame:
    """A prediction table that gives every image the same counts."""
    table = pd.DataFrame({"Image": list(images)})
    for target in TARGETS:
        table[target] = answer[target]
    return table


def main() -> None:
    table = load_folds()

    # Fit on four folds, test on the fifth, for each fold in turn.
    rows = []
    for fold in sorted(table["fold"].unique()):
        fit_part = table[table["fold"] != fold]
        test_part = table[table["fold"] == fold]
        medians = fit_part[TARGETS].median().to_dict()
        scores = mae_report(test_part, same_answer_for_all(test_part["Image"], medians))
        rows.append({
            "fold": int(fold),
            "answer_vehicles": medians["vehicles"],
            "answer_people": medians["people"],
            **scores,
        })
    per_fold = pd.DataFrame(rows).set_index("fold")
    average = per_fold[[*TARGETS, "overall"]].mean()

    # For comparison: the constant answer used in Kaggle's sample-solution.csv.
    sample_answer = pd.read_csv(paths.SAMPLE_CSV)[TARGETS].iloc[0].to_dict()
    sample_scores = mae_report(table, same_answer_for_all(table["Image"], sample_answer))

    report = "\n".join([
        "Median baseline: the same answer for every image",
        "Scored with mean absolute error (MAE) on 5 grouped folds; lower is better.",
        "",
        per_fold.round(2).to_string(),
        "",
        f"Average MAE:  vehicles {average['vehicles']:.2f}   "
        f"people {average['people']:.2f}   overall {average['overall']:.2f}",
        f"Kaggle's sample answer ({sample_answer['vehicles']} vehicles, {sample_answer['people']} people) "
        f"on the same images: overall {sample_scores['overall']:.2f}",
        "",
    ])

    # The submission file uses the medians of ALL training images.
    final_answer = table[TARGETS].median().to_dict()
    out_file = write_submission(same_answer_for_all(load_test_images(), final_answer), "baseline_median")

    paths.OUTPUTS.mkdir(exist_ok=True)
    (paths.OUTPUTS / "baseline_report.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"Format-check submission saved to {out_file}")
    print("Do not upload it: submissions to the public leaderboard are limited to 4.")


if __name__ == "__main__":
    main()
