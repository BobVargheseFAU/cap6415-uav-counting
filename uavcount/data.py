"""Loading the competition tables."""
import pandas as pd

from . import paths

# The two numbers we predict for every image.
TARGETS = ["vehicles", "people"]


def group_of(image_name: str) -> str:
    """Return the group an image belongs to.

    Training images are named like 0000002_00005_d_0000014.jpg. The part
    before the first underscore identifies the video clip or shooting
    session the image came from. Images of one group can be nearly
    identical, so they must stay together when the data is split
    (see scripts/make_folds.py).
    """
    return image_name.split("_")[0]


def load_training() -> pd.DataFrame:
    """Training table with the columns Image, vehicles, people, group."""
    table = pd.read_csv(paths.TRAIN_CSV)
    table["group"] = table["Image"].map(group_of)
    return table


def load_folds() -> pd.DataFrame:
    """Training table plus the 'fold' column written by scripts/make_folds.py."""
    if not paths.FOLDS_CSV.exists():
        raise FileNotFoundError(
            f"{paths.FOLDS_CSV} is missing. Run scripts/make_folds.py first."
        )
    # Group names such as 0000002 must stay text, or the leading zeros are lost.
    return pd.read_csv(paths.FOLDS_CSV, dtype={"group": str})


def load_test_images() -> list[str]:
    """Image names from test.csv, in the order Kaggle expects them."""
    return pd.read_csv(paths.TEST_CSV)["Image"].tolist()


def available_images() -> pd.DataFrame:
    """Every image file we can open right now, with the columns Image, split, path.

    split is "training" for the labelled images and "test" for the images
    we must predict. Test images are looked for in the validation folder
    and in the test folder; the final test images are only released on
    Dec 7, so until then they are simply left out.
    """
    rows = []
    for name in pd.read_csv(paths.TRAIN_CSV)["Image"]:
        rows.append({"Image": name, "split": "training", "path": paths.TRAIN_IMAGES / name})
    for name in load_test_images():
        for folder in (paths.VALIDATION_IMAGES, paths.TEST_IMAGES):
            if (folder / name).exists():
                rows.append({"Image": name, "split": "test", "path": folder / name})
                break
    table = pd.DataFrame(rows)
    return table[table["path"].map(lambda path: path.exists())].reset_index(drop=True)
