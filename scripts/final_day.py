r"""Final day: put the released test images in place, and check the final file.

The competition releases its last 121 test images a few hours before the
deadline. final_run.cmd runs this script twice, once before and once after
the normal steps:

    final_day.py prepare   find the released images and copy them into data/images/test
    final_day.py finish    check the result and write final_submission.csv

prepare looks for the released images in three places, in this order:
  1. anywhere inside the data folder: zip files, or loose image files from a
     download that was already unzipped;
  2. zip files in the project folder itself;
  3. zip files in your Downloads folder, if nothing was found before.
Every image that test.csv is still waiting for is copied into
data/images/test, where the detector looks for it. Nothing is deleted, and
the download itself is left as it is.

finish reads what blend.py wrote. Only when every test image has a real
prediction does it write final_submission.csv in the project folder. If
images are still missing it says so and writes nothing, so a file that still
holds placeholder counts cannot be uploaded by mistake.

Run both through final_run.cmd, or one at a time:
    .venv\Scripts\python.exe scripts\final_day.py prepare
    .venv\Scripts\python.exe scripts\final_day.py finish
"""
import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image

from uavcount import paths
from uavcount.data import TARGETS, load_test_images
from uavcount.features import available_runs

FINAL_FILE = paths.ROOT / "final_submission.csv"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def on_disk(name: str) -> bool:
    """True if this test image is already where the detector looks for it."""
    return (paths.VALIDATION_IMAGES / name).exists() or (paths.TEST_IMAGES / name).exists()


def opens_as_image(file: Path) -> bool:
    """True if the file is a complete, readable image (a cut-off download is not)."""
    try:
        with Image.open(file) as image:
            image.load()
        return True
    except Exception:
        return False


class Fetcher:
    """Copies the test images that are still missing into data/images/test."""

    def __init__(self) -> None:
        self.listed = set(load_test_images())                       # every name in test.csv
        self.wanted = {name for name in self.listed if not on_disk(name)}
        # File names are compared in lowercase, so 0001.JPG still matches 0001.jpg.
        self.listed_lowercase = {name.lower() for name in self.listed}
        self.by_lowercase = {name.lower(): name for name in self.wanted}
        self.copied = []     # files written to data/images/test
        self.unknown = []    # image names found that test.csv does not list
        self.sources = []    # where the images were found

    def target_for(self, file_name: str):
        """Where an image with this file name belongs, or None if we are not waiting for it."""
        name = self.by_lowercase.get(file_name.lower())
        return paths.TEST_IMAGES / name if name in self.wanted else None

    def note_other(self, file_name: str) -> None:
        """Remember an image that test.csv does not list at all, to mention it afterwards."""
        if file_name.lower() not in self.listed_lowercase:
            self.unknown.append(file_name)

    def from_zip(self, zip_file: Path, only_if_it_matches: bool = False) -> None:
        """Copy the wanted images out of one zip file, whatever folders it has inside."""
        try:
            archive = zipfile.ZipFile(zip_file)
        except (zipfile.BadZipFile, OSError):
            print(f"WARNING: {zip_file} is not a complete zip file. Download it again.")
            return
        with archive:
            members = [m for m in archive.infolist()
                       if not m.is_dir() and Path(m.filename).suffix.lower() in IMAGE_SUFFIXES]
            matching = [m for m in members if self.target_for(Path(m.filename).name) is not None]
            if only_if_it_matches and not matching:
                return
            for member in members:
                file_name = Path(member.filename).name
                target = self.target_for(file_name)
                if target is None:
                    self.note_other(file_name)
                    continue
                with archive.open(member) as source, open(target, "wb") as out:
                    shutil.copyfileobj(source, out)
                self.wanted.discard(target.name)
                self.copied.append(target)
            if matching:
                self.sources.append(zip_file)

    def from_loose_files(self, folder: Path) -> None:
        """Copy the wanted images lying anywhere under a folder (an unzipped download)."""
        skip = {paths.TRAIN_IMAGES, paths.VALIDATION_IMAGES, paths.TEST_IMAGES}
        for file in sorted(folder.rglob("*")):
            if not file.is_file() or file.parent in skip or file.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            target = self.target_for(file.name)
            if target is None:
                self.note_other(file.name)
                continue
            shutil.copyfile(file, target)
            self.wanted.discard(target.name)
            self.copied.append(target)
            if file.parent not in self.sources:
                self.sources.append(file.parent)


def prepare() -> None:
    """Find the released test images and copy them into data/images/test."""
    fetcher = Fetcher()
    print(f"test.csv lists {len(fetcher.listed)} images; {len(fetcher.wanted)} of them are not on disk yet.")
    if not fetcher.wanted:
        print("Nothing to fetch.")
        return
    paths.TEST_IMAGES.mkdir(parents=True, exist_ok=True)

    # 1. Inside the data folder: zip files, then loose image files.
    for zip_file in sorted(paths.DATA.rglob("*.zip")):
        fetcher.from_zip(zip_file)
    fetcher.from_loose_files(paths.DATA)
    # 2. Zip files in the project folder (the Colab bundle is not a download).
    for zip_file in sorted(paths.ROOT.glob("*.zip")):
        if zip_file.name != "colab_bundle.zip":
            fetcher.from_zip(zip_file, only_if_it_matches=True)
    # 3. Still nothing: look through the zip files in Downloads, newest first.
    downloads = Path.home() / "Downloads"
    if not fetcher.copied and downloads.is_dir():
        for zip_file in sorted(downloads.glob("*.zip"), key=lambda file: file.stat().st_mtime, reverse=True):
            fetcher.from_zip(zip_file, only_if_it_matches=True)

    # A cut-off download leaves broken images, which would stop the detector.
    # Set those aside; they then count as "not released" and get a placeholder.
    broken = [file for file in fetcher.copied if not opens_as_image(file)]
    for file in broken:
        file.replace(file.with_name(file.name + ".unreadable"))

    for source in fetcher.sources:
        print(f"Found test images in {source}")
    print(f"Copied {len(fetcher.copied) - len(broken)} new test images into {paths.TEST_IMAGES}")
    if broken:
        print(f"WARNING: {len(broken)} images could not be opened and were set aside, e.g. {broken[0].name}.")
        print("         Download the test set again and run this once more.")
    if fetcher.unknown:
        print(f"NOTE: {len(fetcher.unknown)} other images were found that test.csv does not list, "
              f"e.g. {sorted(fetcher.unknown)[:3]}. They were ignored.")
    still_waiting = len(fetcher.wanted) + len(broken)
    if not still_waiting:
        print("All test images are in place.")
    elif fetcher.copied:
        print(f"WARNING: {still_waiting} test images are still missing. They will get placeholder counts.")
    else:
        print("No released test images were found, so this is a rehearsal run:")
        print(f"the {still_waiting} missing images will get placeholder counts.")


def finish(allow_placeholders: bool) -> None:
    """Check blend.py's result and, if it is complete, write final_submission.csv."""
    sample = pd.read_csv(paths.SAMPLE_CSV)
    blend_file = paths.SUBMISSIONS / "blend.csv"
    predicted_file = paths.OUTPUTS / "predictions" / "blend_test.csv"
    for file in (blend_file, predicted_file):
        if not file.exists():
            raise SystemExit(f"{file} is missing. Run scripts\\blend.py first.")
    submission = pd.read_csv(blend_file)
    predicted = set(pd.read_csv(predicted_file)["Image"])

    # The predictions must cover exactly the test images that have saved boxes
    # in every detection run. If not, a step after the detector did not run.
    with_boxes = None
    for run in available_runs():
        images = pd.read_csv(paths.DETECTIONS / f"{run}_images.csv")
        in_run = set(images.loc[images["split"] == "test", "Image"])
        with_boxes = in_run if with_boxes is None else with_boxes & in_run
    with_boxes = with_boxes or set()
    if with_boxes != predicted:
        raise SystemExit(
            f"The detector has boxes for {len(with_boxes)} test images, but the predictions cover {len(predicted)}.\n"
            "Run count.py, boxweights.py and blend.py again, then this step."
        )

    # The same checks Kaggle makes on upload.
    problems = []
    if list(submission.columns) != list(sample.columns):
        problems.append(f"columns are {list(submission.columns)}, expected {list(sample.columns)}")
    elif list(submission["Image"]) != list(sample["Image"]):
        problems.append("the images are not the ones in sample-solution.csv, in the same order")
    else:
        for target in TARGETS:
            if not (pd.api.types.is_integer_dtype(submission[target]) and (submission[target] >= 0).all()):
                problems.append(f"'{target}' must hold whole numbers of 0 or more")
    if problems:
        raise SystemExit("blend.csv would be rejected:\n  " + "\n  ".join(problems))

    has_prediction = submission["Image"].isin(predicted)
    in_validation = submission["Image"].map(lambda name: (paths.VALIDATION_IMAGES / name).exists())
    early, late = has_prediction & in_validation, has_prediction & ~in_validation
    print(f"blend.csv: {len(submission)} rows, {int(has_prediction.sum())} predicted from boxes, "
          f"{int((~has_prediction).sum())} placeholders.")
    for label, rows in ((f"the {int(early.sum())} validation images", early),
                        (f"the {int(late.sum())} newly released images", late)):
        if rows.any():
            print(f"  {label}: on average {submission.loc[rows, 'vehicles'].mean():.1f} vehicles "
                  f"and {submission.loc[rows, 'people'].mean():.1f} people")

    if (~has_prediction).any() and not allow_placeholders:
        print()
        print("NOT FINAL. Some test images still hold placeholder counts, so final_submission.csv was not written.")
        print("Before the final test images are released this is expected: the rehearsal worked.")
        if FINAL_FILE.exists():
            print(f"({FINAL_FILE.name} from an earlier run was left as it is.)")
        return

    shutil.copyfile(blend_file, FINAL_FILE)
    print()
    print(f"READY. Wrote {FINAL_FILE}")
    print("  1. Kaggle > Submit Prediction: upload final_submission.csv")
    print("  2. Kaggle > Submissions: tick Select on that submission")
    print("  3. GitHub: add final_submission.csv to the repository")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else ""
    if step == "prepare":
        prepare()
    elif step == "finish":
        finish(allow_placeholders="--allow-placeholders" in sys.argv)
    else:
        raise SystemExit("Use: final_day.py prepare   or   final_day.py finish")
