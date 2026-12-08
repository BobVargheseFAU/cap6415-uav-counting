"""Where things live on disk.

Every other file gets its locations from here, so if the folder layout
ever changes there is exactly one place to update.
"""
from pathlib import Path

# The project folder: the parent of the folder this file is in.
ROOT = Path(__file__).resolve().parent.parent

# Raw competition data (downloaded from Kaggle, never edited, not in Git).
DATA = ROOT / "data"
TRAIN_CSV = DATA / "training.csv"          # Image, vehicles, people for 6,471 images
TEST_CSV = DATA / "test.csv"               # the images we must predict
SAMPLE_CSV = DATA / "sample-solution.csv"  # the exact file format Kaggle expects
IMAGES = DATA / "images"
TRAIN_IMAGES = IMAGES / "training"
VALIDATION_IMAGES = IMAGES / "validation"
TEST_IMAGES = IMAGES / "test"              # the final test images, released on Dec 7

# Everything our scripts generate (not in Git either: it can be re-created).
OUTPUTS = ROOT / "outputs"
FOLDS_CSV = OUTPUTS / "folds.csv"
SUBMISSIONS = OUTPUTS / "submissions"
DETECTIONS = OUTPUTS / "detections"        # raw detector output, see scripts/detect.py

# Downloaded model weights (large files, not in Git).
WEIGHTS = ROOT / "weights"
