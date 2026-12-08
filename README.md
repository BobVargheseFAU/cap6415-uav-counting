# Counting vehicles and people in drone images

Solution for the Kaggle competition **CAP6415 Competition - Object Detection from UAV Perspective**
(CAP 6415 Computer Vision, Florida Atlantic University, Fall 2026).

Author: Bob Varghese

## The task

For every drone photo, predict two numbers:

- **vehicles**: cars, trucks and buses
- **people**: pedestrians and people riding or sitting

Predictions are scored with mean absolute error (MAE), the average amount the counts are off by.
Lower is better. The training data gives the two counts for 6,471 images, but no boxes showing
where the objects are.

## The approach in one paragraph

No detector is trained, because training one needs boxes as labels. Instead, a detector that was
trained on other photos (YOLO26x, COCO weights) is run over every image at three sizes, and two
small models learn how to turn its boxes into the two counts: a gradient-boosting model that reads
a summary of each image's boxes, and a neural network that gives every single box a weight. The
final answer is the average of the two.

## Results

Scored on the training images with 5 grouped folds (see step 1). Lower is better.

| Method | Vehicles | People | Overall MAE |
|---|---|---|---|
| Same answer for every image (median) | 16.48 | 13.32 | 14.90 |
| Count the boxes above one confidence level | 7.85 | 5.92 | 6.89 |
| Step 4: gradient boosting on box statistics | 5.82 | 5.53 | 5.67 |
| Step 5: a learned weight for every box | 5.80 | 5.40 | 5.60 |
| Step 6: average of steps 4 and 5 (final) | 5.58 | 5.35 | 5.46 |

The step 4 model alone was submitted on Dec 2, 2026 and scored 5.43 on the public leaderboard,
close to its fold score of 5.67. The final submission uses step 6.

The gradient-boosting numbers reproduce exactly. The neural network's numbers move in the second
decimal from one computer to another, because floating-point arithmetic differs slightly between
processors and thread counts.

## How it works

1. **Folds.** The training images are split into 5 folds for testing. Images from the same drone
   video (same file-name prefix) always stay in the same fold, because neighbouring frames are
   nearly identical and would make the test too easy.
2. **Baseline.** Predicting the median counts for every image gives the score any real method has
   to beat.
3. **Detection.** YOLO26x with COCO weights is run on every image at long-side sizes of 1920, 2880
   and 3840 pixels. Objects seen from a drone are tiny, and enlarging the image finds far more of
   them. All boxes with a confidence of 0.05 or more are saved. This is the only slow step.
4. **Gradient boosting.** Each image is described by 261 numbers (87 per size): how many boxes of
   each class there are at each confidence level, how big the boxes are, and so on. A
   gradient-boosting model trained on absolute error predicts each count from them. It learns the
   detector's systematic errors, for example that vans are detected as cars but do not count.
5. **Box weights.** The boxes of the three sizes are merged, and a small neural network gives each
   merged box a weight between 0 and 2 towards each count. An image's prediction is the sum of its
   boxes' weights. The network is trained from the image totals alone.
6. **Average.** The two models make partly different mistakes, so their plain average is better
   than either.

`CAP6415_UAV_Counting.ipynb` explains every step and every piece of code in detail, with pictures.

## What is in this repository

| Path | What it is |
|---|---|
| `CAP6415_UAV_Counting.ipynb` | The whole solution as one notebook, with an explanation above every cell. Runs on Google Colab. |
| `scripts/`, `uavcount/` | The same code as command-line programs. These were used for the long GPU runs and for the final submission. |
| `final_run.cmd` | One command that runs every step and writes `final_submission.csv`. |
| `final_submission.csv` | The file submitted to Kaggle and selected for the private leaderboard. `final_run.cmd` writes it once the final test images are released. |
| `outputs/detections/` | The detector's saved boxes (step 3) for all images. With these, everything else runs in minutes. |
| `setup_env.cmd`, `requirements.txt`, `requirements-lock.txt`, `pyproject.toml` | The Python environment. The lock file lists the exact versions used. |

The competition data is not in the repository, because it belongs to the competition.

## How to reproduce

Developed and run on Windows 11 with an NVIDIA RTX 3050 laptop GPU (6 GB), Python 3.14,
PyTorch 2.15 (CUDA 13.2 build), Ultralytics 8.4.222, scikit-learn 1.9.1 and pandas 3.1.1.

**1. Set up the environment.** In the project folder:

```
setup_env.cmd
```

This creates `.venv`, installs PyTorch with GPU support and the packages in `requirements.txt`,
and checks that the GPU is visible. On another operating system: create a virtual environment,
install PyTorch for your GPU, then run `pip install -r requirements.txt` and `pip install -e .`.

**2. Put the competition data in the `data` folder:**

```
data/training.csv
data/test.csv
data/sample-solution.csv
data/images/training/      the 6,471 training images
data/images/validation/    the 548 validation images
data/images/test/          the 121 final test images
```

**3. Run everything:**

```
final_run.cmd
```

It runs these steps in order and stops if one fails:

| Step | Command | What it does |
|---|---|---|
| 1 | `scripts\final_day.py prepare` | Copies released test images found in a download into `data/images/test`. |
| 2 | `scripts\make_folds.py` | Splits the training images into 5 grouped folds. |
| 3 | `scripts\detect.py --imgsz 1920 2880 3840` | Runs the detector on every image that has no saved boxes yet. |
| 4 | `scripts\count.py` | Step 4: gradient boosting. |
| 5 | `scripts\boxweights.py` | Step 5: box weights. |
| 6 | `scripts\blend.py` | Step 6: the average, and the submission file. |
| 7 | `scripts\final_day.py finish` | Checks the file and writes `final_submission.csv`. |

With the saved boxes in `outputs/detections`, the detector has nothing left to do and the whole
run takes about 5 minutes. Each script prints its fold scores, which should match the table above.

To repeat the detection as well, move the files out of `outputs/detections` first. The three
passes then take several hours on the GPU named above.

**The notebook** needs the same files. On Colab it asks for one zip file to upload. Make it by
zipping the `data` folder (the three CSV files, and
`data/images/training/0000260_00001_d_0000103.jpg` for the demonstration picture) together with
`outputs/detections`, keeping those folder names.

## Data and outside resources

- Only the competition's images and counts are used for training.
- The detector is YOLO26x from Ultralytics with its published COCO weights. It is not trained
  further.
- The images appear to come from the public VisDrone dataset, which has box annotations. Those
  annotations, and models trained on them, are not used.
- No validation or test image was labelled by hand.

Open-source software used: Ultralytics (AGPL-3.0), PyTorch and torchvision (BSD-3-Clause),
scikit-learn (BSD-3-Clause), pandas (BSD-3-Clause), NumPy (BSD-3-Clause), Pillow (MIT-CMU).

## Limits

- The detector was trained on everyday photos. It misses people seen from directly above and
  vehicles far away in tilted views. One training image shows a square with 888 people from high
  up; the detector finds almost none of them.
- At night, lit windows and signs are sometimes detected as objects.
- The final ranking uses 121 images, so it depends partly on chance.

## AI use

This solution was developed with Claude (Anthropic's AI assistant, model Claude Fable 5.2). Claude
designed the pipeline and wrote the code, the notebook's explanations and this README. The author
set up the environment, ran every step and made the submissions.
