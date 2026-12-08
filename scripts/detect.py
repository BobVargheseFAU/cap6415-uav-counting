r"""Step 3: run a pretrained object detector over every image and save what it finds.

The detector is YOLO26 from the Ultralytics library, with weights trained on
COCO, a public collection of everyday photos. It has never seen drone images
or this competition's labels. For each image it returns boxes, and each box
has a class (person, car, ...) and a confidence between 0 and 1.

Nothing is counted or learned in this step. It only saves the raw boxes,
because this is the slow part (it needs the GPU) and every later step can
then reuse the saved boxes in seconds.

Saved in outputs/detections/ for each run:
    <tag>_images.csv     one row per image: name, split, width, height, boxes
    <tag>_boxes.csv.gz   one row per box: image, class, confidence, corners

The settings, all changeable on the command line:
    --imgsz 1920    the image is enlarged until its long side is 1920 pixels.
                    Objects seen from a drone are tiny, and the detector finds
                    far more of them in an enlarged image. Several sizes can be
                    given (--imgsz 2880 3840); they run one after another and
                    each is saved as its own run.
    --conf 0.05     keep even boxes the detector is unsure about. Later steps
                    decide which confidence levels to trust.
    --max-det 3000  some images hold hundreds of objects, and the library's
                    default limit of 300 boxes per image would cut them off.
    --tile 640      instead of enlarging, cut the image into overlapping
                    640-pixel squares, run each one, and merge the results.

A run can be stopped and started again: finished images are skipped.
If a size needs more memory than the GPU has, the run stops and says so.

Try it on 20 images first:   .venv\Scripts\python.exe scripts\detect.py --limit 20
Then the full run:           .venv\Scripts\python.exe scripts\detect.py
"""
import argparse
import contextlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO

from uavcount import paths
from uavcount.data import available_images

# The detector knows 80 everyday classes. These six are the ones that matter
# here; the numbers are their positions in the detector's class list.
CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# Results are saved after every CHUNK images, so a stopped run loses little.
CHUNK = 100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the pretrained detector and save its boxes.")
    parser.add_argument("--model", default="yolo26x.pt", help="detector weights; yolo26x is the largest YOLO26")
    parser.add_argument("--imgsz", type=int, nargs="*", default=[],
                        help="size(s) the detector works at; several run one after another (default 1920, or the tile size)")
    parser.add_argument("--tile", type=int, default=0, help="cut images into overlapping squares of this size")
    parser.add_argument("--conf", type=float, default=0.05, help="lowest confidence to keep")
    parser.add_argument("--iou", type=float, default=0.6, help="overlap above which two boxes count as the same object")
    parser.add_argument("--max-det", type=int, default=3000, help="most boxes kept per image")
    parser.add_argument("--limit", type=int, default=0, help="only process this many images (quick test)")
    return parser.parse_args()


def append_csv(table: pd.DataFrame, file: Path) -> None:
    """Add rows to the end of a CSV file, writing the header only once."""
    table.to_csv(file, mode="a", header=not file.exists(), index=False)


def stop_if_gpu_memory_overflowed() -> None:
    """Stop the run if the detector needed more memory than the GPU has.

    Windows lets a program spill over from GPU memory into ordinary memory
    instead of failing. The run then carries on many times slower, which is
    easy to miss when nobody is watching, so we stop with a clear message.
    """
    total = torch.cuda.get_device_properties(0).total_memory
    peak = torch.cuda.max_memory_allocated()
    if peak > 0.9 * total:
        raise SystemExit(
            f"\nStopped: the detector needed {peak / 1024**3:.1f} GB, but the GPU has {total / 1024**3:.1f} GB. "
            "This image size is too large for this GPU; use a smaller --imgsz."
        )


def run_pass(model: YOLO, args: argparse.Namespace, imgsz: int, use_gpu: bool) -> None:
    """Run the detector over every image at one size and save the boxes."""
    tag = Path(args.model).stem + (f"_tile{args.tile}" if args.tile else "") + f"_{imgsz}"

    paths.DETECTIONS.mkdir(parents=True, exist_ok=True)
    images_file = paths.DETECTIONS / f"{tag}_images.csv"
    boxes_file = paths.DETECTIONS / f"{tag}_boxes.csv.gz"

    # Work out which images still need doing.
    images = available_images()
    if args.limit:
        images = images.head(args.limit)
    done = set(pd.read_csv(images_file)["Image"]) if images_file.exists() else set()
    todo = images[~images["Image"].isin(done)]
    print(f"\nRun '{tag}': {len(images)} images, {len(done & set(images['Image']))} already done, {len(todo)} to do")
    if todo.empty:
        return

    settings = {
        "imgsz": imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "max_det": args.max_det,
        "classes": list(CLASSES),
        "device": 0 if use_gpu else "cpu",
        "verbose": False,   # we print our own progress line instead
    }
    if use_gpu:
        settings["quantize"] = 16   # 16-bit numbers: about twice as fast, same boxes
        torch.cuda.reset_peak_memory_stats()
    if args.tile:
        settings["tile"] = args.tile
        settings["batch"] = 4       # here "batch" means squares processed together

    started = time.time()
    finished = 0
    for start in range(0, len(todo), CHUNK):
        chunk = todo.iloc[start:start + CHUNK]

        image_rows, box_tables = [], []
        for position, (_, image) in enumerate(chunk.iterrows()):
            # One image per call, on purpose. Given a list of images, the
            # library loads all of them onto the GPU as a single batch (100
            # enlarged images need far more memory than the GPU has), and
            # batching images of different shapes also changes the boxes.
            result = model.predict(str(image["path"]), **settings)[0]
            height, width = result.orig_shape
            boxes = result.boxes
            corners = boxes.xyxy.cpu().numpy().astype(float)   # left, top, right, bottom in pixels
            image_rows.append({
                "Image": image["Image"], "split": image["split"],
                "width": width, "height": height, "boxes": len(corners),
            })
            box_tables.append(pd.DataFrame({
                "Image": image["Image"],
                "cls": boxes.cls.cpu().numpy().astype(int),
                "conf": np.round(boxes.conf.cpu().numpy().astype(float), 4),
                "x1": np.round(corners[:, 0], 1), "y1": np.round(corners[:, 1], 1),
                "x2": np.round(corners[:, 2], 1), "y2": np.round(corners[:, 3], 1),
            }))
            if use_gpu and start == 0 and position == 2:
                stop_if_gpu_memory_overflowed()   # an early check, before much time is lost

        # Boxes first, then the list of finished images. If the run is stopped
        # between the two, those images are simply done again next time.
        append_csv(pd.concat(box_tables, ignore_index=True), boxes_file)
        append_csv(pd.DataFrame(image_rows), images_file)

        finished += len(chunk)
        rate = finished / (time.time() - started)
        minutes_left = (len(todo) - finished) / rate / 60
        memory = f"   GPU memory peak {torch.cuda.max_memory_allocated() / 1024**3:.1f} GB" if use_gpu else ""
        print(f"{len(done) + finished}/{len(done) + len(todo)} images   "
              f"{rate:.2f} per second   about {minutes_left:.0f} min left{memory}", flush=True)
        if use_gpu:
            stop_if_gpu_memory_overflowed()

    summary = pd.read_csv(images_file)
    print(f"Finished '{tag}'. {len(summary)} images, {int(summary['boxes'].sum())} boxes "
          f"({summary['boxes'].mean():.0f} per image on average).")
    print(f"Saved {images_file}\n      {boxes_file}")


def main() -> None:
    args = parse_args()
    sizes = args.imgsz or [args.tile or 1920]

    use_gpu = torch.cuda.is_available()
    print("Using the GPU:", torch.cuda.get_device_name(0) if use_gpu else "NO - running on the CPU, which is very slow")

    # Load the detector. The first time, the weights are downloaded; doing it
    # from inside the weights folder makes the download land there.
    paths.WEIGHTS.mkdir(exist_ok=True)
    with contextlib.chdir(paths.WEIGHTS):
        model = YOLO(args.model)

    for imgsz in sizes:
        run_pass(model, args, imgsz, use_gpu)


if __name__ == "__main__":
    main()
