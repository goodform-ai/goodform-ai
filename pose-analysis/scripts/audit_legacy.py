"""Inspect the original synthetic squat split without loading TensorFlow."""

import csv
import re
from collections import Counter
from pathlib import Path
from typing import NamedTuple

DATA = Path(__file__).resolve().parents[2] / "python_keras_model/data/squat/squat_keypoint_data"
RENDER = re.compile(r"(?P<body>.+)_Camera(?P<camera>\d+)_F\d+_(?P<variant>.+)\.jpg")


class RenderGroup(NamedTuple):
    label: str
    body: str
    camera: str
    variant: str


def read_split(split):
    with (DATA / f"{split}_data.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            path = row["file_name"].replace("\\", "/")
            match = RENDER.fullmatch(path.rsplit("/", 1)[-1])
            if not match:
                raise ValueError(f"Unrecognized render name: {path}")
            yield path, RenderGroup(row["class_name"], **match.groupdict())


def variant_counts(rows):
    return Counter((group.label, group.variant) for _, group in rows)


def main():
    train = list(read_split("train"))
    test = list(read_split("test"))
    train_paths = {path for path, _ in train}
    train_groups = {group for _, group in train}
    test_groups = {group for _, group in test}
    overlapping = sum(group in train_groups for _, group in test)

    training, testing = variant_counts(train), variant_counts(test)
    print(f"{'Class':<12} {'Variant':<16} {'Train':>6} {'Test':>6} {'Total':>6}")
    for key in sorted(training.keys() | testing.keys()):
        label, variant = key
        total = training[key] + testing[key]
        print(f"{label:<12} {variant:<16} {training[key]:6} {testing[key]:6} {total:6}")

    print(f"\nRows: {len(train)} train, {len(test)} test")
    print(f"Test rows with identical train paths: {sum(path in train_paths for path, _ in test)}")
    print("Grouped by class, body, camera and pose variant across focal lengths")
    print(f"Shared groups: {len(train_groups & test_groups)} of {len(test_groups)} test groups")
    print(f"Test rows in shared groups: {overlapping}/{len(test)} ({overlapping / len(test):.1%})")
    bodies = sorted({group.body for group in train_groups | test_groups})
    print(f"Body presets for leave-one-preset-out testing: {', '.join(bodies)}")


if __name__ == "__main__":
    main()
