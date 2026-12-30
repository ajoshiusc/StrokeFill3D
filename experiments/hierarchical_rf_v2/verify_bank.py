"""Fail-fast checks for a whole-brain (v2) mask bank before training."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from common import MASK_CLASSES, SHAPE

SPLITS = ("train", "val", "test")


def verify_split(root, split, sample_every):
    directory = root / split
    rows = json.loads((directory / "manifest.json").read_text())
    failures = json.loads((directory / "failures.json").read_text())
    if not rows:
        raise RuntimeError(f"{split}: empty manifest")
    subjects = [r["subject"] for r in rows]
    if len(subjects) != len(set(subjects)):
        raise RuntimeError(f"{split}: duplicate subjects")
    classes = Counter()
    for i, row in enumerate(rows):
        if not Path(row["image_file"]).is_file():
            raise RuntimeError(f"{split}/{row['subject']}: missing source volume {row['image_file']}")
        bits = [s["bit"] for s in row["slots"]]
        if len(set(bits)) != len(bits) or not all(1 <= b <= 7 for b in bits):
            raise RuntimeError(f"{split}/{row['subject']}: invalid mask bits {bits}")
        classes.update(s["class"] for s in row["slots"])
        if i % sample_every:
            continue
        labels = np.load(directory / row["file"], mmap_mode="r")
        if labels.shape != SHAPE or labels.dtype != np.uint8:
            raise RuntimeError(f"{split}/{row['subject']}: invalid labels {labels.shape} {labels.dtype}")
        labels = np.asarray(labels)
        injury = (labels & 1) != 0
        for slot in row["slots"]:
            mask = (labels & (1 << slot["bit"])) != 0
            if int(mask.sum()) != slot["voxels"]:
                raise RuntimeError(f"{split}/{row['subject']}: {slot['class']} voxel count mismatch")
            if np.any(mask & injury):
                raise RuntimeError(f"{split}/{row['subject']}: {slot['class']} overlaps the injury")
        source = np.load(row["image_file"], mmap_mode="r")
        if source.shape != (2, *SHAPE):
            raise RuntimeError(f"{split}/{row['subject']}: unexpected source volume {source.shape}")
        if not np.array_equal((np.asarray(source[1]) & 1) != 0, injury):
            raise RuntimeError(f"{split}/{row['subject']}: injury bit differs from the source bank")
    missing = [c for c in MASK_CLASSES if classes[c] == 0]
    if missing:
        raise RuntimeError(f"{split}: no masks of class {missing}")
    return {"subjects": len(rows), "failures": len(failures),
            "domains": dict(Counter(r["domain"] for r in rows)), "masks_per_class": dict(classes)}, subjects


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank-root", type=Path, required=True)
    p.add_argument("--sample-every", type=int, default=10,
                   help="Load and check every Nth label volume (1 = all)")
    p.add_argument("--max-failure-fraction", type=float, default=0.02)
    a = p.parse_args()
    report, ids = {}, {}
    for split in SPLITS:
        report[split], ids[split] = verify_split(a.bank_root, split, a.sample_every)
        total = report[split]["subjects"] + report[split]["failures"]
        if report[split]["failures"] > a.max_failure_fraction * total:
            raise RuntimeError(f"{split}: {report[split]['failures']} of {total} subjects failed")
    for x, y in (("train", "val"), ("train", "test"), ("val", "test")):
        if set(ids[x]) & set(ids[y]):
            raise RuntimeError(f"{x} and {y} share subjects")
    print(json.dumps({"status": "ready", **report}, indent=2))


if __name__ == "__main__":
    main()
