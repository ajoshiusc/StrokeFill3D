#!/usr/bin/env python3
"""Verify split integrity and array layout for the BraTS hierarchical bank."""
import csv
import json
from pathlib import Path

import numpy as np


def csv_ids(root, split):
    with (root / f"{split}.csv").open() as f:
        return {row["subject"] for row in csv.DictReader(f)}


def check_split(root, split, allowed, minimum, exact=None):
    directory = root / split
    rows = json.loads((directory / "manifest.json").read_text())
    failures = json.loads((directory / "failures.json").read_text())
    ids = [r["subject"] for r in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError(f"duplicate subjects in {split}")
    if not set(ids) <= allowed:
        raise RuntimeError(f"{split} contains subjects outside its CSV")
    if exact is not None and len(rows) != exact:
        raise RuntimeError(f"{split}: expected {exact} subjects, found {len(rows)}")
    for row in rows:
        if row["domain"] != "brats":
            raise RuntimeError(f"unexpected domain: {row['domain']}")
        masks = len(row.get("counts", []))
        if masks < minimum or masks > 3:
            raise RuntimeError(f"{split}/{row['subject']}: invalid mask count {masks}")
        path = directory / row["file"]
        data = np.load(path, mmap_mode="r")
        if data.shape != (2, 197, 233, 189) or data.dtype != np.uint8:
            raise RuntimeError(f"{path}: invalid array {data.shape} {data.dtype}")
        if not np.any(data[1] & 1):
            # Tumor-free subjects can occur, but every BraTS GLI case should
            # have a nonempty exclusion label; stop to catch wrong label inputs.
            raise RuntimeError(f"{row['subject']}: tumor exclusion mask is empty")
    print(f"{split}: {len(rows)} usable subjects; {len(failures)} mask-bank failures")
    return set(ids)


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--bank-root", type=Path, required=True)
    a = p.parse_args()
    csvs = {s: csv_ids(a.data_root, s) for s in ("train", "val", "test")}
    if csvs["train"] & csvs["val"] or csvs["train"] & csvs["test"] or csvs["val"] & csvs["test"]:
        raise RuntimeError("source subjects overlap across train/validation/test")
    train = check_split(a.bank_root, "train", csvs["train"], 2)
    val = check_split(a.bank_root, "val", csvs["val"], 2)
    # The bank builder guarantees at least two mask shapes per case; the
    # evaluator chooses only among the mask slots actually present.
    holdout = check_split(a.bank_root, "final_holdout", csvs["test"], 2, 3)
    if train & val or train & holdout or val & holdout:
        raise RuntimeError("prepared bank subjects overlap across splits")
    print(json.dumps({"status": "ready", "train": len(train), "val": len(val),
                      "heldout_test": len(holdout)}, indent=2))


if __name__ == "__main__":
    main()
