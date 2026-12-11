"""Fail-fast checks for the hierarchical RF bank before training."""

from __future__ import annotations

import os

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from prepare_bank import DOMAINS, previous_test_subjects

DEFAULT_BANK = Path(os.environ.get("STROKEFILL_HIER_BANK", Path(os.environ.get("STROKEFILL_DATA_ROOT", "data")) / "hierarchical_rf_v1_bank"))
EXPECTED_SHAPE = (2, 197, 233, 189)


def csv_subjects(data_root, split):
    with (Path(data_root) / f"{split}.csv").open() as stream:
        return {row["subject"] for row in csv.DictReader(stream)}


def verify_split(root, split, allowed, minimum_masks, exact_count=None):
    directory = root / split
    manifest_path = directory / "manifest.json"
    failures_path = directory / "failures.json"
    if not manifest_path.is_file() or not failures_path.is_file():
        raise RuntimeError(f"{split}: missing manifest or failures file")
    rows = json.loads(manifest_path.read_text())
    failures = json.loads(failures_path.read_text())
    if failures:
        raise RuntimeError(f"{split}: {len(failures)} preparation failures")
    ids = [r["subject"] for r in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError(f"{split}: duplicate subjects")
    unknown = set(ids) - allowed
    if unknown:
        raise RuntimeError(f"{split}: subject outside its source CSV: {sorted(unknown)[:3]}")
    if exact_count is not None and len(rows) != exact_count:
        raise RuntimeError(f"{split}: expected {exact_count} rows, found {len(rows)}")
    counts = {domain: 0 for domain in DOMAINS}
    mask_slots = []
    for row in rows:
        counts[row["domain"]] += 1
        n_masks = len(row.get("counts", []))
        if n_masks < minimum_masks or n_masks > 3:
            raise RuntimeError(f"{split}/{row['subject']}: invalid mask slots ({n_masks})")
        mask_slots.append(n_masks)
        path = directory / row["file"]
        if not path.is_file():
            raise RuntimeError(f"{split}: missing data file {path}")
        arr = np.load(path, mmap_mode="r")
        if arr.shape != EXPECTED_SHAPE or arr.dtype != np.uint8:
            raise RuntimeError(f"{split}/{row['subject']}: invalid array {arr.shape} {arr.dtype}")
        label_values = np.unique(arr[1])
        present = [bit for bit in (2, 4, 8) if np.any(label_values & bit)]
        expected = [2, 4] if n_masks == 2 else [2, 4, 8]
        if present != expected:
            raise RuntimeError(f"{split}/{row['subject']}: manifest mask slots {expected}, label slots {present}")
    return {"subjects": len(rows), "domains": counts,
            "mask_slots": {str(n): mask_slots.count(n) for n in (2, 3)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank-root", type=Path, default=DEFAULT_BANK)
    args = parser.parse_args()
    root = args.bank_root
    metadata = json.loads((root / "bank.json").read_text())
    data_root = Path(metadata["source_data"])
    train_csv = csv_subjects(data_root, "train")
    val_csv = csv_subjects(data_root, "val")
    test_csv = csv_subjects(data_root, "test")
    if train_csv & val_csv or train_csv & test_csv or val_csv & test_csv:
        raise RuntimeError("Source CSV subjects overlap across splits")
    train = verify_split(root, "train", train_csv, minimum_masks=2, exact_count=len(train_csv))
    val = verify_split(root, "val", val_csv, minimum_masks=2, exact_count=len(val_csv))
    hold = verify_split(root, "final_holdout", test_csv, minimum_masks=3, exact_count=12)
    if any(hold["domains"][d] != 3 for d in DOMAINS):
        raise RuntimeError(f"Final holdout must contain three subjects per domain: {hold['domains']}")
    hold_ids = {r["subject"] for r in json.loads((root / "final_holdout" / "manifest.json").read_text())}
    if hold_ids & previous_test_subjects():
        raise RuntimeError("Final holdout includes a previously inspected test subject")
    if len(train_csv) != 1501 or len(val_csv) != 126:
        raise RuntimeError(f"Unexpected source data counts: train={len(train_csv)} val={len(val_csv)}")
    print(json.dumps({"status": "ready", "train": train, "val": val, "final_holdout": hold}, indent=2))


if __name__ == "__main__":
    main()
