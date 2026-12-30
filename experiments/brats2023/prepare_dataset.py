#!/usr/bin/env python3
"""Prepare BraTS T1/segmentation cases for StrokeFill3D RF fine-tuning.

The source T1 volumes are already skull-stripped. A brain mask from nonzero T1
support is supplied to the project's affine preprocessing, avoiding a separate
skull-strip model. Tumor labels 1, 2, and 3 are retained as exclusion masks, so
they never become normal-tissue training targets.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np


def prepare_case(task):
    case_id, raw_path, seg_path, prep_root, mask_root, project_root, threads = task
    raw_path, seg_path = Path(raw_path), Path(seg_path)
    out = Path(prep_root) / case_id
    mask_path = Path(mask_root) / f"{case_id}.nii.gz"
    required = ("t1_brain_training.nii.gz", "lesion_training.nii.gz",
                "brain_mask_training.nii.gz", "preprocessing.json")
    if all((out / name).is_file() for name in required):
        return {"subject": case_id, "ok": True, "skipped": True}
    try:
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        if not mask_path.is_file():
            image = nib.load(str(raw_path))
            mask = (np.asarray(image.dataobj) > 0).astype(np.uint8)
            header = image.header.copy()
            header.set_data_dtype(np.uint8)
            nib.save(nib.Nifti1Image(mask, image.affine, header), str(mask_path))
        if out.exists():
            shutil.rmtree(out)
        cmd = [str(Path(project_root) / ".venv/bin/strokefill-prepare"),
               "--image", str(raw_path), "--lesion-labels", str(seg_path),
               "--labels", "1", "2", "3", "--brain-mask", str(mask_path),
               "--output-dir", str(out), "--registration", "affine",
               "--threads", str(threads)]
        result = subprocess.run(cmd, cwd=project_root, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            (Path(prep_root) / f"{case_id}.preprocess.log").write_text(result.stdout)
            return {"subject": case_id, "ok": False,
                    "error": result.stdout[-3000:]}
        missing = [name for name in required if not (out / name).is_file()]
        if missing:
            return {"subject": case_id, "ok": False,
                    "error": f"preprocessor omitted outputs: {missing}"}
        return {"subject": case_id, "ok": True, "skipped": False}
    except Exception as exc:
        return {"subject": case_id, "ok": False,
                "error": f"{type(exc).__name__}: {exc}"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", type=Path, default=Path(
        "/deneb_disk/data/brats/brats2023/extracted/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"))
    p.add_argument("--data-root", type=Path, default=Path(
        "/deneb_disk/data/brats/brats2023/training"))
    p.add_argument("--project-root", type=Path, default=Path.home() / "Projects/StrokeFill3D")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--seed", type=int, default=20261219)
    p.add_argument("--limit", type=int, help="Prepare only the first N sorted cases (pilot).")
    a = p.parse_args()
    a.data_root.mkdir(parents=True, exist_ok=True)
    prep_root = a.data_root / "prepared"
    mask_root = a.data_root / "input_brain_masks"
    prep_root.mkdir(parents=True, exist_ok=True)

    cases = []
    for folder in sorted(a.dataset_dir.glob("BraTS-GLI-*")):
        case_id = folder.name
        raw = folder / f"{case_id}-t1n.nii.gz"
        seg = folder / f"{case_id}-seg.nii.gz"
        if raw.is_file() and seg.is_file():
            cases.append((case_id, raw, seg))
    if not cases:
        raise SystemExit(f"No paired T1/seg cases found under {a.dataset_dir}")
    if a.limit:
        cases = cases[:a.limit]

    # Keep the previously inspected case and mask-shape source out of fitting.
    forced_test = {"BraTS-GLI-00649-001", "BraTS-GLI-00442-000"}
    forced_test &= {c[0] for c in cases}
    rest = [c for c in cases if c[0] not in forced_test]
    rng = np.random.default_rng(a.seed)
    rng.shuffle(rest)
    n_test = max(len(forced_test), int(round(.10 * len(cases))))
    n_val = int(round(.10 * len(cases)))
    test_ids = forced_test | {c[0] for c in rest[:max(0, n_test-len(forced_test))]}
    rest = [c for c in rest if c[0] not in test_ids]
    val_ids = {c[0] for c in rest[:n_val]}
    split_of = {c[0]: ("test" if c[0] in test_ids else
                       "val" if c[0] in val_ids else "train") for c in cases}

    tasks = [(case_id, str(raw), str(seg), str(prep_root), str(mask_root),
              str(a.project_root), a.threads) for case_id, raw, seg in cases]
    records = []
    start = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(prepare_case, task) for task in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            row = future.result()
            records.append(row)
            if i % 25 == 0 or i == len(futures):
                ok = sum(r["ok"] for r in records)
                print(f"preprocessed {i}/{len(futures)}; ready={ok}; failed={len(records)-ok}; "
                      f"elapsed_min={(time.time()-start)/60:.1f}", flush=True)
    records.sort(key=lambda r: r["subject"])
    successes = {r["subject"] for r in records if r["ok"]}
    for split in ("train", "val", "test"):
        rows = []
        for case_id, _, _ in cases:
            if split_of[case_id] != split or case_id not in successes:
                continue
            case_dir = prep_root / case_id
            rows.append({"subject": case_id, "domain": "brats",
                         "healthy_t1": str(case_dir / "t1_brain_training.nii.gz"),
                         "brain_mask": str(case_dir / "brain_mask_training.nii.gz"),
                         "exclude_mask": str(case_dir / "lesion_training.nii.gz")})
        with (a.data_root / f"{split}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=("subject", "domain", "healthy_t1",
                                                   "brain_mask", "exclude_mask"))
            writer.writeheader()
            writer.writerows(rows)
    summary = {"seed": a.seed, "subjects_found": len(cases),
               "prepared": len(successes), "failed": [r for r in records if not r["ok"]],
               "split_counts": {s: sum(v == s and k in successes for k, v in split_of.items())
                                for s in ("train", "val", "test")},
               "target_policy": "exclude BraTS segmentation labels 1,2,3 from normal-tissue targets",
               "mask_policy": "synthetic irregular masks are generated only in non-tumor brain by prepare_bank.py",
               "test_subjects_forced": sorted(forced_test)}
    (a.data_root / "preparation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "failed"}, indent=2))
    if len(successes) < (1 if a.limit else 20):
        raise SystemExit("Too few cases prepared; refusing to build a training bank")


if __name__ == "__main__":
    main()
