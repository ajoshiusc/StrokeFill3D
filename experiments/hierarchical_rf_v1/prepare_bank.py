"""Prepare an isolated all-subject bank for hierarchical 3D RF training."""

from __future__ import annotations

import os

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

DATA_ROOT = Path(os.environ.get("STROKEFILL_DATA_ROOT", "data"))
DATA = Path(os.environ.get("STROKEFILL_MIXED_DATA", DATA_ROOT / "mixed_rf_v2"))
DEFAULT_OUT = Path(os.environ.get("STROKEFILL_HIER_BANK", DATA_ROOT / "hierarchical_rf_v1_bank"))
CASE_ROOT = Path(__file__).resolve().parents[1] / "large_cortical_rf" / "cases"
DOMAINS = tuple(x for x in os.environ.get("STROKEFILL_DOMAINS", "atlas,arc,epibios,episurg").split(",") if x)
SHAPE = (197, 233, 189)
ORIGIN = (-98, -134, -72)


def read(path: str | None, mask=False):
    if not path:
        return None
    ref = nib.load(path)
    if ref.shape != SHAPE or not np.allclose(ref.affine[:3, :3], np.eye(3)):
        raise ValueError(f"Not on the expected 1 mm MNI grid: {path}")
    if not np.allclose(ref.affine[:3, 3], ORIGIN):
        raise ValueError(f"Unexpected MNI origin: {path}")
    arr = np.asarray(ref.dataobj)
    return arr > 0 if mask else arr.astype(np.float32, copy=False)


def irregular_mask(anchor, radii, phase):
    half = np.ceil(radii * 1.3).astype(int)
    lo = np.maximum(anchor - half, 0)
    hi = np.minimum(anchor + half + 1, SHAPE)
    box = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    coords = [(np.arange(a, b, dtype=np.float32) - c) / r
              for a, b, c, r in zip(lo, hi, anchor, radii)]
    x, y, z = np.ix_(*coords)
    ellipsoid = x*x + (y + .20*x - .15*z)**2 + (z - .16*x)**2
    shape = ellipsoid < 1 + .16*np.sin(4*y + 2*z + phase) + .14*np.cos(5*x - 3*y - phase)
    return box, shape


def prepare_one(task):
    row, seed, output = task
    try:
        rng = np.random.default_rng(seed)
        raw = read(row["healthy_t1"])
        brain = read(row.get("brain_mask"), mask=True)
        if brain is None:
            brain = raw > 0
        injured = read(row["exclude_mask"], mask=True)
        unsafe = binary_dilation(injured, iterations=5)
        inner = binary_erosion(brain, iterations=5)
        core = binary_erosion(inner, iterations=7)
        candidates = np.argwhere(inner & ~core)[::6]
        x, y, z = candidates.T
        candidates = candidates[(np.abs(x-98) > 33) & (y > 48) & (y < 195) & (z > 43) & (z < 144)]
        rng.shuffle(candidates)
        labels = unsafe.astype(np.uint8)
        counts, centers = [], []
        for anchor in candidates[:300]:
            if any(np.linalg.norm(anchor - prev) < 30 for prev in centers):
                continue
            radii = rng.uniform([25, 31, 29], [39, 49, 45])
            box, proposal = irregular_mask(anchor, radii, rng.uniform(0, 2*np.pi))
            mask = proposal & brain[box]
            n = int(mask.sum())
            if not 70_000 <= n <= 155_000 or np.any(mask & unsafe[box]):
                continue
            labels[box] |= mask.astype(np.uint8) << (len(counts) + 1)
            counts.append(n)
            centers.append(anchor)
            if len(counts) == 3:
                break
        if len(counts) < 2:
            return {"ok": False, "subject": row["subject"], "domain": row["domain"], "reason": "could_not_place_two_masks"}
        visible = brain & (labels == 0)
        lo, hi = np.percentile(raw[visible], [1, 99])
        if not hi > lo:
            return {"ok": False, "subject": row["subject"], "domain": row["domain"], "reason": "invalid_normalization"}
        normalized = np.where(brain, np.clip((raw-lo)/(hi-lo), 0, 1), 0)
        packed = np.stack([np.rint(255*normalized).astype(np.uint8), labels])
        output = Path(output)
        np.save(output, packed)
        return {"ok": True, "file": output.name, "domain": row["domain"], "subject": row["subject"],
                "counts": counts, "input": row["healthy_t1"]}
    except Exception as exc:
        return {"ok": False, "subject": row.get("subject", "?"), "domain": row.get("domain", "?"),
                "reason": f"{type(exc).__name__}: {exc}"}


def previously_used_sources():
    sources = set()
    for path in CASE_ROOT.glob("*/case.json"):
        case = json.loads(path.read_text())
        source = Path(case["source"])
        sources.add(source if not case["real"] else source / "t1_brain_training.nii.gz")
    return sources


def previous_test_subjects():
    """Read optional private subject keys used to keep prior test cases held out."""
    filename = os.environ.get("STROKEFILL_PREVIOUS_TEST_SUBJECTS_FILE")
    if not filename:
        return set()
    return {line.strip() for line in Path(filename).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")}

def run_split(split, rows, out, workers, seed, n_per_domain=None):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    tasks = []
    for domain in DOMAINS:
        pool = [r for r in rows if r["domain"] == domain]
        rng.shuffle(pool)
        if n_per_domain is not None:
            pool = pool[:n_per_domain]
        for row in pool:
            path = out / f"{row['subject'].replace(':','_')}.npy"
            tasks.append((row, int(rng.integers(2**31)), path))
    accepted, failures = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(prepare_one, task) for task in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            record = future.result()
            (accepted if record["ok"] else failures).append(record)
            if index % 50 == 0 or index == len(futures):
                print(f"{split}: {index}/{len(futures)} attempted; accepted={len(accepted)} failed={len(failures)}", flush=True)
    accepted.sort(key=lambda r: (DOMAINS.index(r["domain"]), r["subject"]))
    (out / "manifest.json").write_text(json.dumps(accepted, indent=2))
    (out / "failures.json").write_text(json.dumps(failures, indent=2))
    counts = {d: sum(r["domain"] == d for r in accepted) for d in DOMAINS}
    print(split, "accepted per domain", counts, "total", len(accepted), flush=True)
    if n_per_domain is not None and any(counts[d] < n_per_domain for d in DOMAINS):
        raise RuntimeError(f"Could not prepare requested {split} holdout count: {counts}")
    if not accepted:
        raise RuntimeError(f"No usable rows for {split}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--output", type=Path, default=DEFAULT_OUT)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--val-per-domain", type=int, default=None,
                   help="Default: prepare all validation subjects")
    p.add_argument("--holdout-per-domain", type=int, default=3)
    p.add_argument("--seed", type=int, default=20261210)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()) and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite nonempty bank: {args.output}; use --overwrite explicitly")
    args.output.mkdir(parents=True, exist_ok=True)
    used = previously_used_sources()
    splits = {}
    for split in ("train", "val", "test"):
        with (args.data / f"{split}.csv").open() as f:
            splits[split] = list(csv.DictReader(f))
    # Keep prior displayed cases out of the fresh holdout when a private list is supplied.
    previous_subjects = previous_test_subjects()
    fresh_test = [r for r in splits["test"]
                  if Path(r["healthy_t1"]) not in used and r["subject"] not in previous_subjects]
    manifest = {"source_data": str(args.data), "seed": args.seed,
                "train_csv_rows": len(splits["train"]), "validation_csv_rows": len(splits["val"]),
                "test_csv_rows": len(splits["test"]), "holdout_excluded_prior_cases": len(splits["test"])-len(fresh_test),
                "prior_subject_list_supplied": bool(previous_subjects),
                "split_policy": "subject-disjoint train/val/test CSVs; optional private prior-case exclusions"}
    (args.output / "bank.json").write_text(json.dumps(manifest, indent=2))
    run_split("train", splits["train"], args.output / "train", args.workers, args.seed)
    run_split("val", splits["val"], args.output / "val", args.workers, args.seed + 1, args.val_per_domain)
    run_split("final_holdout", fresh_test, args.output / "final_holdout", args.workers, args.seed + 2,
              args.holdout_per_domain)
    print("Bank ready at", args.output, flush=True)


if __name__ == "__main__":
    main()
