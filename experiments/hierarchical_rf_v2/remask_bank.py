"""Build whole-brain synthetic lesion masks on an existing packed hierarchical bank.

The source bank (for example the 10-cohort bank of the published fine stage)
supplies the normalized T1 and the pre-existing injury bit of every subject;
its splits are kept unchanged. This script writes, per subject, one uint8 label
volume: bit 0 copies the source injury, and bits 1..7 hold one mask of each
class in ``MASK_CLASSES``:

``cortical``         cortex and subcortical white matter, 20k-150k voxels
``deep_grey``        basal ganglia and thalamus, 5k-90k
``periventricular``  white matter beside the lateral ventricles, 10k-120k
``territorial``      large MCA-like territory from cortex to deep nuclei, 120k-330k
``posterior_fossa``  cerebellum and brainstem, 5k-60k
``midline_deep``     both thalami / midline deep structures, 5k-60k
``bilateral``        two components on opposite sides, 40k-330k in total

Mask shapes are real lesion shapes from the training split (eroded injury
components of stroke cohorts), rescaled to the sampled size, or irregular
ellipsoids. Masks never cover the injury bit: overlapping voxels are removed
and placements losing more than 25 % are rejected. Ventricles and sulcal CSF
inside the brain are included, as they are in a SynthStrip mask at inference.

Output: OUTPUT/{train,val,test}/<file>.npy labels, manifest.json per split
(rows carry ``image_file`` pointing at the source packed volume), donors.npz,
and bank.json with the settings.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.ndimage import (
    binary_closing,
    binary_erosion,
    binary_fill_holes,
    label,
    zoom,
)

from common import MASK_CLASSES, MNI_ORIGIN, SHAPE

SPLITS = ("train", "val", "test")
MAX_SPAN = 184  # leave room inside the 192 mm context

# (min voxels, max voxels, x |mm| range, y mm range, z mm range); None = shell-based.
CLASS_SPECS = {
    "cortical": (20_000, 150_000, None, None, None),
    "deep_grey": (5_000, 90_000, (8, 32), (-30, 18), (-8, 18)),
    "periventricular": (10_000, 120_000, (12, 34), (-45, 25), (14, 36)),
    "territorial": (120_000, 330_000, (22, 46), (-40, 20), (-5, 30)),
    "posterior_fossa": (5_000, 60_000, (0, 32), (-82, -40), (-55, -20)),
    "midline_deep": (5_000, 60_000, (0, 8), (-35, 10), (-5, 20)),
    "bilateral": (40_000, 330_000, None, None, None),
}
BILATERAL_PARTS = ("cortical", "deep_grey", "periventricular", "territorial")


def brain_support(image):
    """Filled brain support: the packed T1 is zero in dark CSF as well as outside."""
    support = binary_closing(image > 0, iterations=2)
    return binary_fill_holes(support)


def _mm_box(xr, yr, zr):
    mm = [np.arange(n) + o for n, o in zip(SHAPE, MNI_ORIGIN)]
    x_ok = (np.abs(mm[0]) >= xr[0]) & (np.abs(mm[0]) <= xr[1])
    y_ok = (mm[1] >= yr[0]) & (mm[1] <= yr[1])
    z_ok = (mm[2] >= zr[0]) & (mm[2] <= zr[1])
    return x_ok[:, None, None] & y_ok[None, :, None] & z_ok[None, None, :]


# The cerebellum and brainstem belong to ``posterior_fossa``, not ``cortical``.
POSTERIOR_FOSSA_BOX = ((0, 60), (-105, -38), (-75, -18))


def region_candidates(brain, mask_class, shell):
    if mask_class == "cortical":
        return np.argwhere(shell & ~_mm_box(*POSTERIOR_FOSSA_BOX))
    _, _, xr, yr, zr = CLASS_SPECS[mask_class]
    return np.argwhere(_mm_box(xr, yr, zr) & brain)


def irregular_shape(target_voxels, rng):
    """Smoothly perturbed ellipsoid of roughly ``target_voxels`` voxels."""
    aspect = rng.uniform([0.7, 0.8, 0.7], [1.2, 1.4, 1.2])
    base = (target_voxels / (4 / 3 * np.pi * np.prod(aspect))) ** (1 / 3)
    radii = np.maximum(base * aspect, 4)
    half = np.ceil(radii * 1.3).astype(int)
    axes = [(np.arange(-h, h + 1, dtype=np.float32)) / r for h, r in zip(half, radii)]
    x, y, z = np.ix_(*axes)
    phase = rng.uniform(0, 2 * np.pi)
    shear = rng.uniform(-0.25, 0.25, 3)
    body = x * x + (y + shear[0] * x - shear[1] * z) ** 2 + (z + shear[2] * x) ** 2
    wobble = 0.16 * np.sin(4 * y + 2 * z + phase) + 0.14 * np.cos(5 * x - 3 * y - phase)
    return body < 1 + wobble


def donor_shape(donors, target_voxels, rng):
    donor = donors[int(rng.integers(len(donors)))]
    factor = np.clip((target_voxels / max(donor.sum(), 1)) ** (1 / 3), 0.45, 2.2)
    factor = factor * rng.uniform(0.92, 1.08, 3)
    shape = zoom(donor.astype(np.uint8), factor, order=0, prefilter=False) > 0
    return shape[::-1] if rng.random() < 0.5 else shape


def place(shape, center, brain, unsafe):
    """Intersect a shape centred at ``center`` with the brain, minus unsafe voxels."""
    lo = np.asarray(center) - np.asarray(shape.shape) // 2
    hi = lo + shape.shape
    clip_lo, clip_hi = np.maximum(lo, 0), np.minimum(hi, SHAPE)
    if np.any(clip_hi <= clip_lo):
        return None, 0, 0
    src = tuple(slice(int(a - s), int(b - s)) for a, b, s in zip(clip_lo, clip_hi, lo))
    dst = tuple(slice(int(a), int(b)) for a, b in zip(clip_lo, clip_hi))
    out = np.zeros(SHAPE, dtype=bool)
    inside = shape[src] & brain[dst]
    out[dst] = inside & ~unsafe[dst]
    return out, int(inside.sum()), int(out[dst].sum())


def drop_fragments(mask):
    """Remove slivers left where a shape grazes the brain edge or the injury."""
    labels, count = label(mask)
    if count <= 1:
        return mask
    sizes = np.bincount(labels.ravel())
    keep = np.flatnonzero(sizes >= max(800, 0.03 * mask.sum()))
    keep = keep[keep > 0]
    return np.isin(labels, keep)


def span_ok(mask):
    points = np.argwhere(mask)
    if len(points) == 0:
        return False
    return bool(np.all(points.max(0) - points.min(0) + 1 <= MAX_SPAN))


def components_ok(mask):
    labels, count = label(mask)
    for i in range(1, count + 1):
        if not span_ok(labels == i):
            return False
    return True


def propose(mask_class, brain, unsafe, shell, donors, rng, attempts=60):
    lo_n, hi_n = CLASS_SPECS[mask_class][:2]
    if mask_class == "bilateral":
        return propose_bilateral(brain, unsafe, shell, donors, rng, attempts)
    candidates = region_candidates(brain, mask_class, shell)
    if len(candidates) == 0:
        return None
    for _ in range(attempts):
        target_voxels = float(np.exp(rng.uniform(np.log(lo_n), np.log(hi_n))))
        shape = (donor_shape(donors, target_voxels, rng)
                 if donors and rng.random() < 0.6 else irregular_shape(target_voxels, rng))
        center = candidates[int(rng.integers(len(candidates)))]
        mask, in_brain, kept = place(shape, center, brain, unsafe)
        if mask is None or kept < 0.75 * in_brain:
            continue
        mask = drop_fragments(mask)
        kept = int(mask.sum())
        if not lo_n <= kept <= hi_n:
            continue
        if mask_class == "territorial" and (mask & shell).sum() < 0.1 * kept:
            continue
        if components_ok(mask) and span_ok(mask):
            return mask
    return None


def propose_bilateral(brain, unsafe, shell, donors, rng, attempts):
    lo_n, hi_n = CLASS_SPECS["bilateral"][:2]
    midline = SHAPE[0] // 2
    for _ in range(attempts):
        first, second = rng.choice(BILATERAL_PARTS, 2)
        a = propose(str(first), brain, unsafe, shell, donors, rng, attempts=12)
        b = propose(str(second), brain, unsafe, shell, donors, rng, attempts=12)
        if a is None or b is None:
            continue
        side_a = np.argwhere(a)[:, 0].mean() < midline
        side_b = np.argwhere(b)[:, 0].mean() < midline
        if side_a == side_b:
            b = drop_fragments(b[::-1].copy() & brain & ~unsafe)
        mask = a | b
        n = int(mask.sum())
        if lo_n <= n <= hi_n and label(mask)[1] >= 2 and components_ok(mask) and span_ok(mask):
            return mask
    return None


_DONOR_CACHE = {}


def load_donors(donors_file):
    """Decompress the donor library once per worker process."""
    if not donors_file:
        return []
    key = str(donors_file)
    if key not in _DONOR_CACHE:
        with np.load(donors_file) as stored:
            _DONOR_CACHE[key] = [stored[k] for k in sorted(stored.files)]
    return _DONOR_CACHE[key]


def build_subject(task):
    row, image_file, out_file, seed, donors_file = task
    try:
        rng = np.random.default_rng(seed)
        donors = load_donors(donors_file)
        packed = np.load(image_file, mmap_mode="r")
        image = np.asarray(packed[0])
        injury = (np.asarray(packed[1]) & 1) != 0
        brain = brain_support(image)
        shell = brain & ~binary_erosion(brain, iterations=8)
        labels = injury.astype(np.uint8)
        slots = []
        for bit, mask_class in enumerate(MASK_CLASSES, start=1):
            mask = propose(mask_class, brain, injury, shell, donors, rng)
            if mask is None:
                continue
            labels |= mask.astype(np.uint8) << bit
            components = int(label(mask)[1])
            slots.append({"bit": bit, "class": mask_class, "voxels": int(mask.sum()),
                          "components": components})
        if len(slots) < 4:
            return {"ok": False, "subject": row["subject"], "domain": row["domain"],
                    "reason": f"placed only {len(slots)} mask classes"}
        np.save(out_file, labels)
        return {
            "ok": True, "file": Path(out_file).name, "image_file": str(image_file),
            "domain": row["domain"], "subject": row["subject"], "slots": slots,
            "counts": [s["voxels"] for s in slots],
            "injury_voxels": int(injury.sum()), "brain_voxels": int(brain.sum()),
        }
    except Exception as exc:  # recorded per subject; the run continues
        return {"ok": False, "subject": row.get("subject", "?"), "domain": row.get("domain", "?"),
                "reason": f"{type(exc).__name__}: {exc}"}


def collect_donors(source, rows, domains, limit, seed):
    """Real lesion shapes from the training split only."""
    rng = np.random.default_rng(seed)
    pool = [r for r in rows if r["domain"] in domains]
    rng.shuffle(pool)
    donors = []
    for row in pool:
        injury = (np.asarray(np.load(source / "train" / row["file"], mmap_mode="r")[1]) & 1) != 0
        if injury.sum() < 3000:
            continue
        # The packed injury bit is dilated; erode to recover the lesion outline.
        injury = binary_erosion(injury, iterations=3)
        labels, count = label(injury)
        for i in range(1, count + 1):
            comp = labels == i
            if comp.sum() < 3000:
                continue
            points = np.argwhere(comp)
            lo, hi = points.min(0), points.max(0) + 1
            if np.any(hi - lo > 150):
                continue
            donors.append(comp[tuple(slice(a, b) for a, b in zip(lo, hi))])
        if len(donors) >= limit:
            break
    return donors


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source-bank", type=Path, required=True,
                   help="Packed bank with train/val/test (or final_holdout) manifest.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--seed", type=int, default=20261229)
    p.add_argument("--donor-domains", default="atlas,arc")
    p.add_argument("--donor-limit", type=int, default=600)
    p.add_argument("--limit", type=int, help="Subjects per split, for a quick trial")
    p.add_argument("--splits", default=",".join(SPLITS))
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()

    source = a.source_bank.resolve()
    out = a.output.resolve()
    if out.exists() and any(out.iterdir()) and not a.overwrite:
        raise SystemExit(f"{out} is not empty; pass --overwrite to rebuild it")
    out.mkdir(parents=True, exist_ok=True)
    split_dirs = {"train": "train", "val": "val",
                  "test": "test" if (source / "test").is_dir() else "final_holdout"}
    manifests = {s: json.loads((source / split_dirs[s] / "manifest.json").read_text()) for s in SPLITS}
    subjects = {s: {r["subject"] for r in rows} for s, rows in manifests.items()}
    if subjects["train"] & subjects["val"] or subjects["train"] & subjects["test"] or subjects["val"] & subjects["test"]:
        raise SystemExit("Source bank splits share subjects")

    donor_domains = tuple(x for x in a.donor_domains.split(",") if x)
    donors = collect_donors(source, manifests["train"], donor_domains, a.donor_limit, a.seed)
    print(f"donor shapes from training split: {len(donors)}", flush=True)
    donors_file = out / "donors.npz"
    if donors:
        np.savez_compressed(donors_file, **{f"d{i:04d}": d for i, d in enumerate(donors)})

    rng = np.random.default_rng(a.seed)
    summary = {}
    for split in tuple(x for x in a.splits.split(",") if x):
        rows = manifests[split]
        if a.limit:
            # A quick trial still spans every domain: round-robin over domains.
            by_domain = {}
            for row in rows:
                by_domain.setdefault(row["domain"], []).append(row)
            queues = [list(v) for _, v in sorted(by_domain.items())]
            ordered = []
            while len(ordered) < a.limit and any(queues):
                for queue in queues:
                    if queue and len(ordered) < a.limit:
                        ordered.append(queue.pop(0))
            rows = ordered
        directory = out / split
        directory.mkdir(parents=True, exist_ok=True)
        tasks = []
        for row in rows:
            image_file = (source / split_dirs[split] / row["file"]).resolve()
            tasks.append((row, image_file, directory / row["file"],
                          int(rng.integers(2**31)), donors_file if donors else None))
        accepted, failures = [], []
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            futures = [pool.submit(build_subject, t) for t in tasks]
            for i, future in enumerate(as_completed(futures), 1):
                record = future.result()
                (accepted if record["ok"] else failures).append(record)
                if i % 100 == 0 or i == len(futures):
                    print(f"{split}: {i}/{len(futures)} done, {len(failures)} failed", flush=True)
        accepted.sort(key=lambda r: r["subject"])
        (directory / "manifest.json").write_text(json.dumps(accepted, indent=1))
        (directory / "failures.json").write_text(json.dumps(failures, indent=1))
        per_class = {c: sum(any(s["class"] == c for s in r["slots"]) for r in accepted) for c in MASK_CLASSES}
        summary[split] = {"subjects": len(accepted), "failures": len(failures), "subjects_with_class": per_class}
        print(split, json.dumps(summary[split]), flush=True)
    (out / "bank.json").write_text(json.dumps({
        "source_bank": str(source), "seed": a.seed, "classes": MASK_CLASSES,
        "class_specs": {k: list(v[:2]) for k, v in CLASS_SPECS.items()},
        "donor_domains": donor_domains, "donors": len(donors), "summary": summary,
        "policy": "source splits unchanged; masks exclude the source injury bit",
    }, indent=2))


if __name__ == "__main__":
    main()
