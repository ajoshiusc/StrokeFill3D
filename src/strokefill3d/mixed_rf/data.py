"""Brain-normalized targets, whole-patch lesion exclusion, balanced domains."""

import csv
import collections
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt,
    maximum_filter,
    minimum_filter,
)
from torch.utils.data import Dataset

from strokefill3d.normal_prior.data import NormalPatches, check_grid, cortical_mask


MNI_SHAPE = (197, 233, 189)
MNI_AFFINE = np.array(
    [[1, 0, 0, -98], [0, 1, 0, -134], [0, 0, 1, -72], [0, 0, 0, 1]],
    dtype=np.float64,
)
TISSUE_NAMES = ("GM", "WM", "CSF")


def load_tissue_prior_maps(directory):
    """Load GM/WM/CSF probabilities for the exact training MNI grid."""
    directory = Path(directory)
    maps = []
    for name in TISSUE_NAMES:
        path = directory / f"{name}.nii.gz"
        if not path.is_file():
            raise FileNotFoundError(path)
        nii = nib.load(str(path))
        if tuple(nii.shape) != MNI_SHAPE or not np.allclose(
            nii.affine, MNI_AFFINE, atol=1e-4
        ):
            raise ValueError(f"{name} prior is not on MNI152NLin2009aSym 1-mm grid")
        values = np.asarray(nii.dataobj, dtype=np.float32)
        if (
            not np.isfinite(values).all()
            or values.min() < -1e-5
            or values.max() > 1.001
        ):
            raise ValueError(f"Invalid probability values in {path}")
        maps.append(values)
    return torch.from_numpy(np.stack(maps))


def crop_tissue_prior_maps(priors, origins, shape):
    """Crop batch-aligned probability maps from MNI RAS origins; pad outside with 0."""
    if priors.ndim != 4 or priors.shape[0] != 3:
        raise ValueError("Expected tissue maps with shape [3, X, Y, Z]")
    if origins.ndim != 2 or origins.shape[1] != 3 or len(shape) != 3:
        raise ValueError("Expected [batch,3] origins and a 3D crop shape")
    starts = torch.round(
        origins.float()
        - torch.tensor([-98.0, -134.0, -72.0], device=origins.device)[None]
    ).long()
    axes = [torch.arange(n, device=origins.device) for n in shape]
    ix = starts[:, 0, None, None, None] + axes[0][None, :, None, None]
    iy = starts[:, 1, None, None, None] + axes[1][None, None, :, None]
    iz = starts[:, 2, None, None, None] + axes[2][None, None, None, :]
    valid = (
        (ix >= 0)
        & (ix < priors.shape[1])
        & (iy >= 0)
        & (iy < priors.shape[2])
        & (iz >= 0)
        & (iz < priors.shape[3])
    )
    ix = ix.clamp(0, priors.shape[1] - 1)
    iy = iy.clamp(0, priors.shape[2] - 1)
    iz = iz.clamp(0, priors.shape[3] - 1)
    crops = torch.stack([prior[ix, iy, iz] for prior in priors], dim=1)
    return crops * valid[:, None].to(crops.dtype)


def read_rows(path):
    with open(path, newline="") as stream:
        return list(csv.DictReader(stream))


def observed_validation_target(case, rows):
    """Exclude synthetic hidden voxels when deriving validation intensity scale."""
    row = next(r for r in rows if r["healthy_t1"] == case["source"])
    raw = np.asarray(nib.load(row["healthy_t1"]).dataobj, dtype=np.float32)
    brain = (
        np.asarray(nib.load(row["brain_mask"]).dataobj) > 0
        if row.get("brain_mask")
        else raw > 0
    )
    lesion = np.asarray(nib.load(row["exclude_mask"]).dataobj) > 0
    valid = brain & (distance_transform_edt(~lesion) > 5)
    shape = case["target"].shape[1:]
    sl = tuple(slice(int(s), int(s + n)) for s, n in zip(case["starts"], shape))
    local = valid[sl]
    local[case["mask"][0].numpy() > 0] = False
    lo, hi = np.percentile(raw[valid], [1, 99])
    patch = np.clip(2 * (raw[sl] - lo) / (hi - lo) - 1, -1, 1).astype(np.float32)
    patch[~brain[sl]] = -1
    return torch.from_numpy(patch[None])


class CleanDomain(NormalPatches):
    def load(self, index):
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        row = self.rows[index]
        im, lm = nib.load(row["healthy_t1"]), nib.load(row["exclude_mask"])
        check_grid(im, lm)
        expected = np.eye(4)
        expected[:3, 3] = [-98, -134, -72]
        if im.shape != (197, 233, 189) or not np.allclose(
            im.affine, expected, atol=1e-3
        ):
            raise ValueError("Mixed training requires the canonical 1-mm MNI grid")
        raw = np.asarray(im.dataobj, dtype=np.float32)
        lesion = np.asarray(lm.dataobj) > 0
        if row.get("brain_mask"):
            bm = nib.load(row["brain_mask"])
            check_grid(im, bm)
            brain = np.asarray(bm.dataobj) > 0
        else:
            brain = raw > 0
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite T1")
        excluded = distance_transform_edt(~lesion) <= self.margin
        observed = brain & ~excluded
        if observed.sum() < 10000:
            raise ValueError("Too little observed brain")
        lo, hi = np.percentile(raw[observed], [1, 99])
        if hi <= lo:
            raise ValueError("Degenerate intensity range")
        a = np.clip(2 * (raw - lo) / (hi - lo) - 1, -1, 1).astype(np.float32)
        a[~brain] = -1
        surface = brain & ~binary_erosion(brain, iterations=6)
        cerebral = (np.arange(a.shape[2]) + im.affine[2, 3])[None, None, :] > -10
        points = np.argwhere((brain & cerebral)[::4, ::4, ::4]) * 4
        cortex = np.argwhere((surface & cerebral)[::3, ::3, ::3]) * 3
        integral = np.pad(
            excluded.astype(np.int32)
            .cumsum(0, dtype=np.int32)
            .cumsum(1, dtype=np.int32)
            .cumsum(2, dtype=np.int32),
            ((1, 0),) * 3,
        )
        value = (a, im.affine.copy(), integral, points, cortex)
        self.cache[index] = value
        while len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return value


class MixedPatches(Dataset):
    def __init__(
        self, manifest, patch_size, seed=2026, cache_size=2, structure_masks=False
    ):
        rows = read_rows(manifest)
        self.seed = seed
        self.structure_masks = structure_masks
        self.domains = sorted({r["domain"] for r in rows})
        self.datasets = {}
        for domain in self.domains:
            ds = CleanDomain(manifest, patch_size, seed, 5, cache_size)
            ds.rows = [r for r in ds.rows if r["domain"] == domain]
            self.datasets[domain] = ds
        # Half ATLAS; other half shared equally among external domains.
        self.weights = np.array(
            [len(self.domains) - 1 if d == "atlas" else 1 for d in self.domains], float
        )
        self.weights /= self.weights.sum()
        self.donors = [r["exclude_mask"] for r in rows]
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        rng = np.random.default_rng(self.seed + int(index))
        domain = self.domains[int(rng.choice(len(self.domains), p=self.weights))]
        ds = self.datasets[domain]
        for attempt in range(32):
            case = ds[int(index) + attempt * 7919]
            try:
                mask = cortical_mask(
                    case["target"], case["origin"], self.donors, rng, real_only=True
                )
            except ValueError:
                continue
            case.update(mask=mask, domain=domain)
            if self.structure_masks:
                patch = case["target"][0].numpy()
                foreground = patch > -0.95
                if not foreground.any():
                    continue
                depth = distance_transform_edt(foreground)
                intensity_cut = np.quantile(patch[foreground], 0.65)
                wm = (
                    (patch > intensity_cut)
                    & (depth > 4)
                    & ((maximum_filter(patch, 5) - minimum_filter(patch, 5)) < 0.26)
                )
                case["cortex"] = torch.from_numpy((depth <= 19)[None].astype(np.float32))
                case["wm"] = torch.from_numpy(wm[None].astype(np.float32))
            return case
        raise RuntimeError(
            f"Cannot place real cortical masks in {domain} clean patches"
        )


def validate_splits(train, val, test):
    groups = [read_rows(p) for p in (train, val, test)]
    required = {"healthy_t1", "exclude_mask", "subject", "domain"}
    for rows in groups:
        if not rows or not required.issubset(rows[0]):
            raise ValueError("Empty or invalid manifest")
        for r in rows:
            for k in ["healthy_t1", "exclude_mask"] + (
                ["brain_mask"] if r.get("brain_mask") else []
            ):
                if not Path(r[k]).is_file():
                    raise FileNotFoundError(r[k])
            if "inpaint" in Path(r["healthy_t1"]).name.lower():
                raise ValueError("Generated MRI cannot be a target")
    for i, a in enumerate(groups):
        for b in groups[i + 1 :]:
            for key in ["subject", "healthy_t1", "exclude_mask"]:
                if {r[key] for r in a} & {r[key] for r in b}:
                    raise ValueError(f"{key} leakage across splits")
    return groups


def cohort_summary(directory, require_ready=True):
    """Check the frozen full-cohort contract before a long run starts."""
    directory = Path(directory)
    meta = json.loads((directory / "dataset.json").read_text())
    counts = {}
    for split in ("train", "val", "test"):
        path = directory / (split + ".csv")
        counts[split] = dict(collections.Counter(r["domain"] for r in read_rows(path)))
        if require_ready:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if meta.get("manifest_sha256", {}).get(split) != digest:
                raise ValueError("Cohort manifest is incomplete or changed; rerun preparation/audit")
    if require_ready:
        if not meta.get("complete") or not meta.get("audit_complete"):
            raise ValueError("Full-cohort preparation and patch audit must finish before training")
        for domain in ("atlas", "episurg", "epibios", "arc"):
            if counts["train"].get(domain, 0) < 10:
                raise ValueError(f"Long run requires >=10 training subjects from {domain}; pilot manifest refused")
            if min(counts[s].get(domain, 0) for s in ("val", "test")) < 2:
                raise ValueError(f"Need separate validation and test subjects in {domain}")
    return counts
