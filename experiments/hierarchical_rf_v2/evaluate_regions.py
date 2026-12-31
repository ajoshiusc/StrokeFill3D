"""Region-stratified benchmark of model bundles and inference settings.

Synthetic masks of every class (and optional real lesion masks on the MNI
grid) are placed on intact held-out scans from a v2 bank split, so the true
tissue is known. Each configuration is run through the production
``inpaint_prepared`` code path. Metrics are computed inside the filled region
in units of the scan's robust (1-99 %) intensity range:

``mae``        mean absolute error
``mae_deep``   error at least 10 mm inside the fill
``mae_edge``   error within 4 mm of the fill boundary
``grad``       error of intensity gradients (structure / sharpness)
``texture``    std of the fill / std of the truth, at least 5 mm inside (1 = matched)

Example::

    python evaluate_regions.py --bank-root BANK --output OUT \\
        --bundle published=hf --bundle v2=/runs/v2_bundle \\
        --variant default=contralateral_mode:whole --variant component=contralateral_mode:component \\
        --variant full=contralateral_mode:whole,stage3_endpoint_step:20,stage2_endpoint_step:19 \\
        --extra-mask tbi=/path/inpaint_mask_MNI.nii.gz
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt

from common import MASK_CLASSES, MNI_ORIGIN, SHAPE, Bank, split_list
from remask_bank import brain_support
from strokefill3d.hierarchical_rf.infer import inpaint_prepared
from strokefill3d.hierarchical_rf.models import resolve_checkpoints

AFFINE = np.diag([1.0, 1.0, 1.0, 1.0])
AFFINE[:3, 3] = MNI_ORIGIN
METRICS = ("mae", "mae_deep", "mae_edge", "grad", "texture")
OPTION_TYPES = {"contralateral_mode": str, "coarse_readout": float,
                "stage2_endpoint_step": int, "stage3_endpoint_step": int}


def parse_pairs(items, what):
    pairs = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--{what} expects NAME=VALUE, got {item!r}")
        name, value = item.split("=", 1)
        pairs[name] = value
    return pairs


def parse_variant(text):
    options = {}
    for part in filter(None, text.split(",")):
        key, value = part.split(":", 1)
        if key not in OPTION_TYPES:
            raise SystemExit(f"Unknown inference option {key!r}; choose from {sorted(OPTION_TYPES)}")
        options[key] = OPTION_TYPES[key](value)
    return options


def pick_subjects(bank, count):
    """Round-robin over domains so a small benchmark still covers all of them."""
    queues = [list(rows) for _, rows in sorted(bank.groups.items())]
    chosen = []
    while len(chosen) < count and any(queues):
        for queue in queues:
            if queue and len(chosen) < count:
                chosen.append(queue.pop(0))
    return chosen


def write_prepared(folder, raw, brain, mask):
    folder.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(raw, AFFINE), folder / "t1_brain_training.nii.gz")
    nib.save(nib.Nifti1Image(brain.astype(np.uint8), AFFINE), folder / "brain_mask_training.nii.gz")
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), AFFINE), folder / "lesion_training.nii.gz")
    (folder / "preprocessing.json").write_text(json.dumps({
        "qc": {"brain_mask_dice_with_template": 1.0, "nonpositive_jacobian_voxels_in_brain": 0},
        "note": "benchmark case already on the MNI152NLin2009aSym 1 mm grid"}))


def score(truth, filled, region, lo, hi):
    scale = float(hi - lo)
    err = np.abs(filled - truth) / scale
    depth = distance_transform_edt(region)
    deep, edge, inner = region & (depth >= 10), region & (depth < 4), region & (depth >= 5)
    grads = []
    for axis in range(3):
        pair = region & np.roll(region, -1, axis)
        diff = np.abs(np.diff(filled, axis=axis, append=0) - np.diff(truth, axis=axis, append=0))
        grads.append(diff[pair] / scale)
    texture = float(filled[inner].std() / max(truth[inner].std(), 1e-6)) if inner.sum() > 500 else np.nan
    return {
        "mae": float(err[region].mean()),
        "mae_deep": float(err[deep].mean()) if deep.any() else np.nan,
        "mae_edge": float(err[edge].mean()),
        "grad": float(np.concatenate(grads).mean()),
        "texture": texture,
        "voxels": int(region.sum()),
        "deep_voxels": int(deep.sum()),
    }


def panel(path, truth, masked, outputs, region, vmax):
    """One PNG row: truth, masked input, then each configuration (order in settings.json)."""
    z = int(np.argmax(region.sum((0, 1))))
    edge = region[:, :, z] & ~binary_erosion(region[:, :, z])
    tiles = []
    for volume in [truth, masked, *outputs]:
        g = np.clip(volume[:, :, z] / vmax * 255, 0, 255).astype(np.uint8)
        rgb = np.stack([g, g, g], -1)
        rgb[edge] = (0, 255, 255)
        tiles.append(np.rot90(rgb))
    Image.fromarray(np.concatenate(tiles, 1)).save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bank-root", type=Path, required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--subjects", type=int, default=20)
    p.add_argument("--classes", default=",".join(MASK_CLASSES))
    p.add_argument("--domains", default=None, help="Comma list; default all domains in the split")
    p.add_argument("--bundle", action="append", default=[],
                   help="NAME=DIR with coarse/ stage2/ stage3/, or NAME=hf for the published release")
    p.add_argument("--variant", action="append", default=[],
                   help="NAME=key:value,... inference options (empty = defaults)")
    p.add_argument("--extra-mask", action="append", default=[],
                   help="NAME=PATH of a lesion mask on the 1 mm MNI grid, applied to every subject")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=909)
    p.add_argument("--keep-volumes", action="store_true")
    a = p.parse_args()

    bundles = parse_pairs(a.bundle or ["published=hf"], "bundle")
    variants = {k: parse_variant(v) for k, v in parse_pairs(a.variant or ["default=contralateral_mode:whole"], "variant").items()}
    for name, location in list(bundles.items()):
        if location == "hf":
            paths = resolve_checkpoints()
            bundles[name] = str(paths["coarse"].parent.parent)
    extra = {}
    for name, path in parse_pairs(a.extra_mask, "extra-mask").items():
        image = nib.load(path)
        if image.shape != SHAPE or not np.allclose(image.affine, AFFINE, atol=1e-3):
            raise SystemExit(f"{path} is not on the 1 mm MNI152NLin2009aSym grid {SHAPE}")
        extra[name] = np.asarray(image.dataobj) > 0

    manifest_rows = json.loads((a.bank_root / a.split / "manifest.json").read_text())
    domains = split_list(a.domains) if a.domains else tuple(sorted({r["domain"] for r in manifest_rows}))
    bank = Bank(a.bank_root, a.split, domains)
    classes = split_list(a.classes)
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "panels").mkdir(exist_ok=True)
    results_path = a.output / "results.jsonl"
    done = set()
    if results_path.is_file():
        for line in results_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["subject"], r["mask"], r["config"]))
    (a.output / "settings.json").write_text(json.dumps(
        {"bank": str(a.bank_root), "split": a.split, "bundles": bundles, "variants": variants,
         "extra_masks": parse_pairs(a.extra_mask, "extra-mask"), "classes": classes,
         "panel_columns": ["truth", "masked input"] + [f"{b}/{v}" for b in bundles for v in variants]},
        indent=2))

    with results_path.open("a") as results:
        for row in pick_subjects(bank, a.subjects):
            image_u8, labels = bank.load(row)
            raw = np.asarray(image_u8, dtype=np.float32)
            brain = brain_support(np.asarray(image_u8))
            injury = (np.asarray(labels) & 1) != 0
            masks = {s["class"]: (np.asarray(labels) & (1 << s["bit"])) != 0
                     for s in row["slots"] if s["class"] in classes}
            for name, m in extra.items():
                masks[name] = m & brain & ~injury
            for mask_name, mask in masks.items():
                configs = [(b, v) for b in bundles for v in variants
                           if (row["subject"], mask_name, f"{b}/{v}") not in done]
                if not configs or mask.sum() < 500:
                    continue
                case = a.output / "cases" / f"{row['subject'].replace(':', '_')}__{mask_name}"
                write_prepared(case / "prepared", raw, brain, mask)
                outputs = []
                for bundle, variant in configs:
                    out = case / f"{bundle}__{variant}.nii.gz"
                    inpaint_prepared(case / "prepared", out, model_dir=bundles[bundle], device=a.device,
                                     dilation=0, seed=a.seed, **variants[variant])
                    filled = np.asarray(nib.load(out).dataobj, dtype=np.float32)
                    region = np.asarray(nib.load(str(out) + ".mask.nii.gz").dataobj) > 0
                    lo, hi = json.loads(Path(str(out) + ".json").read_text())["normalization_percentiles"]
                    record = {"subject": row["subject"], "domain": row["domain"], "mask": mask_name,
                              "class": mask_name, "config": f"{bundle}/{variant}",
                              **score(raw, filled, region, lo, hi)}
                    results.write(json.dumps(record) + "\n")
                    results.flush()
                    outputs.append(filled)
                    print(json.dumps({k: record[k] for k in ("subject", "mask", "config", "mae", "mae_deep")}),
                          flush=True)
                panel(a.output / "panels" / f"{case.name}.png", raw, np.where(mask, 0, raw), outputs,
                      mask & brain, np.percentile(raw[brain], 99.5))
                if not a.keep_volumes:
                    shutil.rmtree(case)
    summarize_results(results_path, a.output)


def summarize_results(results_path, output):
    rows = [json.loads(x) for x in results_path.read_text().splitlines()]
    configs = sorted({r["config"] for r in rows})
    masks = sorted({r["mask"] for r in rows})
    summary = {}
    for config in configs:
        summary[config] = {}
        for mask in masks + ["ALL"]:
            sel = [r for r in rows if r["config"] == config and (mask == "ALL" or r["mask"] == mask)]
            if sel:
                summary[config][mask] = {m: float(np.nanmean([r[m] for r in sel])) for m in METRICS}
                summary[config][mask]["n"] = len(sel)
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    lines = []
    for metric in METRICS:
        lines += [f"\n### {metric}\n", "| config | " + " | ".join(masks + ["ALL"]) + " |",
                  "|---|" + "---|" * (len(masks) + 1)]
        for config in configs:
            cells = [f"{summary[config][m][metric]:.3f}" if m in summary[config] else "" for m in masks + ["ALL"]]
            lines.append(f"| {config} | " + " | ".join(cells) + " |")
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    print((output / "summary.md").read_text())


if __name__ == "__main__":
    main()
