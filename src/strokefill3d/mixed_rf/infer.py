"""Direct conditional RF inpainting of a prepared MNI-space T1 case."""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import binary_dilation, distance_transform_edt

from strokefill3d.normal_prior.core import coordinate_maps, file_hash, make_prior
from strokefill3d.normal_prior.data import check_grid
from strokefill3d.normal_prior.external_infer import extract_patch, plan_tiles
from strokefill3d.normal_prior.io import atomic_json

from .core import sample, sample_with_reduced_mottling, velocity
from .data import crop_tissue_prior_maps, load_tissue_prior_maps


def _extract_tensor(volume, start, size=96, fill=-1.0):
    patch = volume.new_full((1, volume.shape[1], size, size, size), fill)
    shape = np.asarray(volume.shape[2:])
    lo = np.maximum(start, 0)
    hi = np.minimum(np.asarray(start) + size, shape)
    if np.any(hi <= lo):
        return patch
    src = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    dst = tuple(slice(int(a - s), int(b - s)) for a, b, s in zip(lo, hi, start))
    patch[(slice(None), slice(None), *dst)] = volume[(slice(None), slice(None), *src)]
    return patch


def _tile_taper(size, device):
    axes = np.indices((size,) * 3, sparse=True)
    margin = np.minimum.reduce(
        np.broadcast_arrays(*[np.minimum(axis, size - 1 - axis) for axis in axes])
    )
    weights = np.clip((margin - 10) / 26, 0, 1).astype(np.float32) ** 2
    return torch.from_numpy(weights).to(device)[None, None]


@torch.no_grad()
def shared_volume_cortex_blend(
    model, normalized, missing, brain, affine, device, tissue_prior_volume, seed, blend
):
    """Blend overlapping-tile RF updates through one shared noisy volume state."""
    size = 96
    image = torch.from_numpy(normalized.copy())[None, None].to(device)
    mask = torch.from_numpy(missing.astype(np.float32))[None, None].to(device)
    plans = plan_tiles(missing)
    taper = _tile_taper(size, device)
    tiles = []
    baseline_sum = np.zeros_like(normalized, dtype=np.float32)
    baseline_weight = np.zeros_like(normalized, dtype=np.float32)

    for start, _ in plans:
        local_mask = extract_patch(missing, start, fill=False)
        local_image = np.where(
            local_mask, 0, extract_patch(normalized, start, fill=-1)
        ).astype(np.float32)
        image_patch = torch.from_numpy(local_image[None, None]).to(device)
        mask_patch = torch.from_numpy(local_mask[None, None].astype(np.float32)).to(device)
        origin = affine[:3, :3] @ start + affine[:3, 3]
        origin_tensor = torch.tensor(origin, dtype=torch.float32, device=device)[None]
        coords = coordinate_maps(origin_tensor, (size,) * 3, 1)
        tissue = (
            crop_tissue_prior_maps(tissue_prior_volume, origin_tensor, (size,) * 3)
            if tissue_prior_volume is not None
            else None
        )
        tiles.append((start, image_patch, mask_patch, coords, tissue))

        patch_sum = torch.zeros_like(image_patch)
        for offset in range(4):
            patch_sum += sample(
                model,
                image_patch,
                mask_patch,
                origin_tensor,
                seed=seed + offset + len(tiles) - 1,
                tissue_priors=tissue,
                endpoint_step=15,
            ) / 4
        local_weight = (taper * mask_patch)[0, 0].cpu().numpy()
        support = local_mask & (local_weight > 0)
        local_points = np.argwhere(support)
        global_points = local_points + start
        local_index = tuple(local_points.T)
        global_index = tuple(global_points.T)
        baseline_sum[global_index] += patch_sum[0, 0].cpu().numpy()[local_index] * local_weight[local_index]
        baseline_weight[global_index] += local_weight[local_index]

    if np.any(missing & (baseline_weight <= 0)):
        raise RuntimeError("Independent RF tiles left masked voxels uncovered")
    baseline = normalized.copy()
    baseline[missing] = baseline_sum[missing] / baseline_weight[missing]

    taper_mask = taper
    shared_samples = []
    for offset in range(4):
        generator = torch.Generator(device=device).manual_seed(seed + offset)
        state = torch.where(mask.bool(), torch.randn(image.shape, generator=generator, device=device), image)
        for step in range(16):
            time = step / 20
            dt = 0.05 if step < 15 else 1 - time
            velocity_sum = torch.zeros_like(state)
            weight_sum = torch.zeros_like(state)
            for start, image_patch, mask_patch, coords, tissue in tiles:
                state_patch = _extract_tensor(state, start, size, fill=-1.0)
                field = velocity(model, state_patch, image_patch, mask_patch, coords, time, tissue)
                local_weight = taper_mask * mask_patch
                lo = np.maximum(start, 0)
                hi = np.minimum(np.asarray(start) + size, np.asarray(normalized.shape))
                global_slices = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
                local_slices = tuple(slice(int(a - s), int(b - s)) for a, b, s in zip(lo, hi, start))
                src = (slice(None), slice(None), *local_slices)
                dst = (slice(None), slice(None), *global_slices)
                velocity_sum[dst] += field[src] * local_weight[src]
                weight_sum[dst] += local_weight[src]
            if torch.any(mask.bool() & (weight_sum <= 0)):
                raise RuntimeError("Shared-volume RF tiles left masked voxels uncovered")
            state = torch.where(mask.bool(), state + dt * velocity_sum / weight_sum.clamp_min(1e-8), image)
        shared_samples.append(state)
    shared = torch.stack(shared_samples).mean(0)[0, 0].cpu().numpy()

    depth = distance_transform_edt(brain)
    cortex = missing & brain & (depth <= 19)
    result = baseline.copy()
    result[cortex] += blend * (shared[cortex] - baseline[cortex])
    return result, len(plans)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=909)
    p.add_argument("--dilation", type=int, default=2)
    p.add_argument(
        "--reduce-mottling",
        action="store_true",
        help="Average four early RF estimates per tile to reduce seed-dependent texture",
    )
    p.add_argument(
        "--shared-volume-cortex-blend",
        type=float,
        default=None,
        help="Use shared-volume RF updates and blend this fraction into cortex (0..1); evaluated candidate is 0.35",
    )
    a = p.parse_args()
    if a.dilation < 0 or (
        a.shared_volume_cortex_blend is not None
        and not 0 <= a.shared_volume_cortex_blend <= 1
    ):
        raise ValueError("Invalid dilation or shared-volume blend")
    if a.reduce_mottling and a.shared_volume_cortex_blend is not None:
        raise ValueError("Choose one inference mode: reduce-mottling or shared-volume blend")
    prep = a.prepared / "preprocessing.json"
    if prep.exists():
        qc = json.loads(prep.read_text())["qc"]
        if (
            qc["brain_mask_dice_with_template"] < 0.8
            or qc["nonpositive_jacobian_voxels_in_brain"]
        ):
            raise ValueError("Preprocessing QC failed")
    nii = nib.load(a.prepared / "t1_brain_training.nii.gz")
    ln = nib.load(a.prepared / "lesion_training.nii.gz")
    bn = nib.load(a.prepared / "brain_mask_training.nii.gz")
    check_grid(nii, ln)
    check_grid(nii, bn)
    if nii.shape != (197, 233, 189) or not np.allclose(
        nii.affine[:3, 3], [-98, -134, -72], atol=1e-3
    ):
        raise ValueError("Expected canonical MNI grid")
    raw = np.asarray(nii.dataobj, dtype=np.float32)
    brain = np.asarray(bn.dataobj) > 0
    lesion = np.asarray(ln.dataobj) > 0
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite input")
    missing = (
        binary_dilation(lesion, iterations=a.dilation) if a.dilation else lesion
    ) & brain
    if not missing.any():
        raise ValueError("Empty inpaint mask")
    observed = brain & (distance_transform_edt(~lesion) > max(5, a.dilation))
    lo, hi = np.percentile(raw[observed], [1, 99])
    if hi <= lo:
        raise ValueError("Degenerate intensities")
    norm = np.clip(2 * (raw - lo) / (hi - lo) - 1, -1, 1).astype(np.float32)
    norm[~brain] = -1
    saved = torch.load(a.run / "best.pt", map_location="cpu", weights_only=True)
    if saved.get("kind") not in {
        "mixed_conditional_image_rf_3d_v1",
        "mixed_conditional_image_rf_3d_v2_tissue",
        "mixed_conditional_image_rf_3d_v3_cortical_structure",
    } or saved["patch_size"] != [96, 96, 96]:
        raise ValueError("Expected trained mixed RF96 checkpoint")
    if saved["identity"].get("functional_only"):
        raise ValueError("Preflight checkpoints are not trained models")
    device = torch.device(a.device)
    model = make_prior(saved["model_config"]).to(device).eval()
    model.load_state_dict(saved["model"])
    tissue_prior_volume = None
    prior_hashes = saved["identity"].get("tissue_prior_hashes")
    if prior_hashes is not None:
        prior_dir = Path(saved["identity"]["config"]["tissue_prior_dir"])
        actual_hashes = {
            name: file_hash(prior_dir / f"{name}.nii.gz")
            for name in ("GM", "WM", "CSF")
        }
        if actual_hashes != prior_hashes:
            raise ValueError("MNI tissue prior files differ from the trained run")
        tissue_prior_volume = load_tissue_prior_maps(prior_dir).to(device)
    if (saved["model_config"]["in_channels"] == 9) != (tissue_prior_volume is not None):
        raise ValueError("Checkpoint tissue conditioning does not match available priors")
    result = raw.copy()
    if a.shared_volume_cortex_blend is not None:
        generated, tile_count = shared_volume_cortex_blend(
            model,
            norm,
            missing,
            brain,
            nii.affine,
            device,
            tissue_prior_volume,
            a.seed,
            a.shared_volume_cortex_blend,
        )
        fill = (generated + 1) / 2 * (hi - lo) + lo
        result[missing] = fill[missing]
        coverage = missing.astype(np.uint8)
        plans = [None] * tile_count
        print(f"shared_volume_tiles={tile_count}", flush=True)
    else:
        sampler = sample_with_reduced_mottling if a.reduce_mottling else sample
        plans = plan_tiles(missing)
        coverage = np.zeros(raw.shape, np.uint8)
        for i, (start, owned) in enumerate(plans):
            m = extract_patch(missing, start, fill=False)
            context = np.where(m, 0, extract_patch(norm, start, fill=-1)).astype(np.float32)
            origin = nii.affine[:3, :3] @ start + nii.affine[:3, 3]
            origin_tensor = torch.tensor(origin, dtype=torch.float32, device=device)[None]
            tissue_priors = (
                crop_tissue_prior_maps(tissue_prior_volume, origin_tensor, m.shape)[0:1]
                if tissue_prior_volume is not None
                else None
            )
            pred = sampler(
                model,
                torch.from_numpy(context[None, None]).to(device),
                torch.from_numpy(m[None, None].astype(np.float32)).to(device),
                origin_tensor,
                a.seed + i,
                tissue_priors=tissue_priors,
            )
            local = owned - start
            fill = pred[0, 0].cpu().numpy()[tuple(local.T)]
            result[tuple(owned.T)] = (fill + 1) / 2 * (hi - lo) + lo
            coverage[tuple(owned.T)] += 1
            print(f"tile={i + 1}/{len(plans)}", flush=True)
    if (
        not np.isfinite(result).all()
        or not np.array_equal(result[~missing], raw[~missing])
        or not np.all(coverage[missing] == 1)
    ):
        raise RuntimeError("Invalid output or coverage")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    header = nii.header.copy()
    header.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(result, nii.affine, header), a.output)
    nib.save(
        nib.Nifti1Image(missing.astype(np.uint8), nii.affine),
        str(a.output) + ".mask.nii.gz",
    )
    atomic_json(
        {
            "step": saved["step"],
            "tiles": len(plans),
            "outside_mask_max_error": 0,
            "normalization_percentiles": [float(lo), float(hi)],
            "seed": a.seed,
            "dilation": a.dilation,
            "model_kind": saved["kind"],
            "tissue_prior_hashes": prior_hashes,
            "reduce_mottling": a.reduce_mottling,
            "shared_volume_cortex_blend": a.shared_volume_cortex_blend,
        },
        str(a.output) + ".json",
    )


if __name__ == "__main__":
    main()
