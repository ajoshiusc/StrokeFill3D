"""Inference routines for the hierarchical 4 mm -> 2 mm -> 1 mm RF model."""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import binary_dilation, label

from strokefill3d.mixed_rf.core import sample as sample_fine
from strokefill3d.normal_prior.core import file_hash, make_prior
from strokefill3d.normal_prior.external_infer import extract_patch, plan_tiles
from strokefill3d.normal_prior.io import atomic_json

from .coarse import build_model as build_coarse
from .contralateral import (
    CONTRALATERAL_MODES,
    calibrate_intensity,
    make_component_reference,
    make_reference,
)
from .guide import ROI_SIZE, extract as _extract, make_guide, roi_hidden, roi_start as _roi_start
from .models import resolve_checkpoints

MNI_ORIGIN = np.array([-98.0, -134.0, -72.0], dtype=np.float32)
PATCH_SIZE = 96
STAGE3_STEPS = 20
ANCHOR_STEP = 9
STAGE2_TAGS = {"3d_hierarchical_2mm_v1": "v1", "3d_hierarchical_2mm_v2": "v2"}
STAGE3_TAGS = {"3d_hierarchical_guided_1mm_v1": "v1", "3d_hierarchical_guided_1mm_v2": "v2"}


def _load_bundle(model_paths, device):
    saved = {
        name: torch.load(path, map_location="cpu", weights_only=True)
        for name, path in model_paths.items()
    }
    stage2_generation = STAGE2_TAGS.get(saved["stage2"].get("rf"))
    stage3_generation = STAGE3_TAGS.get(saved["stage3"].get("rf"))
    if stage2_generation is None:
        raise ValueError("stage2 checkpoint is not a supported hierarchical 2 mm model")
    if stage3_generation is None:
        raise ValueError("stage3 checkpoint is not a supported guided 1 mm model")
    if stage3_generation == "v2" and stage2_generation != "v2":
        raise ValueError("A v2 (whole-brain) stage3 checkpoint requires the matching v2 stage2 checkpoint")
    if saved["stage3"]["model_config"].get("in_channels") != 7:
        raise ValueError("Unexpected stage3 channel layout")

    coarse = build_coarse().to(device).eval()
    coarse_state = saved["coarse"].get("state", saved["coarse"].get("ema"))
    if coarse_state is None:
        raise ValueError("coarse checkpoint has no EMA weights")
    coarse.load_state_dict(coarse_state)
    stage2 = make_prior(saved["stage2"]["model_config"]).to(device).eval()
    stage2.load_state_dict(saved["stage2"]["model"])
    stage3 = make_prior(saved["stage3"]["model_config"]).to(device).eval()
    stage3.load_state_dict(saved["stage3"]["model"])
    for model in (coarse, stage2, stage3):
        model.requires_grad_(False)
    # The 2 mm checkpoint decides how its guide was built during training.
    return (coarse, stage2, stage3), saved, stage2_generation


def _hierarchical_guide_volume(
    coarse, stage2, normalized, brain, missing, seed, *,
    policy="v1", coarse_readout=0.75, stage2_endpoint_step=15,
):
    """Build a spatial guide for every masked component using its full context."""
    if not missing.any():
        raise ValueError("The effective inpainting mask is empty")
    labels, count = label(missing)
    # Check every component before any model work, so an oversized one fails fast.
    components = []
    for component in range(1, count + 1):
        component_mask = labels == component
        points = np.argwhere(component_mask)
        lo, hi = points.min(axis=0), points.max(axis=0) + 1
        if np.any(hi - lo > ROI_SIZE):
            raise ValueError(
                f"Connected mask component {component} spans {tuple((hi-lo).tolist())} voxels; "
                "the trained 192 mm context cannot cover it. Split the component only if that "
                "matches the intended lesion, or use a smaller reviewed mask."
            )
        components.append((component, component_mask, points, lo, hi))

    guide_volume = np.where(brain, normalized, -1.0).astype(np.float32)
    full_guide_count = 0
    for component, component_mask, points, lo, hi in components:
        roi_start = _roi_start(lo, hi)
        image_roi = _extract(normalized, roi_start, ROI_SIZE, -1.0).astype(np.float32)
        brain_roi = _extract(brain, roi_start, ROI_SIZE, False).astype(bool)
        missing_roi = _extract(missing, roi_start, ROI_SIZE, True).astype(bool)
        target_roi = _extract(component_mask, roi_start, ROI_SIZE, False).astype(bool)
        full_guide = policy == "v2" or bool(np.any(hi - lo > PATCH_SIZE))
        full_guide_count += int(full_guide)
        # The missing crop hides padding and all lesions in either policy.
        hidden_roi = roi_hidden(missing_roi, brain_roi, policy=policy, full_guide=full_guide)
        origin = MNI_ORIGIN + roi_start.astype(np.float32)
        pred = make_guide(
            coarse,
            stage2,
            image_roi,
            hidden_roi,
            target_roi,
            origin,
            seed + component,
            full_guide=full_guide,
            coarse_readout=coarse_readout,
            stage2_endpoint_step=stage2_endpoint_step,
        )
        local = points - roi_start
        if not np.all((local >= 0) & (local < ROI_SIZE)):
            raise RuntimeError(f"Context window misplaced for mask component {component}")
        guide_volume[tuple(points.T)] = pred[tuple(local.T)]
    return guide_volume, count, full_guide_count


def _raised_cosine_window(size=PATCH_SIZE):
    """Smoothly downweight patch-edge predictions before overlap stitching."""
    axis = torch.arange(size, dtype=torch.float32)
    axis = torch.sin(torch.pi * (axis + 0.5) / size).square().clamp_min(1e-4)
    return axis[:, None, None] * axis[None, :, None] * axis[None, None, :]


def inpaint_prepared(
    prepared_dir,
    output,
    *,
    model_dir=None,
    model_repo=None,
    revision="main",
    cache_dir=None,
    device="cuda",
    dilation=2,
    seed=909,
    contralateral_guidance=True,
    threads=4,
    contralateral_mode="component",
    coarse_readout=0.75,
    stage2_endpoint_step=15,
    stage3_endpoint_step=15,
    save_guide=False,
):
    """Run the hierarchical model on a completed external preprocessing folder.

    ``contralateral_mode`` is ``component`` (default: each one-sided
    component with an intact mirror image), ``whole`` (the v1 behaviour: one
    large one-sided fill) or ``off``. ``contralateral_guidance=False`` also means off.
    ``stage3_endpoint_step`` 20 integrates the 1 mm flow to t = 1 instead of
    reading its clean-image estimate at step/20.
    """
    if threads < 1:
        raise ValueError("threads must be positive")
    if contralateral_mode not in CONTRALATERAL_MODES:
        raise ValueError(f"contralateral_mode must be one of {CONTRALATERAL_MODES}")
    if not contralateral_guidance:
        contralateral_mode = "off"
    if not 0.0 < coarse_readout < 1.0:
        raise ValueError("coarse_readout must be in (0, 1)")
    if not 0 <= stage2_endpoint_step < 20:
        raise ValueError("stage2_endpoint_step must be in [0, 19]")
    if not ANCHOR_STEP < stage3_endpoint_step <= STAGE3_STEPS:
        raise ValueError(f"stage3_endpoint_step must be in [{ANCHOR_STEP + 1}, {STAGE3_STEPS}]")
    fine_endpoint = None if stage3_endpoint_step == STAGE3_STEPS else int(stage3_endpoint_step)
    prepared = Path(prepared_dir)
    output = Path(output)
    prep_json = prepared / "preprocessing.json"
    if not prep_json.is_file():
        raise FileNotFoundError(f"Missing completed preprocessing record: {prep_json}")
    qc = json.loads(prep_json.read_text())["qc"]
    if qc["brain_mask_dice_with_template"] < 0.8 or qc["nonpositive_jacobian_voxels_in_brain"]:
        raise ValueError("Preprocessing registration QC failed")

    image_path = prepared / "t1_brain_training.nii.gz"
    mask_path = prepared / "lesion_training.nii.gz"
    brain_path = prepared / "brain_mask_training.nii.gz"
    image_nii, mask_nii, brain_nii = map(nib.load, (image_path, mask_path, brain_path))
    for other in (mask_nii, brain_nii):
        if image_nii.shape != other.shape or not np.allclose(image_nii.affine, other.affine, atol=1e-4):
            raise ValueError("Prepared T1, lesion mask and brain mask are not on the same grid")
    if image_nii.shape != (197, 233, 189) or not np.allclose(image_nii.affine[:3, 3], MNI_ORIGIN, atol=1e-3):
        raise ValueError("Expected canonical MNI152NLin2009aSym 1 mm grid")
    if not np.allclose(image_nii.affine[:3, :3], np.eye(3), atol=1e-3):
        raise ValueError("Expected axis-aligned RAS 1 mm grid")

    raw = np.asarray(image_nii.dataobj, dtype=np.float32)
    brain = np.asarray(brain_nii.dataobj) > 0
    original_mask = np.asarray(mask_nii.dataobj) > 0
    mask = binary_dilation(original_mask, iterations=dilation) if dilation else original_mask.copy()
    missing = mask & brain
    observed = brain & ~missing & (raw > 0)
    if observed.sum() < 10_000:
        raise ValueError("Too little observed brain remains for intensity normalization")
    lo, hi = np.percentile(raw[observed], [1, 99])
    if not hi > lo:
        raise ValueError("Degenerate observed T1 intensity range")
    normalized = np.clip(2.0 * (raw - lo) / (hi - lo) - 1.0, -1.0, 1.0).astype(np.float32)
    normalized[~brain] = -1.0
    normalized[missing] = 0.0

    model_paths = resolve_checkpoints(model_dir, model_repo, revision, cache_dir)
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    torch.set_num_threads(int(threads))
    (coarse, stage2, stage3), saved, guide_policy = _load_bundle(model_paths, target_device)
    guide_volume, component_count, full_guide_count = _hierarchical_guide_volume(
        coarse, stage2, normalized, brain, missing, seed,
        policy=guide_policy, coarse_readout=coarse_readout,
        stage2_endpoint_step=stage2_endpoint_step,
    )
    if save_guide:
        guide_header = image_nii.header.copy()
        guide_header.set_data_dtype(np.float32)
        guide_raw = np.where(missing, (guide_volume + 1.0) * 0.5 * (hi - lo) + lo, raw).astype(np.float32)
        nib.save(nib.Nifti1Image(guide_raw, image_nii.affine, guide_header), str(output) + ".guide.nii.gz")

    reference, calibration_region, component_records = None, missing, []
    if contralateral_mode == "whole":
        reference = make_reference(normalized, observed, missing, PATCH_SIZE)
    elif contralateral_mode == "component":
        reference, calibration_region, component_records = make_component_reference(
            normalized, observed, missing
        )
    if reference is not None:
        anchor_image, anchor_weight, depth = reference
        guide_weight = 0.65 * anchor_weight[missing]
        guide_volume[missing] = (
            (1 - guide_weight) * guide_volume[missing]
            + guide_weight * anchor_image[missing]
        )

    result = raw.copy()
    plans = plan_tiles(missing)
    accumulated = np.zeros(raw.shape, dtype=np.float32)
    accumulated_weight = np.zeros(raw.shape, dtype=np.float32)
    shared_noise_rng = torch.Generator(device="cpu").manual_seed(int(seed))
    shared_noise = torch.randn(raw.shape, generator=shared_noise_rng, dtype=torch.float32).numpy()
    tile_window = _raised_cosine_window().numpy()
    for tile_index, (start, _) in enumerate(plans):
        tile_mask = extract_patch(missing, start, fill=False)
        tile_image = np.where(
            tile_mask, 0.0, extract_patch(normalized, start, fill=-1.0)
        ).astype(np.float32)
        tile_guide = extract_patch(guide_volume, start, fill=-1.0).astype(np.float32)
        origin = torch.as_tensor(MNI_ORIGIN + start, dtype=torch.float32, device=target_device)[None]
        image_t = torch.from_numpy(tile_image[None, None]).to(target_device)
        mask_t = torch.from_numpy(tile_mask[None, None].astype(np.float32)).to(target_device)
        guide_t = torch.from_numpy(tile_guide[None, None]).to(target_device)
        tile_noise = _extract(shared_noise, start, PATCH_SIZE, 0.0)
        noise_t = torch.from_numpy(tile_noise[None, None]).to(target_device)
        anchor = {}
        if reference is not None:
            anchor = {
                "anchor_image": torch.from_numpy(
                    extract_patch(anchor_image, start)[None, None]
                ).to(target_device),
                "anchor_weight": torch.from_numpy(
                    extract_patch(anchor_weight, start)[None, None]
                ).to(target_device),
                "anchor_step": ANCHOR_STEP,
            }
        prediction = sample_fine(
            stage3,
            image_t,
            mask_t,
            origin,
            seed=seed + tile_index,
            steps=STAGE3_STEPS,
            tissue_priors=guide_t,
            endpoint_step=fine_endpoint,
            initial_noise=noise_t,
            **anchor,
        )[0, 0].cpu().numpy()
        local = np.argwhere(tile_mask)
        global_voxels = local + start
        inside = np.all((global_voxels >= 0) & (global_voxels < np.asarray(raw.shape)), axis=1)
        local, global_voxels = local[inside], global_voxels[inside]
        gidx = tuple(global_voxels.T)
        in_missing = missing[gidx]
        local, global_voxels = local[in_missing], global_voxels[in_missing]
        idx, gidx = tuple(local.T), tuple(global_voxels.T)
        weights = tile_window[idx]
        values = (prediction[idx] + 1.0) * 0.5 * (hi - lo) + lo
        accumulated[gidx] += values * weights
        accumulated_weight[gidx] += weights
        print(f"hierarchical tile {tile_index + 1}/{len(plans)}", flush=True)
    if not np.all(accumulated_weight[missing] > 0):
        raise RuntimeError("Hierarchical overlap stitching left fill voxels uncovered")
    result[missing] = accumulated[missing] / accumulated_weight[missing]
    intensity_calibration = {"applied": False, "reason": "no_contralateral_reference"}
    if reference is not None:
        intensity_calibration = calibrate_intensity(
            result, raw, observed, calibration_region, depth, lo, hi
        )
    if not np.array_equal(result[~missing], raw[~missing]):
        raise RuntimeError("Observed voxels changed during inference")
    if not np.isfinite(result).all():
        raise RuntimeError("Inpainting produced nonfinite values")

    output.parent.mkdir(parents=True, exist_ok=True)
    header = image_nii.header.copy()
    header.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(result, image_nii.affine, header), output)
    nib.save(nib.Nifti1Image(missing.astype(np.uint8), image_nii.affine), str(output) + ".mask.nii.gz")
    atomic_json(
        {
            "model": "StrokeFill3D hierarchical RF v1",
            "stages": {name: {"path": str(path), "sha256": file_hash(path), "step": saved[name].get("step")} for name, path in model_paths.items()},
            "effective_mask_voxels": int(missing.sum()),
            "mask_voxels_outside_brain": int((mask & ~brain).sum()),
            "mask_dilation_voxels": int(dilation),
            "components": int(component_count),
            "components_with_full_coarse_guide": full_guide_count,
            "guide_policy": guide_policy,
            "contralateral_guidance": {
                "enabled": contralateral_mode != "off",
                "mode": contralateral_mode,
                "applied": reference is not None,
                "guided_voxels": int(calibration_region.sum()) if reference is not None else 0,
                "components": component_records,
                "flow_anchor_step": ANCHOR_STEP if reference is not None else None,
            },
            "intensity_calibration": intensity_calibration,
            "tiles": int(len(plans)),
            "tile_stitching": "raised_cosine_weighted_overlap",
            "noise_coupling": "shared_spatial_gaussian",
            "flow_steps": {"coarse": 12, "stage2": stage2_endpoint_step + 1, "stage3": STAGE3_STEPS},
            "coarse_readout": float(coarse_readout),
            "stage2_endpoint_step": int(stage2_endpoint_step),
            "stage3_endpoint_step": int(stage3_endpoint_step),
            "guide_saved": bool(save_guide),
            "seed": int(seed),
            "normalization_percentiles": [float(lo), float(hi)],
            "outside_mask_max_error": 0.0,
            "output_space": "MNI152NLin2009aSym RAS 1 mm",
        },
        str(output) + ".json",
    )
    return output
