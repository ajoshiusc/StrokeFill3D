"""Build the 4 mm -> 2 mm anatomical guide used by the 1 mm stage.

Inference and the v2 training scripts both call these functions, so a guide
seen in training is produced exactly as it is at inference.

Guide policies
--------------
``v1``  Published checkpoints. A component that fits in 96 mm gets coarse
        guidance only in the central 96 mm of its 192 mm context, and voxels
        outside the brain are hidden. Wider components use the full guide and
        keep the background visible.
``v2``  Whole-brain checkpoints. Every component uses the full 192 mm guide,
        and only lesion voxels and padding outside the volume are hidden.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from strokefill3d.normal_prior.core import amp, coordinate_maps

from .coarse import coords_from_origin, sample as sample_coarse

ROI_SIZE = 192
GUIDE_POLICIES = ("v1", "v2")
STAGE2_STEPS = 20


def masked_pool(image, hidden, scale):
    """Average only observed voxels, and mark any pooled voxel that hides one."""
    valid = 1.0 - hidden
    visible = F.avg_pool3d(image * valid, scale, scale) / F.avg_pool3d(valid, scale, scale).clamp_min(0.05)
    hidden_s = F.max_pool3d(hidden, scale, scale) > 0
    return torch.where(hidden_s, 0.0, visible), hidden_s


def coarse_guide(coarse, image, hidden, target, origin, seed, *, steps=12, readout=0.75):
    """Sample the 4 mm flow for a (1, 1, 192, 192, 192) context; returns (1, 1, 48, 48, 48)."""
    visible4, hidden4 = masked_pool(image, hidden, 4)
    mask4 = F.max_pool3d(target, 4, 4) > 0
    coords4 = coords_from_origin(origin, (48,) * 3, spacing=4, device=image.device)[None]
    return sample_coarse(coarse, visible4, hidden4, mask4, coords4, seed=seed, steps=steps, readout=readout)


def stage2_inputs(image, hidden, target, guide4, origin, *, full_guide):
    """Return the 2 mm visible image, target mask, upsampled coarse guide and coordinates."""
    visible2, _ = masked_pool(image, hidden, 2)
    mask2 = F.max_pool3d(target, 2, 2) > 0
    if full_guide:
        guide2 = F.interpolate(guide4, size=visible2.shape[2:], mode="trilinear", align_corners=False)
    else:
        # v1 checkpoints were trained with only the central 96 mm of coarse guidance.
        guide2 = visible2.clone()
        guide2[..., 24:72, 24:72, 24:72] = F.interpolate(
            guide4[..., 12:36, 12:36, 12:36], size=(48,) * 3, mode="trilinear", align_corners=False
        )
    origin_t = torch.as_tensor(np.asarray(origin, dtype=np.float32), device=image.device)[None]
    coords2 = coordinate_maps(origin_t, tuple(visible2.shape[2:]), 2)
    return visible2, mask2, guide2, coords2


def stage2_forward(stage2, state, visible2, mask2, coords2, guide2, time):
    """Clean-image prediction of the 2 mm model; ``time`` is a (B,) tensor in [0, 1)."""
    return stage2(torch.cat([state, visible2, mask2.float(), coords2, guide2], 1), time * 1000.0)


def sample_stage2(stage2, visible2, mask2, coords2, guide2, seed, *, endpoint_step=15):
    """Euler-integrate the 2 mm flow and read the clean head at ``endpoint_step``/20."""
    if not 0 <= endpoint_step < STAGE2_STEPS:
        raise ValueError(f"stage2 endpoint step must be in [0, {STAGE2_STEPS - 1}]")
    device = visible2.device
    generator = torch.Generator(device=device).manual_seed(int(seed))
    noise = torch.randn(visible2.shape, generator=generator, device=device)
    state = torch.where(mask2, noise, visible2)
    clean = state
    for step in range(endpoint_step + 1):
        time_value = step / STAGE2_STEPS
        time = state.new_full((state.shape[0],), time_value)
        with amp(device):
            clean = stage2_forward(stage2, state, visible2, mask2, coords2, guide2, time).float()
        if step == endpoint_step:
            break
        velocity = (clean - state) / max(1.0 - time_value, 0.05)
        state = torch.where(mask2, state + velocity / STAGE2_STEPS, visible2)
    return torch.where(mask2, clean.clamp(-1, 1), visible2)


@torch.inference_mode()
def make_guide_tensor(
    coarse,
    stage2,
    image,
    hidden,
    target,
    origin,
    seed,
    *,
    full_guide,
    coarse_steps=12,
    coarse_readout=0.75,
    stage2_endpoint_step=15,
):
    """Generate a 192 mm guide at 1 mm from (1, 1, 192, 192, 192) device tensors.

    ``image`` is normalized to [-1, 1]; ``hidden`` marks every voxel the models
    may not see; ``target`` marks the component to generate. Returns a tensor
    of the same shape on the same device.
    """
    guide4 = coarse_guide(coarse, image, hidden, target, origin, seed,
                          steps=coarse_steps, readout=coarse_readout)
    visible2, mask2, guide2, coords2 = stage2_inputs(image, hidden, target, guide4, origin,
                                                     full_guide=full_guide)
    pred2 = sample_stage2(stage2, visible2, mask2, coords2, guide2, int(seed) + 1,
                          endpoint_step=stage2_endpoint_step)
    return F.interpolate(pred2, size=tuple(image.shape[2:]), mode="trilinear", align_corners=False)


def make_guide(coarse, stage2, image_roi, hidden_roi, target_roi, origin, seed, **options):
    """Numpy front end of :func:`make_guide_tensor`; returns a (192,)*3 float32 array."""
    device = next(coarse.parameters()).device
    image = torch.from_numpy(np.ascontiguousarray(image_roi, dtype=np.float32))[None, None].to(device)
    hidden = torch.from_numpy(np.asarray(hidden_roi, dtype=np.float32))[None, None].to(device)
    target = torch.from_numpy(np.asarray(target_roi, dtype=np.float32))[None, None].to(device)
    guide = make_guide_tensor(coarse, stage2, image, hidden, target, origin, seed, **options)
    return guide[0, 0].cpu().numpy()


def roi_start(lo, hi, size=ROI_SIZE):
    """Start of the context window centred on the voxel bounds [lo, hi).

    Rounding the centre can leave a component one voxel short of the window
    when it spans exactly ``size``; shift only that case so it fits.
    """
    lo, hi = np.asarray(lo, dtype=int), np.asarray(hi, dtype=int)
    center = np.rint((lo + hi - 1) / 2.0).astype(int)
    return np.clip(center - size // 2, hi - size, lo)


def extract(array, start, size, fill):
    """Extract a cubic patch, padding outside the volume with ``fill``."""
    start = np.asarray(start, dtype=int)
    shape = np.asarray(array.shape)
    lo = np.maximum(start, 0)
    hi = np.minimum(start + size, shape)
    patch = np.full((size,) * 3, fill, dtype=array.dtype)
    if np.any(hi <= lo):
        return patch
    dst = tuple(slice(int(a - s), int(b - s)) for a, b, s in zip(lo, hi, start))
    src = tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))
    patch[dst] = array[src]
    return patch


def roi_hidden(missing_roi, brain_roi, *, policy, full_guide):
    """Voxels the guide models may not see, per checkpoint generation."""
    if policy == "v2" or full_guide:
        # Keep the acquired background visible; hide lesions and padding only.
        return missing_roi
    return missing_roi | ~brain_roi
