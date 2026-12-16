"""Anatomical guidance and intensity calibration for extensive unilateral fills."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter


def make_reference(normalized, observed, missing, patch_size):
    """Use observed opposite-side voxels on the symmetric 1 mm MNI grid."""
    count = int(missing.sum())
    # The training mask bank accepted at most 155,000 voxels. Use this option
    # for fills that also extend beyond the central fine-model window.
    if count <= 155_000:
        return None
    points = np.nonzero(missing)
    if max(np.ptp(axis) + 1 for axis in points) <= patch_size:
        return None

    midline = missing.shape[0] // 2
    left = np.count_nonzero(points[0] < midline)
    right = np.count_nonzero(points[0] > midline)
    mirror_observed = observed[::-1]
    if max(left, right) < 0.9 * count or mirror_observed[missing].mean() < 0.85:
        return None

    # Smooth with normalized weights so missing or out-of-brain voxels on the
    # opposite side cannot bleed into the source. Fade the cue near the lesion edge.
    support = gaussian_filter(mirror_observed.astype(np.float32), sigma=0.8)
    source = gaussian_filter(np.where(mirror_observed, normalized[::-1], 0), sigma=0.8)
    source /= support.clip(min=0.01)
    depth = distance_transform_edt(missing)
    weight = np.clip((support - 0.8) / 0.18, 0, 1)
    weight *= np.minimum(depth / 10.0, 1)
    return source, weight, depth


def calibrate_intensity(result, raw, observed, missing, depth, lo, hi):
    """Correct a dark fill using a bounded, monotonic intensity mapping."""
    fill = result[missing]
    mask_depth = depth[missing]
    support = observed[::-1][missing] & (mask_depth >= 5)
    if support.sum() < 10_000:
        return {"applied": False, "reason": "insufficient_interior_reference"}

    quantiles = (10, 50, 85, 98)
    source = np.percentile(fill[support], quantiles)
    reference = np.percentile(raw[::-1][missing][support], quantiles)
    interval = float(hi - lo)
    if min(reference[1] - source[1], reference[2] - source[2]) < 0.04 * interval:
        return {"applied": False, "reason": "no_consistent_intensity_deficit"}
    if np.any(np.diff(source) < 0.005 * interval):
        return {"applied": False, "reason": "degenerate_generated_intensity_range"}

    shifts = np.clip(0.8 * (reference - source), 0, 0.18 * interval)
    shifts = np.minimum(shifts, np.maximum(hi - source, 0))
    shifts[0] = 0.0
    # Interpolate the correction. The lower tail stays dark, and clipping the
    # correction at the observed upper intensity avoids overshoot.
    correction = np.interp(fill, source, shifts, left=0.0)
    correction = np.minimum(correction, np.maximum(hi - fill, 0))
    fade = np.minimum(mask_depth / 8.0, 1.0)
    fade = fade * fade * (3.0 - 2.0 * fade)
    result[missing] = fill + fade * correction

    return {
        "applied": True,
        "percentiles": list(quantiles),
        "reference_intensities": reference.tolist(),
        "generated_intensities_before": source.tolist(),
        "intensity_corrections": shifts.tolist(),
    }
