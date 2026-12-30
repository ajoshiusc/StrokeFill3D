"""Anatomical guidance and intensity calibration for extensive unilateral fills."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label

CONTRALATERAL_MODES = ("whole", "component", "off")


def _mirror_anchor(normalized, observed, missing):
    """Smoothed opposite-side intensities, and a weight fading in from the lesion edge."""
    mirror_observed = observed[::-1]
    # Smooth with normalized weights so missing or out-of-brain voxels on the
    # opposite side cannot bleed into the source. Fade the cue near the lesion edge.
    support = gaussian_filter(mirror_observed.astype(np.float32), sigma=0.8)
    source = gaussian_filter(np.where(mirror_observed, normalized[::-1], 0), sigma=0.8)
    source /= support.clip(min=0.01)
    depth = distance_transform_edt(missing)
    weight = np.clip((support - 0.8) / 0.18, 0, 1)
    weight *= np.minimum(depth / 10.0, 1)
    return source, weight, depth


def make_component_reference(normalized, observed, missing, *, min_voxels=20_000,
                             min_one_side=0.9, min_mirror_observed=0.5):
    """Opposite-side guidance for each one-sided component whose mirror is intact.

    Unlike :func:`make_reference`, a fill spread over both hemispheres can be
    guided where each component's own mirror image is observed brain.
    The anchor weight is zero wherever the mirrored voxel is itself missing or
    outside the brain, so a component needs only half of its mirror intact.
    Returns ``(reference, guided_mask, records)``; ``reference`` is ``None`` or
    ``(source, weight, depth)`` and ``records`` explains every decision.
    """
    labels, count = label(missing)
    guided = np.zeros(missing.shape, dtype=bool)
    records = []
    if count == 0:
        return None, guided, records
    midline = missing.shape[0] // 2
    mirror_observed = observed[::-1]
    for component in range(1, count + 1):
        mask = labels == component
        size = int(mask.sum())
        if size < min_voxels:
            records.append({"component": component, "voxels": size, "guided": False,
                            "reason": "below_min_voxels"})
            continue
        x = np.nonzero(mask)[0]
        one_side = max(np.count_nonzero(x < midline), np.count_nonzero(x > midline)) / size
        mirror_fraction = float(mirror_observed[mask].mean())
        accepted = one_side >= min_one_side and mirror_fraction >= min_mirror_observed
        records.append({"component": component, "voxels": size, "one_side_fraction": round(float(one_side), 4),
                        "mirror_observed_fraction": round(mirror_fraction, 4), "guided": bool(accepted)})
        if accepted:
            guided |= mask
    if not guided.any():
        return None, guided, records
    source, weight, depth = _mirror_anchor(normalized, observed, missing)
    weight = np.where(guided, weight, 0.0)
    return (source, weight, depth), guided, records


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
    return _mirror_anchor(normalized, observed, missing)


def calibrate_intensity(result, raw, observed, missing, depth, lo, hi):
    """Correct a dark fill using a bounded, monotonic intensity mapping.

    ``missing`` may be any subset of the fill, such as the guided components.
    """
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
