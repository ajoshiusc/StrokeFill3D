"""3D extension of the tested conditional clean-MRI rectified-flow model."""

import torch

from strokefill3d.normal_prior.core import amp, coordinate_maps


def velocity(model, state, image, mask, coords, time, tissue_priors=None):
    if not torch.is_tensor(time):
        time = torch.full((len(state),), float(time), device=state.device)
    with amp(state.device):
        inputs = [state, image, mask, coords]
        if tissue_priors is not None:
            inputs.append(tissue_priors)
        clean = model(torch.cat(inputs, 1), time * 1000).float()
    return (clean - state) / (1 - time[:, None, None, None, None]).clamp_min(0.05)


@torch.no_grad()
def sample(
    model,
    image,
    mask,
    origin,
    seed=909,
    steps=20,
    tissue_priors=None,
    *,
    endpoint_step=None,
):
    if steps != 20:
        raise ValueError("Euler20 matches training t in [0,.95)")
    if endpoint_step is not None and not 0 <= endpoint_step < steps:
        raise ValueError("Endpoint step must fall on the trained Euler grid")
    coords = coordinate_maps(origin, image.shape[2:], 1)
    noise = torch.randn(image.shape, generator=torch.Generator().manual_seed(seed)).to(
        image.device
    )
    state = torch.where(mask > 0, noise, image)
    for i in range(steps):
        time = i / steps
        field = velocity(model, state, image, mask, coords, time, tissue_priors)
        if i == endpoint_step:
            # The clean-image head gives the endpoint estimate at this time.
            state = state + (1 - time) * field
            break
        state = torch.where(mask > 0, state + field / steps, image)
    out = torch.where(mask > 0, state.clamp(-1, 1), image)
    if not torch.isfinite(out).all() or not torch.equal(
        out[mask == 0], image[mask == 0]
    ):
        raise RuntimeError("Invalid RF sample")
    return out


@torch.no_grad()
def sample_with_reduced_mottling(model, image, mask, origin, seed, tissue_priors=None):
    """Average four clean estimates read from independent flows at t=0.75."""
    total = torch.zeros_like(image)
    for offset in range(4):
        total.add_(
            sample(
                model,
                image,
                mask,
                origin,
                seed=seed + offset,
                tissue_priors=tissue_priors,
                endpoint_step=15,
            )
        )
    return torch.where(mask > 0, total / 4, image)
