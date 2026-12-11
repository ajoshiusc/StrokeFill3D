"""Four-millimetre RF prior used by the hierarchical cascade."""

from __future__ import annotations

import torch

from strokefill3d.model import RectifiedFlowUNet
from strokefill3d.normal_prior.core import amp


def build_model() -> torch.nn.Module:
    return RectifiedFlowUNet(
        channels=(8, 16, 24, 32),
        attention_levels=(False, False, True, True),
        num_head_channels=(0, 0, 8, 8),
        num_res_blocks=1,
        anatomy_channels=3,
        use_flash_attention=False,
        activation_checkpointing=False,
        spatial_dims=3,
    )


def coords_from_origin(origin, shape, spacing=4.0, device=None):
    axes = [
        torch.arange(n, device=device, dtype=torch.float32) * spacing + float(o)
        for n, o in zip(shape, origin)
    ]
    grid = torch.meshgrid(*axes, indexing="ij")
    return torch.stack(grid, dim=0) / 100.0


def predict_velocity(model, state, visible, hidden, coords, time):
    if not torch.is_tensor(time):
        time = torch.full((len(state),), float(time), device=state.device)
    with amp(state.device):
        return model(state, visible, hidden.float(), time * 1000, coords).float()


@torch.inference_mode()
def sample(model, visible, hidden, target_mask, coords, seed=909, steps=12, readout=0.75):
    """Integrate the coarse flow only in the target region."""
    device = visible.device
    generator = torch.Generator(device=device).manual_seed(int(seed))
    noise = torch.randn(visible.shape, generator=generator, device=device)
    state = torch.where(target_mask, noise, visible).clone()
    times = torch.linspace(0.0, readout, steps + 1, device=device)
    for time, next_time in zip(times[:-1], times[1:]):
        t = time.expand(len(state))
        velocity = predict_velocity(model, state, visible, hidden, coords, t)
        state = torch.where(target_mask, state + (next_time - time) * velocity, visible)
    t = times[-1].expand(len(state))
    velocity = predict_velocity(model, state, visible, hidden, coords, t)
    clean = state + (1.0 - readout) * velocity
    return torch.where(target_mask, clean, visible).clamp(-1, 1)
