"""Inference-time RTC VJP guidance for the noise-at-one flow convention.

Adapted from HuggingFace LeRobot RTC (Apache-2.0), based on Physical
Intelligence/real-time-chunking-kinetix. Unlike an action average, the prefix
conditions the denoised endpoint through its Jacobian. requires_grad is set
BEFORE the velocity call, retaining the velocity Jacobian.
"""

import torch


def sample_flow(
    module, state, visual, tasks, *, noise=None, prefix=None, prefix_weights=None, max_guidance=10.0
):
    cfg = module.cfg
    shape = (len(state), cfg.horizon, cfg.action_dim)
    x = torch.randn(shape, device=state.device) if noise is None else noise.to(state).clone()
    if tuple(x.shape) != shape or not torch.isfinite(x).all():
        raise ValueError("Invalid flow noise")
    with torch.no_grad():
        visual = module.project_visual(visual)
    if prefix is not None:
        if tuple(prefix.shape) != shape or prefix_weights is None:
            raise ValueError("RTC prefix must be padded to the complete normalized action chunk")
        if tuple(prefix_weights.shape) != shape[:2]:
            raise ValueError("RTC weights must be [B,H]")
        if not torch.isfinite(prefix).all() or not torch.isfinite(prefix_weights).all():
            raise ValueError("Invalid RTC prefix")
        if (prefix_weights < 0).any() or (prefix_weights > 1).any() or max_guidance <= 0:
            raise ValueError("Invalid RTC guidance weights")
    dt = -1.0 / cfg.flow_steps
    for step in range(cfg.flow_steps):
        scalar = 1 + step * dt
        t = torch.full((len(state),), scalar, dtype=state.dtype, device=state.device)
        if prefix is None:
            with torch.no_grad():
                velocity = module.velocity(x, t, state, visual, tasks)
        else:
            with torch.inference_mode(False), torch.enable_grad():
                latent = x.detach().clone().requires_grad_(True)
                velocity = module.velocity(
                    latent, t.clone(), state.clone(), visual.clone(), tasks.clone()
                )
                endpoint = latent - scalar * velocity
                error = (prefix.to(endpoint) - endpoint).detach() * prefix_weights[..., None].to(
                    endpoint
                )
                correction = torch.autograd.grad(endpoint, latent, grad_outputs=error)[0]
                gain = (scalar**2 + (1 - scalar) ** 2) / max(scalar * (1 - scalar), 1e-8)
                velocity = velocity.detach() - min(max_guidance, gain) * correction.detach()
        x = (x + dt * velocity).detach()
    return x
