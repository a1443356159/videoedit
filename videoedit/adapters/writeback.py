"""Optional localization and one-step correction of a video VAE residual."""


def refine(mode, previous, proposal, x, y, count, encoded, decode, encode):
    """x and y share a causal prefix. Only the last count RGB frames can differ."""
    import torch
    import torch.nn.functional as F

    if mode == "base":
        return proposal
    if mode not in ("bounded", "feedback", "spatial"):
        raise ValueError("Unknown writeback mode")
    gate = 1.0
    if mode in ("spatial", "bounded"):
        # Localize the union in space. Retain cross-group cancellation in time.
        area = (y[-count:] - x[-count:]).abs().amax((0, 3))[None, None]
        support = (F.adaptive_max_pool2d(area, previous.shape[-2:]) > 1e-6).float()
        gate = F.avg_pool2d(
            F.max_pool2d(support, 3, 1, 1), 3, 1, 1, count_include_pad=False
        )
        proposal = (previous.float() + gate * (proposal.float() - previous.float())).to(
            previous.dtype
        )
    if mode == "spatial":
        return proposal
    actual = decode(proposal).float()
    reconstructed = torch.cat((y[:-count], actual.clamp(0, 1)))
    correction = 0.5 * (encoded.float() - encode(reconstructed).float()) * gate
    limit = 0.5 * (proposal.float() - previous.float()).norm()
    correction *= (limit / correction.norm().clamp_min(1e-8)).clamp_max(1)
    return (proposal.float() + correction).to(previous.dtype)
