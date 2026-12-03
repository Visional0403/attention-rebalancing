"""Attention with a fixed local support and a controlled distant share."""

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


SCORE_ELEMENTS = 4_194_304


def _local_slice(mask, start, stop):
    if mask is None:
        return None
    member = mask(start, stop) if callable(mask) else mask
    if member.dtype != torch.bool:
        raise ValueError('The local mask must be boolean, with True for local keys.')
    if not callable(mask) and member.ndim >= 2 and member.shape[-2] != 1:
        member = member[..., start:stop, :]
    return member


def _score_chunks(query, key, value, local_mask):
    """Yield FP32 scores without storing the complete query–key matrix."""
    queries = max(1, SCORE_ELEMENTS // (query.shape[0] * query.shape[1] * key.shape[-2]))
    scale = query.shape[-1] ** -0.5
    with torch.autocast(query.device.type, enabled=False):
        keys = key.float().transpose(-1, -2)
        values = value.float()
        for start in range(0, query.shape[-2], queries):
            stop = min(start + queries, query.shape[-2])
            scores = (query[..., start:stop, :].float() * scale) @ keys
            yield scores, values, _local_slice(local_mask, start, stop)


def _local_logits(scores, mask):
    return scores if mask is None else scores.masked_fill(~mask, -torch.inf)


def temperature_attention(query, key, value, local_mask=None, *, temperature=1.0):
    """Divide allowed logits by one positive temperature before softmax.

    A boolean mask restricts the read. Without a mask, all keys are read.
    """
    if not 0 < temperature < float('inf'):
        raise ValueError('Temperature must be positive and finite.')
    reads = []
    for scores, values, mask in _score_chunks(query, key, value, local_mask):
        reads.append((_local_logits(scores, mask) / temperature).softmax(-1) @ values)
    return torch.cat(reads, dim=-2).to(query.dtype)


def _packed_gather(tensor, indices):
    batch, heads = tensor.shape[:2]
    groups, tokens = indices.shape
    selected = tensor.index_select(2, indices.flatten())
    return selected.reshape(batch, heads, groups, tokens, -1).transpose(1, 2).flatten(0, 1)


def _packed_scatter_(output, indices, packed):
    batch, heads = output.shape[:2]
    groups, tokens = indices.shape
    values = packed.reshape(batch, groups, heads, tokens, output.shape[-1])
    output.index_copy_(2, indices.flatten(), values.transpose(1, 2).flatten(2, 3).to(output.dtype))


def packed_local_attention(query, key, value, groups):
    """Batch local reads that share their key lists, using PyTorch SDPA.

    Each group contains query and key index tensors with shape
    [groups, tokens]. The index lists define the exact local support and
    cover each query once. The same lists are used by every head and image.
    """
    output = query.new_empty((*query.shape[:-1], value.shape[-1]))
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        for query_indices, key_indices in groups:
            result = F.scaled_dot_product_attention(
                _packed_gather(query, query_indices), _packed_gather(key, key_indices),
                _packed_gather(value, key_indices), dropout_p=0.0)
            _packed_scatter_(output, query_indices, result)
    return output


def rebalanced_attention(query, key, value, local_mask, strength, *, cap=None, cut_feedback=False,
                         packed_groups=None, masked_sdpa=False):
    """Read local and full attention at the same activations and blend them.

    Q, K and V have shape [batch, heads, tokens, channels]. A local mask
    broadcasts to [batch, heads, queries, keys]. It may also be a callable
    mask(start, stop) for a slice of queries. Every query has a local key.

    ``strength`` is the retained fraction of the original distant mass.
    With an absolute cap, the distant mass is instead beta - min(cap, beta),
    where beta is the original distant mass. Calibrate cap for removal
    fraction 1 - strength before calling this function.

    ``cut_feedback`` stops the derivative through full minus local. An
    optional ``packed_groups`` uses SDPA for local reads in ordinary scalar
    inference. ``masked_sdpa`` uses that backend with a spatial mask in
    native token order. The default explicit reads support differentiation.
    """
    scalar = not isinstance(strength, torch.Tensor)
    if scalar and not 0 <= strength <= 1:
        raise ValueError('Strength must lie in [0, 1].')
    if cap is not None and (local_mask is None or cut_feedback):
        raise ValueError('A capped transfer needs a mask and an intact derivative.')
    if cap is not None and not 0 <= cap <= 1:
        raise ValueError('The absolute cap must lie in [0, 1].')

    if packed_groups is not None or masked_sdpa:
        if cap is not None or cut_feedback or not scalar:
            raise ValueError('SDPA reads accept an uncapped scalar strength for inference.')
        def read_local():
            if packed_groups is not None:
                return packed_local_attention(query, key, value, packed_groups)
            return _sdpa(query, key, value, _local_slice(local_mask, 0, query.shape[-2]))

        if strength == 0:
            return read_local()
        full = _sdpa(query, key, value)
        if strength == 1:
            return full.to(query.dtype)
        local = read_local().float()
        return (local + strength * (full.float() - local)).to(query.dtype)

    if scalar and cap is None and not cut_feedback and strength in (0, 1):
        return temperature_attention(query, key, value, local_mask if strength == 0 else None)

    result = []
    for scores, values, mask in _score_chunks(query, key, value, local_mask):
        full_attention = scores.softmax(-1)
        full = full_attention @ values
        local = _local_logits(scores, mask).softmax(-1) @ values
        if cap is None:
            correction = full - local
            change = correction.detach() if cut_feedback else correction
            result.append(local + strength * change)
        else:
            beta = full_attention.masked_fill(mask, 0).sum(-1, keepdim=True)
            removed = beta.clamp_max(cap) / beta.clamp_min(torch.finfo(beta.dtype).tiny)
            result.append(full.lerp(local, removed))
    return torch.cat(result, dim=-2).to(query.dtype)


def _sdpa(query, key, value, mask=None):
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        return F.scaled_dot_product_attention(query.contiguous(), key.contiguous(), value.contiguous(),
                                              attn_mask=mask, dropout_p=0.0)


def calibrate_transfer_cap(exterior_masses, removal_fraction):
    """Fit one cap on training masses, giving all supplied blocks equal weight.

    Pass a tensor for one block or a sequence of tensors for a network-wide
    cap. Each tensor contains the sampled queries and heads for one block.
    """
    if not 0 <= removal_fraction <= 1:
        raise ValueError('The removal fraction must lie in [0, 1].')
    blocks = [exterior_masses] if isinstance(exterior_masses, torch.Tensor) else exterior_masses
    samples = [torch.as_tensor(block, dtype=torch.float64, device='cpu') for block in blocks]
    if not samples or any(
        not block.numel() or not bool(((0 <= block) & (block <= 1.000001)).all()) for block in samples
    ):
        raise ValueError('Each block must supply finite distant masses in [0, 1].')
    target = removal_fraction * sum(float(block.mean()) for block in samples) / len(samples)
    lo, hi = 0.0, 1.0
    for _ in range(48):
        cap = (lo + hi) / 2
        mean_transfer = sum(float(block.clamp_max(cap).mean()) for block in samples) / len(samples)
        if mean_transfer < target:
            lo = cap
        else:
            hi = cap
    return (lo + hi) / 2


def attention_partition(query, key, value, local_mask):
    """Return the FP32 local read, conditional distant read and distant mass."""
    if local_mask is None:
        raise ValueError('Partitioning requires a local support.')
    parts = []
    for scores, values, mask in _score_chunks(query, key, value, local_mask):
        local = _local_logits(scores, mask).softmax(-1) @ values
        distant = scores.softmax(-1).masked_fill(mask, 0)
        mass = distant.sum(-1, keepdim=True)
        parts.append((local, (distant @ values) / mass.clamp_min(1e-20), mass))
    return tuple(torch.cat(items, dim=-2) for items in zip(*parts))


def displaced_attention(local, exterior, mass, grid_shape, *, strength):
    """Shift reference exterior messages while keeping their destination norms.

    The caller supplies the live local read and the exterior messages and
    original distant mass from the aligned reference pass. The query
    positions in the reference are ordered by row on the spatial grid.
    """
    height, width = grid_shape
    grid = exterior.reshape(*exterior.shape[:-2], height, width, exterior.shape[-1])
    shifted = grid.roll((height // 2, width // 2), dims=(-3, -2)).reshape_as(exterior)
    shifted_norm = shifted.norm(dim=-1, keepdim=True)
    fallback = torch.zeros_like(shifted)
    fallback[..., 0] = 1
    direction = torch.where(shifted_norm > 0, shifted / shifted_norm.clamp_min(1e-20), fallback)
    retained = strength * mass
    return ((1 - retained) * local + retained * direction * exterior.norm(dim=-1, keepdim=True)).to(local.dtype)
