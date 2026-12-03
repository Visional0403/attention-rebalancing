"""Network response slopes and endpoint-based score prediction."""

import math

import torch
from torch.autograd import forward_ad

from .attention import (_local_logits, _local_slice, _packed_gather, _packed_scatter_, rebalanced_attention,
                        temperature_attention)


RETENTION_GRID = tuple(index / 128 for index in range(129))


def output_and_slope(predict, strength, *, device=None):
    """Evaluate a differentiable network path and its slope at one strength.

    ``predict`` receives a scalar tensor strength and returns logits or log
    depths. Every operation in the path must support forward differentiation.
    """
    point = torch.as_tensor(strength, dtype=torch.float32, device=device)
    if point.ndim != 0:
        raise ValueError('Evaluate the response slope at one scalar strength.')
    return torch.func.jvp(predict, (point,), (torch.ones_like(point),))


def attention_jvp(query, key, value, query_slope, key_slope, value_slope, local_mask=None):
    """Return an attention read and its directional derivative in FP32.

    The incoming slopes are the changes of Q, K and V under the same scalar
    intervention. This computes a softmax read over the supplied support.
    """
    outputs, slopes = [], []
    chunk_size = max(1, 12_582_912 // (query.shape[0] * query.shape[1] * key.shape[-2]))
    with torch.autocast(query.device.type, enabled=False):
        scale = query.shape[-1] ** -0.5
        q, dq = query.float() * scale, query_slope.float() * scale
        k, dk = key.float(), key_slope.float()
        v, dv = value.float(), value_slope.float()
        keys = k.transpose(-1, -2)
        tangent_keys = torch.cat((k, dk), dim=-1).transpose(-1, -2)
        values = torch.cat((v, dv), dim=-1)
        for start in range(0, q.shape[-2], chunk_size):
            stop = min(start + chunk_size, q.shape[-2])
            queries, tangent_queries = q[..., start:stop, :], dq[..., start:stop, :]
            mask = _local_slice(local_mask, start, stop)
            probability = _local_logits(queries @ keys, mask).softmax(-1)
            logit_slope = torch.cat((tangent_queries, queries), dim=-1) @ tangent_keys
            weighted = probability * logit_slope
            output, value_term = (probability @ values).chunk(2, dim=-1)
            slope = value_term + weighted @ v - weighted.sum(dim=-1, keepdim=True) * output
            outputs.append(output)
            slopes.append(slope)
    return torch.cat(outputs, dim=-2), torch.cat(slopes, dim=-2)


def _packed_local_slope(primals, tangents, groups):
    query, _, value = primals
    slope = torch.empty((*query.shape[:-1], value.shape[-1]), dtype=torch.float32, device=query.device)
    for qids, kids, *masks in groups:
        indices = qids, kids, kids, qids, kids, kids
        packed = [_packed_gather(tensor, index) for tensor, index in zip((*primals, *tangents), indices)]
        allowed = masks[0].repeat(query.shape[0], 1, 1).unsqueeze(1) if masks else None
        _, derivative = attention_jvp(*packed, local_mask=allowed)
        _packed_scatter_(slope, qids, derivative)
    return slope


def endpoint_attention(query, key, value, local_mask, endpoint, *, packed_groups=None,
                       shared_groups=None, masked_sdpa=False):
    """Read a local/full endpoint and propagate its exact response formula.

    Inside a forward-AD level, Q, K and V may carry incoming slopes. The
    direct slope is always full minus local on the current activations.
    Only the active read contributes its derivative through Q, K and V.
    Primal reads use the inference path. Shared groups gather the local
    derivative's candidate keys once and mask them for each query.
    """
    if endpoint not in (0, 1):
        raise ValueError('An endpoint is 0 (local) or 1 (full).')
    endpoint = int(endpoint)
    primals, tangents = zip(*(forward_ad.unpack_dual(arg) for arg in (query, key, value)))
    supports = local_mask, None
    reads = [None, None]
    if packed_groups is not None:
        packed_groups = tuple(packed_groups)
    if packed_groups is not None or masked_sdpa:
        reads = [rebalanced_attention(*primals, local_mask, side, packed_groups=packed_groups,
                                      masked_sdpa=masked_sdpa)
                 for side in (0, 1)]

    tangent = 0.0
    if any(tangent is not None for tangent in tangents):
        directions = tuple(torch.zeros_like(primal) if tangent is None else tangent
                           for primal, tangent in zip(primals, tangents))
        if shared_groups is not None and endpoint == 0:
            tangent = _packed_local_slope(primals, directions, shared_groups())
        elif packed_groups is not None and endpoint == 0:
            tangent = _packed_local_slope(primals, directions, packed_groups)
        else:
            active, tangent = attention_jvp(*primals, *directions, supports[endpoint])
            if reads[endpoint] is None:
                reads[endpoint] = active.to(query.dtype)

    for side in (0, 1):
        if reads[side] is None:
            reads[side] = temperature_attention(*primals, supports[side])
    slope = reads[1].float() - reads[0].float() + tangent
    return forward_ad.make_dual(reads[endpoint], slope.to(query.dtype))


def endpoint_output_and_slope(predict, endpoint):
    """Differentiate a network that uses ``endpoint_attention`` in each read.

    ``predict`` receives the endpoint index and returns a tensor. Model
    layers outside the reads propagate the slope with forward-mode AD.
    """
    with forward_ad.dual_level():
        output, slope = forward_ad.unpack_dual(predict(endpoint))
        return output, torch.zeros_like(output) if slope is None else slope


def _relative_strength(left, strength, anchors):
    lower, upper = anchors
    if not upper > lower:
        raise ValueError('Interpolation anchors must be strictly increasing.')
    t = torch.as_tensor(strength, dtype=torch.float32, device=left.device)
    return (t.reshape(t.shape + (1,) * left.ndim) - lower) / (upper - lower)


def hermite_interpolate(left, right, left_slope, right_slope, strength, *, anchors=(0.0, 1.0)):
    """Interpolate logits or log depths from adjacent outputs and slopes.

    A vector of strengths yields a leading evaluation dimension. For three
    or more anchors, call this on the two anchors around each strength.
    """
    u = _relative_strength(left, strength, anchors)
    u2 = u.square()
    u3 = u2 * u
    length = anchors[1] - anchors[0]
    return ((2 * u3 - 3 * u2 + 1) * left.float() + (3 * u2 - 2 * u3) * right.float()
            + length * ((u3 - 2 * u2 + u) * left_slope.float() + (u3 - u2) * right_slope.float()))


def linear_interpolate(left, right, strength, *, anchors=(0.0, 1.0)):
    """Interpolate outputs between two anchors in FP32."""
    u = _relative_strength(left, strength, anchors)
    return (1 - u) * left.float() + u * right.float()


def select_retention(predict_score, *, higher_is_better=True, candidates=RETENTION_GRID):
    """Return the chosen fraction and the predicted scores keyed by fraction.

    ``predict_score`` pools the task score for a predicted fraction on the
    evaluation cohort. The default grid has 129 points. Ties go to the
    smaller fraction. Measure the chosen fraction directly to confirm it.
    """
    fractions = sorted(set(float(candidate) for candidate in candidates))
    if not fractions or any(not 0 <= fraction <= 1 for fraction in fractions):
        raise ValueError('Provide a nonempty set of candidate fractions in [0, 1].')
    scores = {fraction: float(predict_score(fraction)) for fraction in fractions}
    if not all(math.isfinite(score) for score in scores.values()):
        raise ValueError('Every predicted score must be finite.')
    choose = max if higher_is_better else min
    return choose(scores, key=scores.__getitem__), scores
