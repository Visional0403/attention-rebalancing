"""Tensor operations for the training and stability interventions."""

import math

import torch
import torch.nn.functional as F


def crossed_error_output(error_prediction, backward_prediction):
    """Give a loss one prediction value and the other prediction's Jacobian.

    Compute both predictions on the same examples and parameters. Use this
    result as the input to the ordinary loss. Only the backward prediction
    should update model running statistics.
    """
    if error_prediction.shape != backward_prediction.shape:
        raise ValueError('The predictions must have the same shape.')
    return error_prediction.detach() + (backward_prediction - backward_prediction.detach())


def cut_distant_gradients(local, exterior, mass, *, native=None):
    """Keep the full attention read and differentiate its weighted local term.

    ``mass`` is the distant weight, broadcastable over message channels.
    Optionally pass the ordinary full read as ``native`` to keep its exact
    forward value. The distant message and weight have no backward path.
    """
    if native is None:
        native = (1 - mass) * local + mass * exterior
    local_path = ((1 - mass.detach()) * local).to(native.dtype)
    return native.detach() + (local_path - local_path.detach())


@torch.no_grad()
def rescale_parameter_update_(parameters, previous_values, target_norm):
    """Match the global norm of the proposed step while retaining its direction.

    Snapshot the parameters before the optimiser step, then call this after
    the step with that snapshot. The optimiser moments remain as updated by
    its own branch. Returns the norm of the proposed step before rescaling.
    """
    parameters, previous_values = tuple(parameters), tuple(previous_values)
    if not parameters or len(parameters) != len(previous_values):
        raise ValueError('Provide one prior value for each parameter.')
    if any(parameter.shape != before.shape for parameter, before in zip(parameters, previous_values)):
        raise ValueError('Each prior value must match its parameter shape.')
    if not math.isfinite(target_norm) or target_norm < 0:
        raise ValueError('The target norm must be finite and nonnegative.')

    updates = [parameter - before for parameter, before in zip(parameters, previous_values)]
    norm = float(torch.stack([update.float().square().sum() for update in updates]).sum().sqrt())
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError('The proposed update must be finite and nonzero.')
    scale = target_norm / norm
    for parameter, before, update in zip(parameters, previous_values, updates):
        parameter.copy_(before + scale * update)
    return norm


def _projected_ratio(reference, change, weight):
    with torch.autocast(reference.device.type, enabled=False):
        rows = reference.float().transpose(1, 2).flatten(-2)
        direction = change.float().transpose(1, 2).flatten(-2)
        base = F.linear(rows, weight.float()).square().mean().sqrt()
        delta = F.linear(direction, weight.float()).square().mean().sqrt()
    if not bool(torch.isfinite(base) & torch.isfinite(delta) & (base > 1e-12)):
        raise ValueError('The projected change must be finite and the reference RMS must be positive.')
    return delta / base


def projected_change_ratio(reference, switched, weight):
    """Measure RMS of a projected read change relative to its reference.

    Reads have shape [batch, heads, queries, head channels]. Use one image
    per call to record the ratio per image and block. Supply the real
    attention output projection weight. Bias is excluded from both reads.
    """
    return _projected_ratio(reference, switched.float() - reference.float(), weight)


def match_projected_change(reference, switched, weight, target_ratio, *, shift_queries=False):
    """Set the magnitude of a live read change and keep its direction.

    Recompute the reference and switched reads at the current block input.
    Supply the ratio recorded for another model or the smallest ratio among
    the compared models at the same image and block. The spatial control
    circularly shifts the change by half the query sequence before applying it.
    """
    target = torch.as_tensor(target_ratio, dtype=torch.float32, device=reference.device)
    if target.ndim or not bool(torch.isfinite(target) & (target >= 0)):
        raise ValueError('The target ratio must be a finite nonnegative scalar.')
    if not bool(target):
        return reference

    delta = switched.float() - reference.float()
    if shift_queries:
        delta = delta.roll(delta.shape[-2] // 2, dims=-2)
    natural_ratio = _projected_ratio(reference, delta, weight)
    if not bool(natural_ratio > 1e-12):
        raise ValueError('A nonzero target needs a direction with positive projected RMS.')
    return (reference.float() + (target / natural_ratio) * delta).to(reference.dtype)


def decompose_movement(ff, fm, mf, mm):
    """Split fixed-minus-mixed movement into magnitude and checkpoint terms.

    The first letter specifies the checkpoint (fixed or mixed), the second
    the profile supplying its change magnitudes. Inputs are paired outputs
    from the same examples and may be tensors.
    """
    magnitude = ((ff - fm) + (mf - mm)) / 2
    checkpoint = ((ff - mf) + (fm - mm)) / 2
    return magnitude, checkpoint


def classification_outcome_bounds(lower, upper, target, *, reference=None):
    """Count guaranteed and possible outcomes from supplied logit intervals.

    The arrays have their class dimension last. Pass only valid pixels.
    ``target`` contains their class IDs. An optional baseline prediction
    ``reference`` also gives bounds on the number of changed labels.
    """
    if lower.shape != upper.shape or lower.shape[:-1] != target.shape:
        raise ValueError('The logit bounds and target shapes do not agree.')
    if not target.numel() or not bool((lower <= upper).all()):
        raise ValueError('Provide nonempty, ordered logit intervals.')
    possible = upper >= lower.amax(dim=-1, keepdim=True)
    unique = possible.sum(dim=-1) == 1
    correct = possible.gather(-1, target.long().unsqueeze(-1)).squeeze(-1)
    result = {'pixels': target.numel(), 'correct': (int((unique & correct).sum()), int(correct.sum()))}
    if reference is not None:
        if reference.shape != target.shape:
            raise ValueError('The reference and target must have the same shape.')
        unchanged = possible.gather(-1, reference.long().unsqueeze(-1)).squeeze(-1)
        result['changed'] = (int((~unchanged).sum()), int((~(unique & unchanged)).sum()))
    return result
