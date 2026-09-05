"""SAMA Eq.8. Joint weights are explicit because the paper does not publish them."""
import torch
from lib.model.loss import n_mpjpe, loss_velocity


def weighted_mpjpe(predicted, target, weights):
    weights = torch.as_tensor(weights, dtype=predicted.dtype, device=predicted.device)
    if weights.shape != (predicted.shape[-2],) or not torch.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('joint_weights must contain one finite positive value per joint')
    # SAMA-FIX: explicit mean(weight * Euclidean error), no hidden weight renormalization.
    return (torch.linalg.vector_norm(predicted-target, dim=-1) * weights).mean()


def sama_loss(predicted, target, weights, lambda_velocity=20., lambda_scale=.5):
    position = weighted_mpjpe(predicted, target, weights)
    velocity = loss_velocity(predicted, target)
    scale = n_mpjpe(predicted, target)
    return position + lambda_velocity * velocity + lambda_scale * scale
