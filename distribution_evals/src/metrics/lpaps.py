"""LPAPS-style paired distances for tensor or multi-layer audio features."""

from collections.abc import Mapping

import torch


def _feature_distance(gt_feature: torch.Tensor, pred_feature: torch.Tensor) -> float:
    """Mean squared distance after unit-normalizing the feature dimension."""
    if not isinstance(gt_feature, torch.Tensor) or not isinstance(pred_feature, torch.Tensor):
        raise TypeError("LPAPS features must be torch tensors")
    if gt_feature.ndim == 0:
        raise ValueError("LPAPS features must have at least one dimension")
    if pred_feature.ndim == 0 or gt_feature.shape[-1] != pred_feature.shape[-1]:
        raise ValueError(
            "Paired LPAPS features must share their feature dimension, got "
            f"{tuple(gt_feature.shape)} and {tuple(pred_feature.shape)}"
        )

    gt_feature = gt_feature.float()
    pred_feature = pred_feature.float()
    gt_feature = gt_feature / (
        gt_feature.square().sum(dim=-1, keepdim=True).sqrt() + 1e-10
    )
    pred_feature = pred_feature / (
        pred_feature.square().sum(dim=-1, keepdim=True).sqrt() + 1e-10
    )
    try:
        gt_feature, pred_feature = torch.broadcast_tensors(gt_feature, pred_feature)
    except RuntimeError as error:
        raise ValueError(
            "Paired LPAPS feature shapes are not broadcast-compatible: "
            f"{tuple(gt_feature.shape)} and {tuple(pred_feature.shape)}"
        ) from error
    return (gt_feature - pred_feature).square().sum(dim=-1).mean().item()


def _sample_distance(gt_features, pred_features) -> float:
    if isinstance(gt_features, Mapping) or isinstance(pred_features, Mapping):
        if not isinstance(gt_features, Mapping) or not isinstance(pred_features, Mapping):
            raise TypeError("GT and prediction LPAPS feature structures must match")
        if gt_features.keys() != pred_features.keys():
            raise ValueError("GT and prediction LPAPS layer keys must match")
        # Preserve the established CLAP LPAPS definition: sum distances from
        # all intermediate layers rather than averaging across layers.
        return sum(
            _feature_distance(gt_features[layer], pred_features[layer])
            for layer in gt_features
        )
    return _feature_distance(gt_features, pred_features)


def compute_lpaps(gt_dict, pred_dict):
    """Compute an LPAPS-style paired score for every canonical sample key."""
    if gt_dict.keys() != pred_dict.keys():
        raise ValueError("GT and prediction LPAPS sample keys must match")
    return {
        key: _sample_distance(gt_dict[key], pred_dict[key])
        for key in gt_dict
    }
