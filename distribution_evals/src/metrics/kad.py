"""Kernel Audio Distance (KAD) for precomputed embeddings.

The estimator follows KADtk's unbiased finite-sample implementation:
https://github.com/YoonjinXD/kadtk/blob/main/kadtk/kad.py
"""

import logging
from typing import Optional

import numpy as np
import torch

log = logging.getLogger(__name__)

SCALE_FACTOR = 100.0
_VALID_KERNELS = {"gaussian", "iq", "imq"}


def _squared_distances(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    distances = (
        torch.sum(x * x, dim=1).unsqueeze(1)
        + torch.sum(y * y, dim=1).unsqueeze(0)
        - 2 * torch.matmul(x, y.T)
    )
    return distances.clamp_min_(0)


def _apply_kernel(distances: torch.Tensor, gamma: float, kernel: str) -> torch.Tensor:
    scaled = gamma * distances
    if kernel == "gaussian":
        return torch.exp(-scaled)
    if kernel == "iq":
        return 1 / (1 + scaled)
    if kernel == "imq":
        return 1 / torch.sqrt(1 + scaled)
    raise ValueError(f"Invalid kernel {kernel!r}; choose from {sorted(_VALID_KERNELS)}")


def _symmetric_unbiased_kernel_mean(
    features: torch.Tensor,
    gamma: float,
    kernel: str,
    batch_size: int,
) -> torch.Tensor:
    sample_count = features.shape[0]
    total = torch.zeros((), dtype=features.dtype, device=features.device)

    for row_start in range(0, sample_count, batch_size):
        row = features[row_start : row_start + batch_size]
        diagonal_distances = _squared_distances(row, row)
        diagonal_kernel = _apply_kernel(diagonal_distances, gamma, kernel)
        total += diagonal_kernel.sum() - torch.diagonal(diagonal_kernel).sum()

        for col_start in range(row_start + batch_size, sample_count, batch_size):
            col = features[col_start : col_start + batch_size]
            off_diagonal = _apply_kernel(_squared_distances(row, col), gamma, kernel)
            total += 2 * off_diagonal.sum()

    return total / (sample_count * (sample_count - 1))


def _cross_kernel_mean(
    x: torch.Tensor,
    y: torch.Tensor,
    gamma: float,
    kernel: str,
    batch_size: int,
) -> torch.Tensor:
    total = torch.zeros((), dtype=x.dtype, device=x.device)
    for row_start in range(0, x.shape[0], batch_size):
        row = x[row_start : row_start + batch_size]
        for col_start in range(0, y.shape[0], batch_size):
            col = y[col_start : col_start + batch_size]
            total += _apply_kernel(_squared_distances(row, col), gamma, kernel).sum()
    return total / (x.shape[0] * y.shape[0])


def median_pairwise_distance(
    features: torch.Tensor,
    max_samples: Optional[int] = 10_000,
) -> float:
    """Return KADtk's median-distance bandwidth heuristic.

    ``torch.pdist`` materializes n(n-1)/2 distances. Correct, unaveraged
    OpenL3 features can contain hundreds of thousands of frames, so use a
    deterministic reference subset for bandwidth selection above the limit.
    The KAD kernel means themselves still use every embedding.
    """
    if features.shape[0] < 2:
        raise ValueError("KAD needs at least two reference embeddings")
    bandwidth_features = features.detach().to(device="cpu", dtype=torch.float32)
    if max_samples is not None:
        if max_samples < 2:
            raise ValueError("KAD bandwidth max_samples must be at least 2")
        if bandwidth_features.shape[0] > max_samples:
            log.info(
                "Estimating KAD bandwidth from %d evenly spaced reference "
                "embeddings (of %d) to avoid an O(n^2) pdist allocation.",
                max_samples,
                bandwidth_features.shape[0],
            )
            # Evenly spaced selection is deterministic and covers the entire
            # ordered cache instead of concentrating on its first songs.
            indices = torch.linspace(
                0,
                bandwidth_features.shape[0] - 1,
                steps=max_samples,
                dtype=torch.float64,
            ).round().to(torch.long)
            bandwidth_features = bandwidth_features.index_select(0, indices)
    distances = torch.pdist(bandwidth_features)
    bandwidth = float(torch.median(distances).item())
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError(f"KAD bandwidth must be positive and finite, got {bandwidth}")
    return bandwidth


def compute_kad(
    embeddings_eval: np.ndarray | torch.Tensor,
    embeddings_reference: np.ndarray | torch.Tensor,
    *,
    bandwidth: Optional[float] = None,
    kernel: str = "gaussian",
    batch_size: int = 4096,
    device: Optional[str] = None,
    bandwidth_max_samples: Optional[int] = 10_000,
) -> float:
    """Compute KAD from target and reference embeddings.

    The bandwidth is derived from ``embeddings_reference`` (ground truth), as
    prescribed by KADtk. Computation is blocked to avoid materializing the full
    kernel matrices while retaining KADtk's estimator and scale factor.
    """
    if kernel not in _VALID_KERNELS:
        raise ValueError(f"Invalid kernel {kernel!r}; choose from {sorted(_VALID_KERNELS)}")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    eval_tensor = torch.as_tensor(embeddings_eval)
    reference_tensor = torch.as_tensor(embeddings_reference)
    if eval_tensor.ndim != 2 or reference_tensor.ndim != 2:
        raise ValueError(
            "KAD expects 2-D arrays shaped (samples, embedding_dim); "
            f"got {tuple(eval_tensor.shape)} and {tuple(reference_tensor.shape)}"
        )
    if eval_tensor.shape[1] != reference_tensor.shape[1]:
        raise ValueError(
            "KAD embedding dimensions differ: "
            f"{eval_tensor.shape[1]} != {reference_tensor.shape[1]}"
        )
    if eval_tensor.shape[0] < 2 or reference_tensor.shape[0] < 2:
        raise ValueError("KAD needs at least two embeddings in each set")

    if bandwidth is None:
        bandwidth = median_pairwise_distance(
            reference_tensor,
            max_samples=bandwidth_max_samples,
        )
    elif not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError(f"KAD bandwidth must be positive and finite, got {bandwidth}")

    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    eval_tensor = eval_tensor.to(device=target_device, dtype=torch.float32)
    reference_tensor = reference_tensor.to(device=target_device, dtype=torch.float32)
    gamma = 1.0 / (2 * bandwidth**2 + 1e-8)

    eval_mean = _symmetric_unbiased_kernel_mean(
        eval_tensor, gamma, kernel, batch_size
    )
    reference_mean = _symmetric_unbiased_kernel_mean(
        reference_tensor, gamma, kernel, batch_size
    )
    cross_mean = _cross_kernel_mean(
        eval_tensor, reference_tensor, gamma, kernel, batch_size
    )
    return float((SCALE_FACTOR * (eval_mean + reference_mean - 2 * cross_mean)).item())
