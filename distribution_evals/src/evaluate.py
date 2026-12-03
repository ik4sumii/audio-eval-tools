import logging
from pathlib import Path
from typing import Dict, Iterable, Optional

import torch

from src.metrics import compute_fd, compute_kad, compute_lpaps, compute_mmd
from src.utils import unroll_dict

log = logging.getLogger()

EMBEDDING_SPECS = {
    "VGGish": ("vggish_features.pth", True),
    "PASST": ("passt_features_embed.pth", False),
    "OpenL3": ("openl3.pth", False),
    "LAION-CLAP": ("clap_laion_audio.pth", False),
    "MERT": ("mert_features.pth", False),
}
METRIC_FAMILIES = ("FD", "MMD", "KAD", "LPAPS")
SUPPORTED_METRICS = tuple(
    f"{family}-{embedding}"
    for family in METRIC_FAMILIES
    for embedding in EMBEDDING_SPECS
)

# LAION-CLAP retains its established multi-layer LPAPS cache. The other
# encoders use the same embedding caches as FD/MMD/KAD.
LPAPS_CACHE_FILES = {
    **{name: spec[0] for name, spec in EMBEDDING_SPECS.items()},
    "LAION-CLAP": "lpaps_clap_audio.pth",
}


def resolve_metrics(metrics: Optional[Iterable[str]]) -> list[str]:
    """Resolve family aliases and metric keys while preserving canonical order."""
    if metrics is None:
        metrics = ("all",)

    tokens = []
    for value in metrics:
        tokens.extend(token.strip() for token in value.split(",") if token.strip())
    if not tokens:
        raise ValueError("At least one metric must be selected")

    canonical_by_lower = {metric.lower(): metric for metric in SUPPORTED_METRICS}
    family_aliases = {family.lower(): family for family in METRIC_FAMILIES}
    selected = set()
    for token in tokens:
        normalized = token.lower()
        if normalized == "all":
            selected.update(SUPPORTED_METRICS)
        elif normalized in family_aliases:
            prefix = family_aliases[normalized] + "-"
            selected.update(metric for metric in SUPPORTED_METRICS if metric.startswith(prefix))
        elif normalized in canonical_by_lower:
            selected.add(canonical_by_lower[normalized])
        else:
            aliases = "all, fd, mmd, kad, lpaps"
            raise ValueError(
                f"Unknown metric {token!r}. Use one of {aliases}, or an exact metric key."
            )

    return [metric for metric in SUPPORTED_METRICS if metric in selected]


def _load_embedding_pair(
    gt_audio_cache: Path,
    pred_audio_cache: Path,
    embedding_name: str,
    pred_key_prefix: Optional[str] = None,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    filename, concatenate = EMBEDDING_SPECS[embedding_name]
    gt_path = gt_audio_cache / filename
    pred_path = pred_audio_cache / filename
    if not gt_path.exists() or not pred_path.exists():
        log.warning(
            "Skipping %s metrics because cache is missing: gt=%s, pred=%s",
            embedding_name,
            gt_path.exists(),
            pred_path.exists(),
        )
        return None

    gt_dict = torch.load(gt_path, map_location="cpu", weights_only=True)
    pred_dict = torch.load(pred_path, map_location="cpu", weights_only=True)
    if pred_key_prefix is not None:
        pred_dict = {
            key: value
            for key, value in pred_dict.items()
            if key.startswith(pred_key_prefix)
        }
        if not pred_dict:
            raise ValueError(
                f"No {embedding_name} prediction cache keys matched prefix "
                f"{pred_key_prefix!r} in {pred_path}"
            )
    gt_features = unroll_dict(gt_dict, cat=concatenate).cpu()
    pred_features = unroll_dict(pred_dict, cat=concatenate).cpu()
    if gt_features.ndim != 2 or pred_features.ndim != 2:
        # Frame-level caches are (segments, frames, dim). A GT/prediction pair
        # extracted with different window or hop settings yields a different
        # frame count, and flattening both would silently compare distributions
        # that are not comparable.
        if (
            gt_features.ndim == 3
            and pred_features.ndim == 3
            and gt_features.shape[1] != pred_features.shape[1]
        ):
            log.warning(
                "Skipping %s metrics: caches have mismatched frames per segment "
                "(gt=%d from %s, pred=%d from %s). Re-extract both with the same "
                "--window_length and --hop.",
                embedding_name,
                gt_features.shape[1],
                gt_path,
                pred_features.shape[1],
                pred_path,
            )
            return None
        gt_features = gt_features.reshape(-1, gt_features.shape[-1])
        pred_features = pred_features.reshape(-1, pred_features.shape[-1])
    return gt_features, pred_features


def _evaluate_lpaps(
    gt_audio_cache: Path,
    pred_audio_cache: Path,
    pred_key_prefix: Optional[str] = None,
    embedding_name: str = "LAION-CLAP",
) -> Optional[float]:
    if embedding_name not in LPAPS_CACHE_FILES:
        raise ValueError(f"Unknown LPAPS embedding: {embedding_name}")
    filename = LPAPS_CACHE_FILES[embedding_name]
    gt_path = gt_audio_cache / filename
    pred_path = pred_audio_cache / filename
    if not gt_path.exists() or not pred_path.exists():
        log.warning(
            "Skipping LPAPS-%s because cache is missing: gt=%s, pred=%s",
            embedding_name,
            gt_path.exists(),
            pred_path.exists(),
        )
        return None

    gt_dict = torch.load(gt_path, map_location="cpu", weights_only=True)
    pred_dict = torch.load(pred_path, map_location="cpu", weights_only=True)
    if pred_key_prefix is not None:
        pred_dict = {
            key: value
            for key, value in pred_dict.items()
            if key.startswith(pred_key_prefix)
        }
        if not pred_dict:
            raise ValueError(
                f"No LPAPS-{embedding_name} prediction cache keys matched prefix "
                f"{pred_key_prefix!r} in {pred_path}"
            )
    # Prediction caches for grouped systems use
    # ``variant::canonical_sample_segN`` keys. They all compare against the
    # same canonical GT entry, allowing one GT cache to be shared by every
    # system without duplicating its embeddings on disk.
    aligned_gt = {}
    aligned_pred = {}
    missing_gt = []
    for pred_key, pred_value in pred_dict.items():
        canonical_key = pred_key.rsplit("::", 1)[-1]
        gt_value = gt_dict.get(canonical_key)
        if gt_value is None:
            missing_gt.append(pred_key)
            continue
        aligned_gt[pred_key] = gt_value
        aligned_pred[pred_key] = pred_value
    if missing_gt:
        log.warning(
            "Prediction LPAPS-%s keys without canonical GT entries (%d): %s",
            embedding_name,
            len(missing_gt),
            missing_gt[:10],
        )
    if not aligned_gt:
        raise ValueError(
            f"No common entries in GT and prediction LPAPS-{embedding_name} caches"
        )

    sample_key = next(iter(aligned_gt))
    gt_sample = aligned_gt[sample_key]
    pred_sample = aligned_pred[sample_key]
    if (
        isinstance(gt_sample, torch.Tensor)
        and isinstance(pred_sample, torch.Tensor)
        and gt_sample.ndim == pred_sample.ndim == 2
        and gt_sample.shape[0] != pred_sample.shape[0]
    ):
        log.warning(
            "Skipping LPAPS-%s: caches have mismatched frames per segment "
            "(gt=%d from %s, pred=%d from %s). Re-extract both with the same "
            "--window_length and --hop.",
            embedding_name,
            gt_sample.shape[0],
            gt_path,
            pred_sample.shape[0],
            pred_path,
        )
        return None

    scores = compute_lpaps(aligned_gt, aligned_pred)
    return sum(scores.values()) / len(scores)


@torch.inference_mode()
def evaluate(
    gt_audio_cache: Path,
    pred_audio_cache: Path,
    selected_metrics: Optional[Iterable[str]] = None,
    *,
    device: Optional[str] = None,
    mmd_batch_size: int = 10192,
    kad_batch_size: int = 4096,
    kad_bandwidth: Optional[float] = None,
    kad_kernel: str = "gaussian",
    kad_bandwidth_max_samples: Optional[int] = 10_000,
    pred_key_prefix: Optional[str] = None,
) -> Dict[str, float]:
    """Compute selected distribution metrics from existing embedding caches only."""
    gt_audio_cache = gt_audio_cache.expanduser()
    pred_audio_cache = pred_audio_cache.expanduser()
    if pred_key_prefix is None:
        prefix_file = pred_audio_cache / "pred_key_prefix.txt"
        if prefix_file.is_file():
            pred_key_prefix = prefix_file.read_text(encoding="utf-8").strip()
            if not pred_key_prefix:
                raise ValueError(f"Empty prediction key prefix file: {prefix_file}")
    if pred_key_prefix is not None:
        log.info("Filtering prediction cache keys by prefix: %s", pred_key_prefix)
    metrics = resolve_metrics(selected_metrics)
    output_metrics: Dict[str, float] = {}

    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    for embedding_name in EMBEDDING_SPECS:
        embedding_metrics = [
            metric
            for metric in metrics
            if metric.startswith(tuple(f"{family}-" for family in METRIC_FAMILIES))
            and metric.endswith(f"-{embedding_name}")
        ]
        if not embedding_metrics:
            continue
        distribution_metrics = [
            metric for metric in embedding_metrics if not metric.startswith("LPAPS-")
        ]
        if distribution_metrics:
            pair = _load_embedding_pair(
                gt_audio_cache,
                pred_audio_cache,
                embedding_name,
                pred_key_prefix=pred_key_prefix,
            )
            if pair is None:
                distribution_metrics = []
            else:
                gt_features, pred_features = pair

        for metric in embedding_metrics:
            family = metric.split("-", 1)[0]
            if family == "LPAPS":
                value = _evaluate_lpaps(
                    gt_audio_cache,
                    pred_audio_cache,
                    embedding_name=embedding_name,
                    pred_key_prefix=pred_key_prefix,
                )
                if value is None:
                    continue
            elif metric not in distribution_metrics:
                continue
            elif family == "FD":
                value = compute_fd(pred_features.numpy(), gt_features.numpy())
            elif family == "MMD":
                value = compute_mmd(
                    pred_features.numpy(),
                    gt_features.numpy(),
                    batch_size=mmd_batch_size,
                    device=target_device,
                )
            elif family == "KAD":
                value = compute_kad(
                    pred_features,
                    gt_features,
                    bandwidth=kad_bandwidth,
                    kernel=kad_kernel,
                    batch_size=kad_batch_size,
                    device=target_device,
                    bandwidth_max_samples=kad_bandwidth_max_samples,
                )
            else:
                raise AssertionError(f"Unhandled metric family: {family}")

            if isinstance(value, torch.Tensor):
                value = value.item()
            output_metrics[metric] = float(value)
            log.info("%-20s: %.10f", metric, output_metrics[metric])

    return output_metrics
