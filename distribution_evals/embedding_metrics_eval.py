"""Compute selected distribution metrics from precomputed embedding caches."""

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Dict

import torch

from src.evaluate import evaluate, resolve_metrics

log = logging.getLogger(__name__)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute distribution metrics without extracting audio embeddings."
    )
    parser.add_argument("--gt_cache", type=Path, required=True)
    parser.add_argument("--pred_cache", type=Path, required=True)
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["all"],
        help=(
            "Metric families or exact JSON keys (space- or comma-separated). "
            "Choices include all, fd, mmd, kad, lpaps, KAD-LAION-CLAP, "
            "LPAPS-VGGish, etc."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute and replace selected keys already present in output_metrics.json.",
    )
    parser.add_argument(
        "--output_json",
        type=Path,
        help="Output JSON path (default: <pred_cache>/output_metrics.json).",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device for MMD and KAD (default: cuda when available).",
    )
    parser.add_argument("--mmd_batch_size", type=int, default=10192)
    parser.add_argument("--kad_batch_size", type=int, default=4096)
    parser.add_argument("--kad_bandwidth", type=float)
    parser.add_argument(
        "--kad_bandwidth_max_samples",
        "--kad-bandwidth-max-samples",
        type=int,
        default=10_000,
        help=(
            "Maximum GT embeddings used by the KAD median-bandwidth heuristic "
            "(default: 10000; use 0 for exact/full torch.pdist)."
        ),
    )
    parser.add_argument(
        "--kad_kernel", choices=("gaussian", "iq", "imq"), default="gaussian"
    )
    return parser


def load_existing_metrics(output_json: Path) -> Dict[str, object]:
    if not output_json.exists():
        return {}
    try:
        with output_json.open() as file:
            metrics = json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {output_json}: {error}") from error
    if not isinstance(metrics, dict):
        raise ValueError(f"Expected a JSON object in {output_json}")
    return metrics


def write_metrics_atomic(output_json: Path, metrics: Dict[str, object]) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_json.with_name(f".{output_json.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w") as file:
            json.dump(metrics, file, indent=4, sort_keys=True)
            file.write("\n")
        temporary.replace(output_json)
    finally:
        temporary.unlink(missing_ok=True)


def main(args: argparse.Namespace) -> Dict[str, object]:
    gt_cache = args.gt_cache.expanduser()
    pred_cache = args.pred_cache.expanduser()
    if not gt_cache.is_dir():
        raise NotADirectoryError(f"GT cache directory not found: {gt_cache}")
    if not pred_cache.is_dir():
        raise NotADirectoryError(f"Prediction cache directory not found: {pred_cache}")

    output_json = (
        args.output_json.expanduser()
        if args.output_json is not None
        else pred_cache / "output_metrics.json"
    )
    requested = resolve_metrics(args.metrics)
    existing = load_existing_metrics(output_json)
    pending = requested if args.overwrite else [key for key in requested if key not in existing]

    skipped = [key for key in requested if key not in pending]
    if skipped:
        log.info("Keeping %d existing metric key(s): %s", len(skipped), ", ".join(skipped))
    if not pending:
        log.info("Nothing to compute; all requested metric keys already exist in %s", output_json)
        return existing

    log.info("GT cache: %s", gt_cache)
    log.info("Prediction cache: %s", pred_cache)
    log.info("Computing: %s", ", ".join(pending))
    bandwidth_max_samples = getattr(args, "kad_bandwidth_max_samples", 10_000)
    if bandwidth_max_samples < 0:
        raise ValueError("--kad_bandwidth_max_samples must be 0 or greater")
    if bandwidth_max_samples == 0:
        bandwidth_max_samples = None

    computed = evaluate(
        gt_audio_cache=gt_cache,
        pred_audio_cache=pred_cache,
        selected_metrics=pending,
        device=args.device,
        mmd_batch_size=args.mmd_batch_size,
        kad_batch_size=args.kad_batch_size,
        kad_bandwidth=args.kad_bandwidth,
        kad_kernel=args.kad_kernel,
        kad_bandwidth_max_samples=bandwidth_max_samples,
    )
    if not computed:
        raise RuntimeError("No metrics were computed; check that the requested caches exist")

    existing.update(computed)
    write_metrics_atomic(output_json, existing)
    log.info("Wrote %d computed metric(s) to %s", len(computed), output_json)
    return existing


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    main(get_parser().parse_args())
