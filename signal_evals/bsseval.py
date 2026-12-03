#!/usr/bin/env python3
"""Resumable BSSEval v4 evaluation (SDR / ISR / SIR / SAR) for a set of stems.

BSSEval v4 scores all stems of a track jointly, because interference (SIR) is
defined as leakage from the other sources. It therefore takes one directory per
stem rather than the single prediction directory that signal_eval.py uses.

Predictions define the sample rate and channel count for each track. References
are resampled and channel-matched before all stems are evaluated jointly.

Results are written next to the predictions, one CSV per stem, and a run that is
interrupted resumes from them.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import librosa
import museval
import numpy as np
import pandas as pd
import soundfile as sf


CSV_FIELDS = ["track", "sdr", "isr", "sir", "sar"]
CONFIG_NAME = "bsseval_metrics_config.json"


def csv_name(sample_rate: int) -> str:
    """Name the output after the rate it was computed at.

    Predictions are evaluated at their native rate, so a fixed filename would
    let runs at different rates overwrite each other.
    """
    return f"bsseval_metrics_{sample_rate / 1000:.4g}k.csv"


def checkpoint_config(stems: list[str], sample_rate: int) -> dict:
    """Settings a saved CSV must agree with before it is reused as a checkpoint."""
    return {
        "format_version": 4,
        "reference_alignment": "match_prediction_per_track",
        "prediction_format": "native",
        "silent_reference_policy": "exclude_from_joint_eval_and_report_nan",
        "stems": stems,
        "sample_rate": sample_rate,
        "window_seconds": 1.0,
        "filters_len": 64,
    }


def match_channels(data: np.ndarray, target_channels: int) -> np.ndarray:
    source_channels = data.shape[1]
    if source_channels == target_channels:
        return data
    if target_channels == 1:
        return data.mean(axis=1, keepdims=True, dtype=np.float32)
    if source_channels == 1 and target_channels == 2:
        return np.repeat(data, 2, axis=1)
    raise ValueError(
        f"Cannot safely match {source_channels} reference channels to "
        f"{target_channels} prediction channels"
    )


def load_audio(
    path: str | Path,
    target_sr: int | None = None,
    target_channels: int | None = None,
) -> tuple[np.ndarray, int]:
    data, sample_rate = sf.read(path, dtype="float32")
    if data.ndim == 1:
        data = data[:, np.newaxis]
    if target_sr is not None and sample_rate != target_sr:
        data = np.stack(
            [
                librosa.resample(
                    data[:, channel], orig_sr=sample_rate, target_sr=target_sr
                )
                for channel in range(data.shape[1])
            ],
            axis=1,
        )
        sample_rate = target_sr
    if target_channels is not None:
        data = match_channels(data, target_channels)
    return np.asarray(data, dtype=np.float32), sample_rate


def evaluate_track(task):
    track_name, stems, gt_dirs, pred_dirs = task
    estimates = []
    prediction_rates = set()
    prediction_channels = set()

    for stem in stems:
        path = Path(pred_dirs[stem]) / track_name
        estimate, sample_rate = load_audio(path)
        estimates.append(estimate)
        prediction_rates.add(sample_rate)
        prediction_channels.add(estimate.shape[1])

    if len(prediction_rates) != 1 or len(prediction_channels) != 1:
        raise ValueError(
            f"Predicted stems for {track_name} do not share one format: "
            f"sample_rates={sorted(prediction_rates)}, "
            f"channels={sorted(prediction_channels)}"
        )

    target_sr = prediction_rates.pop()
    target_channels = prediction_channels.pop()
    if target_channels not in (1, 2):
        raise ValueError(
            f"Expected mono or stereo predictions, got {target_channels} channels"
        )

    references = []
    for stem in stems:
        path = Path(gt_dirs[stem]) / track_name
        reference, _ = load_audio(
            path, target_sr=target_sr, target_channels=target_channels
        )
        references.append(reference)

    minimum_length = min(
        *(audio.shape[0] for audio in references),
        *(audio.shape[0] for audio in estimates),
    )
    references_array = np.stack(
        [audio[:minimum_length] for audio in references], axis=0
    )
    estimates_array = np.stack(
        [audio[:minimum_length] for audio in estimates], axis=0
    )

    # A DDSS track need not contain every target instrument. Museval correctly
    # rejects an all-zero reference because that source has no identifiable
    # decomposition. Evaluate only stems that are present in this track and
    # report undefined metrics (NaN) for absent references.
    silent_references = np.all(references_array == 0, axis=(1, 2))
    active_indices = np.flatnonzero(~silent_references)
    if active_indices.size == 0:
        return {
            stem: {"track": track_name, **{metric: np.nan for metric in CSV_FIELDS[1:]}}
            for stem in stems
        }

    active_references = references_array[active_indices]
    active_estimates = estimates_array[active_indices]
    silent_estimates = np.all(active_estimates == 0, axis=(1, 2))
    solver_estimates = (
        active_estimates.copy() if np.any(silent_estimates) else active_estimates
    )
    solver_estimates[silent_estimates] = (
        active_references[silent_estimates] * 1e-12
    )

    sdr, isr, sir, sar, _ = museval.metrics.bss_eval(
        active_references,
        solver_estimates,
        window=target_sr,
        hop=target_sr,
        filters_len=64,
    )

    output = {
        stem: {"track": track_name, **{metric: np.nan for metric in CSV_FIELDS[1:]}}
        for stem in stems
    }
    for active_position, source_index in enumerate(active_indices):
        stem = stems[source_index]
        values = (
            sdr[active_position],
            isr[active_position],
            sir[active_position],
            sar[active_position],
        )
        output[stem] = {
            "track": track_name,
            **{
                metric: (
                    np.nan
                    if silent_estimates[active_position]
                    else float(np.nanmedian(value))
                )
                for metric, value in zip(CSV_FIELDS[1:], values)
            },
        }
    return output


def compatible_checkpoint(directory: str, config: dict) -> bool:
    try:
        saved = json.loads((Path(directory) / CONFIG_NAME).read_text("utf-8"))
        return saved == config
    except (OSError, ValueError, TypeError):
        return False


def load_completed(
    stems: list[str],
    pred_dirs: dict[str, str],
    tracks: set[str],
    config: dict,
    output_name: str,
):
    rows_by_stem = {}
    common_tracks = set(tracks)
    for stem in stems:
        rows = {}
        csv_path = Path(pred_dirs[stem]) / output_name
        if csv_path.is_file() and compatible_checkpoint(pred_dirs[stem], config):
            try:
                frame = pd.read_csv(csv_path)
                if set(CSV_FIELDS).issubset(frame.columns):
                    for row in frame.to_dict("records"):
                        track = row.get("track")
                        if track in tracks:
                            rows[track] = {field: row[field] for field in CSV_FIELDS}
            except (OSError, ValueError, KeyError, pd.errors.ParserError):
                rows = {}
        rows_by_stem[stem] = rows
        common_tracks.intersection_update(rows)

    return {
        stem: {track: rows_by_stem[stem][track] for track in common_tracks}
        for stem in stems
    }, common_tracks


def save_checkpoint(
    stems: list[str],
    rows_by_stem: dict,
    pred_dirs: dict[str, str],
    config: dict,
    output_name: str,
):
    for stem in stems:
        rows = [rows_by_stem[stem][name] for name in sorted(rows_by_stem[stem])]
        if not rows:
            continue
        frame = pd.DataFrame(rows, columns=CSV_FIELDS)
        average = {
            metric: frame[metric].mean() for metric in CSV_FIELDS if metric != "track"
        }
        frame = pd.concat(
            [frame, pd.DataFrame([{"track": "average", **average}])],
            ignore_index=True,
        )

        output = Path(pred_dirs[stem]) / output_name
        temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
        frame.to_csv(temporary, index=False)
        os.replace(temporary, output)

        config_output = Path(pred_dirs[stem]) / CONFIG_NAME
        config_temporary = config_output.with_name(
            f".{config_output.name}.{os.getpid()}.tmp"
        )
        config_temporary.write_text(
            json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(config_temporary, config_output)


def audio_names(directory: Path) -> set[str]:
    return {
        path.name
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in {".wav", ".flac"}
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description="Resumable multi-stem BSSEval v4 (SDR/ISR/SIR/SAR)"
    )
    parser.add_argument(
        "--stems", nargs="+", required=True,
        help="Stem names, which are also the subdirectory names under the roots. "
             "At least two are required, since SIR is defined across sources.",
    )
    parser.add_argument(
        "--gt_root", required=True,
        help="Directory containing one subdirectory per stem of reference audio.",
    )
    parser.add_argument(
        "--pred_root", required=True,
        help="Directory containing one subdirectory per stem of predicted audio. "
             "The per-stem CSV is written here.",
    )
    parser.add_argument("--n_proc", type=int, default=1, help="Worker processes.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    stems = list(dict.fromkeys(args.stems))
    if len(stems) < 2:
        raise ValueError("BSSEval requires at least two stems")

    gt_dirs = {stem: str(Path(args.gt_root) / stem) for stem in stems}
    pred_dirs = {stem: str(Path(args.pred_root) / stem) for stem in stems}
    for directory in (*gt_dirs.values(), *pred_dirs.values()):
        if not Path(directory).is_dir():
            raise FileNotFoundError(f"Missing stem directory: {directory}")

    file_sets = {
        f"gt/{stem}": audio_names(Path(gt_dirs[stem])) for stem in stems
    } | {
        f"pred/{stem}": audio_names(Path(pred_dirs[stem])) for stem in stems
    }
    tracks = next(iter(file_sets.values())).copy()
    if not tracks or any(names != tracks for names in file_sets.values()):
        counts = {name: len(files) for name, files in file_sets.items()}
        raise ValueError(f"Stem file sets do not match: {counts}")

    # Predictions set the rate, so read it from one of them rather than
    # assuming a value. Tracks are required to share a format above.
    probe = Path(pred_dirs[stems[0]]) / sorted(tracks)[0]
    sample_rate = sf.info(str(probe)).samplerate
    output_name = csv_name(sample_rate)

    config = checkpoint_config(stems, sample_rate)
    rows, completed = load_completed(stems, pred_dirs, tracks, config, output_name)
    pending = sorted(tracks - completed)
    print(
        f"Multi-stem BSSEval at {sample_rate} Hz: {len(stems)} stems, "
        f"{len(tracks)} tracks; {len(completed)} complete, {len(pending)} pending"
    )
    print(f"Writing {output_name} into each prediction stem directory")

    if pending:
        context = mp.get_context("spawn")
        tasks = [(name, stems, gt_dirs, pred_dirs) for name in pending]
        with ProcessPoolExecutor(
            max_workers=args.n_proc, mp_context=context
        ) as executor:
            futures = {
                executor.submit(evaluate_track, task): task[0] for task in tasks
            }
            for index, future in enumerate(as_completed(futures), start=1):
                name = futures[future]
                result = future.result()
                for stem, metrics in result.items():
                    rows[stem][name] = metrics
                save_checkpoint(stems, rows, pred_dirs, config, output_name)
                status = " | ".join(
                    f"{stem}: SIR={result[stem]['sir']:.2f}" for stem in stems
                )
                print(f"  [{index}/{len(pending)}] {name} | {status}", flush=True)

    save_checkpoint(stems, rows, pred_dirs, config, output_name)
    if any(len(rows[stem]) != len(tracks) for stem in stems):
        counts = {stem: len(rows[stem]) for stem in stems}
        raise RuntimeError(f"Incomplete BSSEval output: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
