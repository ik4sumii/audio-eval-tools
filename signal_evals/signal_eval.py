import csv
import multiprocessing as mp
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import argbind
import soundfile as sf
import torch
from audiotools import AudioSignal
from audiotools.core import util
from audiotools.ml.decorators import Tracker
from src import losses
import pandas as pd

# ViSQOL's audio mode is calibrated for 48 kHz mono input.
VISQOL_SR = 48_000


@dataclass
class State:
    stft_loss: losses.MultiScaleSTFTLoss
    mel_loss: losses.MelSpectrogramLoss
    waveform_loss: losses.L1Loss
    sisdr_loss: losses.SISDRLoss
    nsdr_loss: losses.SDRLoss


_VISQOL_CACHE = {}


def _get_visqol_manager(visqol_build_dir: str):
    """Return a ViSQOL manager configured for audio mode, building it once per process.

    ViSQOL must be compiled with Bazel first; see signal_evals/VISQOL_SETUP.md.
    """
    cached = _VISQOL_CACHE.get(visqol_build_dir)
    if cached is not None:
        return cached

    build_root = Path(visqol_build_dir)
    build_lib = build_root / "build" / "lib"
    if not build_lib.is_dir():
        raise RuntimeError(
            f"ViSQOL build directory not found: {build_lib}. "
            "See signal_evals/VISQOL_SETUP.md for build instructions."
        )
    if str(build_lib) not in sys.path:
        sys.path.insert(0, str(build_lib))

    from visqol import visqol_lib_py

    # Importing the generated protos registers Visqol's message types in the
    # descriptor pool; without them Run() cannot build its result message.
    from visqol.pb2 import similarity_result_pb2, visqol_config_pb2  # noqa: F401

    model = build_root / "model" / "libsvm_nu_svr_model.txt"
    if not model.is_file():
        raise RuntimeError(
            f"ViSQOL audio model not found: {model}. "
            "It ships with the ViSQOL source tree."
        )

    manager = visqol_lib_py.VisqolManager()
    # Audio (music) mode: the speech flags and the lattice model belong to
    # ViSQOL's speech mode, which maps similarity to quality differently.
    # The binding exposes no defaults, so every argument is passed explicitly.
    manager.Init(
        visqol_lib_py.FilePath(str(model)),
        False,  # use_speech_mode
        False,  # use_unscaled_speech
        60,     # search_window
        False,  # use_lattice_model
        False,  # disable_global_alignment
        False,  # disable_realignment
    )
    _VISQOL_CACHE[visqol_build_dir] = (manager, visqol_lib_py)
    return manager, visqol_lib_py


def _run_visqol(visqol_build_dir: str, reference: AudioSignal, degraded: AudioSignal) -> float:
    """Return the audio-mode MOS-LQO for one aligned pair.

    ViSQOL reads from disk and expects 48 kHz mono, so the signals are
    resampled and written to a temporary directory.
    """
    manager, visqol_lib_py = _get_visqol_manager(visqol_build_dir)

    with tempfile.TemporaryDirectory() as tmp:
        written = []
        for name, signal in (("reference.wav", reference), ("degraded.wav", degraded)):
            prepared = signal.clone()
            if prepared.sample_rate != VISQOL_SR:
                prepared = prepared.resample(VISQOL_SR)
            if prepared.num_channels > 1:
                prepared = prepared.to_mono()
            path = Path(tmp) / name
            sf.write(str(path), prepared.audio_data[0, 0].cpu().numpy(), VISQOL_SR)
            written.append(path)
        result = manager.Run(
            visqol_lib_py.FilePath(str(written[0])),
            visqol_lib_py.FilePath(str(written[1])),
        )
    return result.moslqo


def get_metrics(signal_path, recons_path, state, target_sr: int = None, enable_visqol: bool = False, visqol_build_dir: str = None):
    output = {}
    signal = AudioSignal(signal_path)
    recons = AudioSignal(recons_path)

    if target_sr is not None:
        # explicit target SR: resample everything
        sr = target_sr
        if signal.sample_rate != sr:
            x = signal.clone().resample(sr)
        else:
            x = signal
        if recons.sample_rate != sr:
            y = recons.clone().resample(sr)
        else:
            y = recons
    else:
        # default: use GT's native SR; resample pred to match if needed
        sr = signal.sample_rate
        x = signal
        if recons.sample_rate != sr:
            print(f"Warning: resampling pred {recons_path} from {recons.sample_rate} Hz to GT's {sr} Hz")
            y = recons.clone().resample(sr)
        else:
            y = recons

    if x.shape != y.shape:
        min_len = min(x.shape[2], y.shape[2])
        x = x[:, :, :min_len]
        y = y[:, :, :min_len]

    sr_label = f"{sr / 1000:.4g}k"
    output.update(
        {
            f"mel-{sr_label}": state.mel_loss(x, y),
            f"stft-{sr_label}": state.stft_loss(x, y),
            f"waveform-{sr_label}": state.waveform_loss(x, y),
            f"sisdr-{sr_label}": state.sisdr_loss(x, y),
            f"nsdr-{sr_label}": state.nsdr_loss(x, y),
        }
    )

    if enable_visqol:
        try:
            output[f"visqol-{sr_label}"] = _run_visqol(visqol_build_dir, x, y)
        except Exception as e:
            print(f"ViSQOL failed for {signal_path}: {e}")
            output[f"visqol-{sr_label}"] = float("nan")

    output["path"] = signal.path_to_file
    output.update(signal.metadata)
    return output


@argbind.bind(without_prefix=True)
@torch.no_grad()
def evaluate(
    gt_audio: str = "samples/gt_audio",
    pred_audio: str = "samples/pred_audio",
    save_path: str = "results",
    n_proc: int = 1,
    target_sr: int = None,
    enable_visqol: bool = False,
    visqol_build_dir: str = "visqol",
):
    """Compute signal-level metrics between paired GT and predicted audio files.

    Parameters
    ----------
    gt_audio : str
        Directory containing ground-truth audio files.
    pred_audio : str
        Directory containing predicted/generated audio files. Files are paired
        by filename with gt_audio.
    save_path : str
        Directory to write the output CSV.
    n_proc : int
        Number of parallel worker processes.
    target_sr : int, optional
        If set, resample all audio to this sample rate before computing metrics.
        If None (default), use each GT file's native sample rate and resample
        the prediction to match.
    enable_visqol : bool
        If True, compute ViSQOL MOS-LQO in addition to signal metrics.
        Requires ViSQOL to be built first (see signal_evals/visqol/README.md).
    visqol_build_dir : str
        Path to the ViSQOL source directory containing the Bazel build output.
        Defaults to 'visqol' (relative to signal_evals/).
    """
    tracker = Tracker()

    state = State(
        waveform_loss=losses.L1Loss(),
        stft_loss=losses.MultiScaleSTFTLoss(),
        mel_loss=losses.MelSpectrogramLoss(),
        sisdr_loss=losses.SISDRLoss(),
        nsdr_loss=losses.SDRLoss(),
    )

    audio_files = util.find_audio(gt_audio)
    if not audio_files:
        raise FileNotFoundError(f"No audio files found under --gt_audio {gt_audio}")
    pred_audio_path = Path(pred_audio)
    if not pred_audio_path.is_dir():
        raise NotADirectoryError(f"--pred_audio directory not found: {pred_audio}")
    Path(save_path).mkdir(parents=True, exist_ok=True)

    # determine output filename: reflect the actual SR used
    if target_sr is not None:
        sr_label = f"{target_sr / 1000:.4g}k"
    else:
        sr_label = f"{sf.info(str(audio_files[0])).samplerate / 1000:.4g}k"

    output_csv = Path(save_path) / f"signal_metrics_{sr_label}.csv"

    @tracker.track("metrics", len(audio_files))
    def record(future, writer):
        o = future.result()
        for k, v in o.items():
            if torch.is_tensor(v):
                o[k] = v.item()
        writer.writerow(o)
        o.pop("path")
        return o

    print(f"Beginning eval ({len(audio_files)} files) → {output_csv}")
    futures = []
    with tracker.live:
        with open(output_csv, "w") as csvfile:
            with ProcessPoolExecutor(n_proc, mp.get_context("fork")) as pool:
                for i in range(len(audio_files)):
                    future = pool.submit(
                        get_metrics,
                        audio_files[i],
                        pred_audio_path / audio_files[i].name,
                        state,
                        target_sr,
                        enable_visqol,
                        visqol_build_dir,
                    )
                    futures.append(future)

                keys = list(futures[0].result().keys())
                writer = csv.DictWriter(csvfile, fieldnames=keys)
                writer.writeheader()

                for future in futures:
                    record(future, writer)

        tracker.done("test", f"N={len(audio_files)}")

    # append average row
    df = pd.read_csv(output_csv)
    avg_metrics = df.mean(numeric_only=True)
    with open(output_csv, "a") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=keys)
        writer.writerow({"path": "average", **avg_metrics.to_dict()})

    print(f"Results written to {output_csv}")


if __name__ == "__main__":
    args = argbind.parse_args()
    with argbind.scope(args):
        evaluate()
