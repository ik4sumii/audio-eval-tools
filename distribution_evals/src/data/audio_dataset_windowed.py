import math
import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torchaudio
import soundfile as sf
from torch.utils.data import Dataset

log = logging.getLogger()


def _load_audio_sf(
    path: Path,
    frame_offset: int = 0,
    num_frames: int = -1,
) -> Tuple[torch.Tensor, int]:
    """Load audio with soundfile, returning (waveform [C, T], sample_rate).

    Uses soundfile's native slicing to avoid loading the full file when only
    a window is needed — this avoids the torchcodec dependency introduced in
    torchaudio >= 2.6.
    """
    stop = None if num_frames < 0 else frame_offset + num_frames
    data, sr = sf.read(str(path), start=frame_offset, stop=stop, dtype="float32", always_2d=True)
    # soundfile returns (T, C); transpose to (C, T)
    waveform = torch.from_numpy(np.ascontiguousarray(data.T))
    return waveform, int(sr)


def _audio_metadata(path: Path) -> Tuple[int, int]:
    """Return ``(sample_rate, num_frames)`` without decoding the full file."""
    try:
        info = sf.info(str(path))
        sample_rate = int(info.samplerate)
        num_frames = int(info.frames)
        if sample_rate <= 0 or num_frames < 0:
            raise ValueError(
                f"invalid metadata: sample_rate={sample_rate}, frames={num_frames}"
            )
        return sample_rate, num_frames
    except Exception as metadata_error:
        # Some compressed formats/backends may not be understood by libsndfile.
        # This fallback is deliberately per file; the returned sample rate is
        # stored in every window entry and is never shared with another file.
        try:
            waveform, sample_rate = _load_audio_sf(path)
        except Exception as load_error:
            raise RuntimeError(f"Unable to read audio metadata for {path}") from load_error
        log.warning(
            "soundfile.info failed for %s (%s); decoded the file to read metadata",
            path,
            metadata_error,
        )
        return int(sample_rate), int(waveform.shape[-1])


def _resample_if_needed(waveform: torch.Tensor, sr_orig: int, target_sr: int) -> torch.Tensor:
    
    if waveform.numel() == 0:
        # empty waveform, return silent
        num_frames = 0
        if sr_orig > 0 and target_sr > 0:
            duration_sec = 0.0
            num_frames = int(math.ceil(duration_sec * target_sr))
        return torch.zeros((waveform.size(0), num_frames), dtype=waveform.dtype)
    
    if sr_orig != target_sr:
        waveform = torchaudio.functional.resample(
            waveform, orig_freq=sr_orig, new_freq=target_sr,
            lowpass_filter_width=64,
            rolloff=0.9475937167399596,
            resampling_method="sinc_interp_kaiser",
            beta=14.769656459379492,
        )
    return waveform


class WindowedAudioDataset(Dataset):
    """
    Produce fixed-length windows from a set of audio files.

    Each dataset item is a tuple (waveform, key) where `key` is
    `{stem}_seg{index}` and waveform is a Tensor shaped (1, N).

    The dataset uses frame-level loading (torchaudio.load with frame_offset/num_frames)
    when available so very long files are not fully read into memory.
    """

    def __init__(
        self,
        datalist: List[Path],
        window_length: float = 10.0,
        hop: float = None,
        sr: int = 48000,
        sr_orig: int = 44100,
        mono: bool = True,
        sample_ids: Optional[List[str]] = None,
    ):
        self.sr = sr
        self.mono = mono
        self.window_length = float(window_length)
        self.hop = float(hop) if hop is not None else float(window_length)
        # Kept in the signature for backwards compatibility. Sample rate is
        # now recorded per entry; a single dataset-level value is incorrect
        # for collections containing both 44.1 kHz and 48 kHz files.
        _ = sr_orig

        if sample_ids is None:
            sample_ids = [path.stem for path in datalist]
        if len(sample_ids) != len(datalist):
            raise ValueError(
                "sample_ids and datalist must contain the same number of entries"
            )
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError("sample_ids must be unique")

        # Entries contain the source sample rate so offsets and lengths are
        # computed in the frame units of the corresponding file.
        # (path, sample_id, seg_idx, start_seconds, source_sample_rate)
        entries = []
        for p, sample_id in zip(datalist, sample_ids):
            source_sr, num_frames = _audio_metadata(p)
            duration = float(num_frames) / float(source_sr)

            if duration <= 0:
                # add a single window at 0
                entries.append((p, sample_id, 0, 0.0, source_sr))
                log.warning("Audio file %s has non-positive duration (%ss); added single segment at start.", p, duration)
            else:
                if duration <= self.window_length:
                    entries.append((p, sample_id, 0, 0.0, source_sr))
                else:
                    # compute number of windows
                    step = self.hop
                    n_windows = int((duration - self.window_length) / step) + 1
                    for i in range(n_windows):
                        start = i * step
                        # Ensure start time doesn't exceed what would cause start_frame > total samples
                        # Convert to frame space to check validity
                        if start >= duration:
                            break
                        # if start + self.window_length > duration:
                        #     # shift start to align the last window to the end
                        #     start = max(0.0, duration - self.window_length)
                        entries.append((p, sample_id, i, float(start), source_sr))

        self.entries = entries
        log.info("WindowedAudioDataset: %d segments from %d audio files.", len(self.entries), len(datalist))
        
    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        path, sample_id, seg_idx, start_sec, source_sr = self.entries[idx]
        # compute frame offset and num frames
        start_frame = int(round(start_sec * source_sr))
        num_frames = int(round(self.window_length * source_sr))

        waveform, sr_orig = _load_audio_sf(path, frame_offset=start_frame, num_frames=num_frames)

        if int(sr_orig) != source_sr:
            raise RuntimeError(
                f"Sample rate changed between metadata read and decode for {path}: "
                f"metadata={source_sr}, decoded={sr_orig}"
            )

        # to mono
        if self.mono and waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # resample
        waveform = _resample_if_needed(waveform, sr_orig, self.sr)
        
        target_num_frames = int(round(self.window_length * self.sr))

        # pad if shorter than required
        if waveform.size(1) < target_num_frames:
            pad = target_num_frames - waveform.size(1)
            waveform = torch.nn.functional.pad(waveform, (0, pad))
        elif waveform.size(1) > target_num_frames:
            waveform = waveform[:, :target_num_frames]

        key = f"{sample_id}_seg{seg_idx}"
        return waveform.float(), key

class WholeSongAudioDataset(torch.utils.data.Dataset):
    """
    Load entire audio files (no windowing). Returns variable-length tensors.
    Use with batch_size=1 or a custom collate_fn.
    """

    def __init__(self, datalist: List[Path], sr: int = 24000, mono: bool = True):
        self.datalist = datalist
        self.sr = sr
        self.mono = mono

    def __len__(self):
        return len(self.datalist)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        path = self.datalist[idx]
        waveform, sr_orig = _load_audio_sf(path)

        if self.mono and waveform.size(0) > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if sr_orig != self.sr:
            waveform = torchaudio.functional.resample(waveform, sr_orig, self.sr)

        return waveform.squeeze(0).float(), path.stem  # (T,), key
