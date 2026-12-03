import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torchaudio
import soundfile as sf
from torch.utils.data import Dataset

log = logging.getLogger()


def _load_audio_sf(path: Path) -> Tuple[torch.Tensor, int]:
    """Load audio with soundfile, returning (waveform [C, T], sample_rate)."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(np.ascontiguousarray(data.T)), int(sr)


def load_waveform(
    path: Path,
    target_sr: int = 48000,
    duration: float = 8.0,
    mono: bool = False,
) -> Tuple[torch.Tensor, int]:
    """Load audio from *path*, resample to *target_sr*, and clip/pad to *duration* seconds."""
    if duration is not None:
        max_samples = int(target_sr * duration)
    else:
        max_samples = None
    waveform, sr_orig = _load_audio_sf(path)  # (C, T)
    if mono:
        waveform = waveform.mean(dim=0, keepdim=True)
    
    # resample if needed
    if sr_orig != target_sr:
        # kaiser_best window
        waveform = torchaudio.functional.resample(
            waveform, orig_freq=sr_orig, new_freq=target_sr,
            lowpass_filter_width=64,
            rolloff=0.9475937167399596,
            resampling_method="sinc_interp_kaiser",
            beta=14.769656459379492,
        )
    # clip or pad
    if max_samples is not None:
        if waveform.size(1) < max_samples:
            pad = max_samples - waveform.size(1)
            waveform = torch.nn.functional.pad(waveform, (0, pad))
        else:
            waveform = waveform[:, :max_samples]


    sr = target_sr
        
    return waveform, sr


class AudioDataset(Dataset):
    def __init__(
        self,
        datalist: List[Path],
        audio_length: float = 8.0,
        sr: int = 48000,
        mono: bool = False,
        limit_num: int = None,
    ):
        self.datalist = datalist[:limit_num] if limit_num else datalist
        self.sr = sr
        self.audio_length = audio_length
        self.mono = mono
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        filename = self.datalist[idx]
        # load and clip to duration
        waveform, sr = load_waveform(filename, target_sr=self.sr, duration=self.audio_length, mono=self.mono)
        # return stereo Tensor and sample key
        return waveform.float(), filename.stem
    
    def __len__(self):
        return len(self.datalist)


