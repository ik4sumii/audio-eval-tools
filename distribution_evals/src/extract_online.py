import logging
from pathlib import Path
import os

import torch
import torchopenl3
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd

from src.data.audio_dataset_windowed import WindowedAudioDataset, WholeSongAudioDataset
from src.extraction_models import ExtractionModels
from laion_clap.training import data

from typing import Iterable, Optional, List

log = logging.getLogger()

EXTRACTION_FEATURES = ("vggish", "passt", "openl3", "clap", "lpaps", "mert")


def resolve_extraction_features(features: Optional[Iterable[str]]) -> list[str]:
    """Resolve ``all`` and comma-separated feature selectors."""
    if features is None:
        return list(EXTRACTION_FEATURES)
    tokens = []
    for value in features:
        tokens.extend(token.strip().lower() for token in value.split(",") if token.strip())
    if not tokens:
        raise ValueError("At least one extraction feature must be selected")
    unknown = set(tokens) - set(EXTRACTION_FEATURES) - {"all"}
    if unknown:
        raise ValueError(
            f"Unknown extraction features: {sorted(unknown)}; choose from "
            f"all, {', '.join(EXTRACTION_FEATURES)}"
        )
    selected = set(EXTRACTION_FEATURES) if "all" in tokens else set(tokens)
    return [name for name in EXTRACTION_FEATURES if name in selected]


def _prepare_openl3_audio(waveform: torch.Tensor) -> torch.Tensor:
    """Convert DataLoader ``(batch, 1, time)`` audio to OpenL3 ``(batch, time)``."""
    if waveform.ndim != 3 or waveform.shape[1] != 1:
        raise ValueError(
            "OpenL3 expects mono DataLoader audio shaped (batch, 1, time); "
            f"received {tuple(waveform.shape)}"
        )
    return waveform.squeeze(1)


def _save_cache(value, path: Path) -> None:
    """Atomically replace a cache so interruption leaves the old file intact."""
    temporary_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(value, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


@torch.inference_mode()
def extract_online(
    audio_path: Path,
    output_path: Path,
    clap_model_path: Optional[Path] = None,
    *,
    audio_files: Optional[List[Path]] = None,
    sample_ids: Optional[List[str]] = None,
    csv_path: Optional[Path] = None,
    window_length: float = 10.0,
    hop: float = None,
    sr: int = 48000,
    batch_size: int = 64,
    num_workers: int = 8,
    device: str = 'cuda',
    force_recompute: bool = False,
    features: Optional[Iterable[str]] = None,
):

    if audio_files is not None and csv_path is not None:
        raise ValueError("Specify either audio_files or csv_path, not both")

    if audio_files is not None:
        audios = [Path(path) for path in audio_files]
        missing = [path for path in audios if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Audio file does not exist: {missing[0]}")
    elif csv_path is not None:
        df = pd.read_csv(csv_path)
        col_candidates = [c for c in df.columns if c.lower() in ("audio_path")]
        if not col_candidates:
            raise ValueError("No suitable column found in CSV for audio paths.")
        audio_col = col_candidates[0]
        audio_paths: List[Path] = []
        for v in df[audio_col].astype(str):
            apath = Path(v)
            if apath.is_file():
                audio_paths.append(apath)
            else:
                log.warning(f"[SKIP] audio not found for CSV entry: {apath}")
        audios = sorted(audio_paths, key=lambda x: x.stem)
    else:
        audio_paths = []
        for root, dirs, files in os.walk(audio_path):
            for fname in files:
                if fname.lower().endswith(('.wav', '.flac', '.mp3')):
                    audio_paths.append(Path(root) / fname)
        audios = sorted(audio_paths, key=lambda x: x.stem)

    if sample_ids is not None and len(sample_ids) != len(audios):
        raise ValueError(
            "sample_ids and discovered audio files must have the same length"
        )

    log.info(f'{len(audios)} audio files found (recursively).')

    output_path.mkdir(parents=True, exist_ok=True)

    selected_features = resolve_extraction_features(features)

    feature_paths = {
        "vggish": (output_path / 'vggish_features.pth',),
        "passt": (
            output_path / 'passt_features_embed.pth',
            output_path / 'passt_logits.pth',
        ),
        "openl3": (output_path / 'openl3.pth',),
        "clap": (output_path / 'clap_laion_audio.pth',),
        "lpaps": (output_path / 'lpaps_clap_audio.pth',),
        "mert": (output_path / 'mert_features.pth',),
    }
    labels = {
        "vggish": "VGGish",
        "passt": "PaSST",
        "openl3": "OpenL3",
        "clap": "L-CLAP",
        "lpaps": "LPAPS-L-CLAP",
        "mert": "MERT",
    }

    def should_extract(label: str, *paths: Path) -> bool:
        if force_recompute:
            log.info('Recomputing %s cache (--recompute-*-cache).', label)
            return True
        if all(path.is_file() for path in paths):
            log.info(
                'Skipping %s; cache already exists: %s',
                label,
                ', '.join(str(path) for path in paths),
            )
            return False
        return True

    run_features = {
        name
        for name in selected_features
        if should_extract(labels[name], *feature_paths[name])
    }
    if not run_features:
        log.info("All selected feature caches already exist; nothing to extract.")
        return

    if run_features & {"clap", "lpaps"} and clap_model_path is None:
        raise ValueError(
            "clap_model_path must be provided when extracting 'clap' or 'lpaps' features. "
            "Download a LAION-CLAP checkpoint and pass it via --clap_model_path."
        )

    log.info("Feature extractors selected for this run: %s", ", ".join(sorted(run_features)))
    models = ExtractionModels(
        clap_model_path=clap_model_path,
        features=run_features,
    ).to(device).eval()

    # VGGish (16k)
    vggish_feature_path = feature_paths["vggish"][0]
    if "vggish" in run_features:
        dataset = WindowedAudioDataset(
            audios,
            window_length=window_length,
            hop=hop,
            sr=16_000,
            mono=True,
            sample_ids=sample_ids,
        )
        loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=True)
        out_dict = {}
        for wav, filename in tqdm(loader, desc="VGGish"):
            wav = wav.squeeze(1).float().to(device)
            features = models.vggish(wav).cpu()
            for i, f_name in enumerate(filename):
                out_dict[f_name] = features[i]

        log.info(f'Saving {len(out_dict)} features to {vggish_feature_path}')
        _save_cache(out_dict, vggish_feature_path)
        del out_dict
    
    # dataloader for 32kHz. 
    # extract features with PaSST
    passt_feature_path, passt_logits_path = feature_paths["passt"]
    if "passt" in run_features:
        dataset = WindowedAudioDataset(
            audios,
            window_length=window_length,
            sr=32_000,
            mono=True,
            sample_ids=sample_ids,
        )
        loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=True)
        out_features = {}
        out_logits = {}
        for wav, filename in tqdm(loader, desc="PaSST"):
            wav = wav.squeeze(1).float().to(device)

            if (wav.size(-1) >= 320000):
                wav = wav[..., :320000]
            else:
                wav = torch.nn.functional.pad(wav, (0, 320000 - wav.size(-1)))

            features = models.passt_model(wav).cpu()
            # logits is 527 dim; features is 768
            logits = features[:, :527]
            features = features[:, 527:]
            for i, f_name in enumerate(filename):
                out_features[f_name] = features[i]
                out_logits[f_name] = logits[i]
        log.info(f'Saving {len(out_features)} features to {passt_feature_path}')
        _save_cache(out_features, passt_feature_path)
        log.info(f'Saving {len(out_logits)} features to {passt_logits_path}')
        _save_cache(out_logits, passt_logits_path)
        del out_features, out_logits

    # OpenL3, CLAP, and LPAPS share the same 48 kHz mono input windows.
    if run_features & {"openl3", "clap", "lpaps"}:
        dataset_48k = WindowedAudioDataset(
            audios,
            window_length=window_length,
            hop=hop,
            sr=48_000,
            mono=True,
            sample_ids=sample_ids,
        )
        loader_48k = DataLoader(
            dataset_48k,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=True,
        )
    
    # extract features with OpenL3
    openl3_features_path = feature_paths["openl3"][0]
    if "openl3" in run_features:
        out_dict = {}
        for wav, filename in tqdm(loader_48k, desc="OpenL3"):
            wav = _prepare_openl3_audio(wav).to(device)

            # Supplying the preloaded model is essential. When model=None,
            # torchopenl3 constructs and loads the network on every batch.
            emb, _ = torchopenl3.get_audio_embedding(
                wav,
                sr=48_000,
                model=models.openl3_model,
                hop_size=0.5,
                verbose=False,
            )
            # Preserve every temporal OpenL3 frame: (batch, frames, 512).
            # Distribution metrics flatten these frames only when loading the
            # cache; they must not be averaged here.
            openl3_features = emb.detach().cpu()
            if openl3_features.ndim != 3 or openl3_features.shape[-1] != 512:
                raise RuntimeError(
                    "Unexpected OpenL3 output shape: "
                    f"{tuple(openl3_features.shape)}"
                )
            for i, f_name in enumerate(filename):
                out_dict[f_name] = openl3_features[i].clone()

        log.info(f'Saving {len(out_dict)} features to {openl3_features_path}')
        _save_cache(out_dict, openl3_features_path)
        del out_dict
    
    # extract features with CLAP
    clap_feature_path = feature_paths["clap"][0]
    if "clap" in run_features:
        out_dict = {}
        for wav, filename in tqdm(loader_48k, desc="L-CLAP"):
            wav = wav.squeeze(1).to(device)
            clap_features = models.laion_clap.get_audio_embedding_from_data(wav, use_tensor=True)
            for i, f_name in enumerate(filename):
                out_dict[f_name] = clap_features[i]
        log.info(f'Saving {len(out_dict)} features to {clap_feature_path}')
        _save_cache(out_dict, clap_feature_path)
        del out_dict

    # extract lpaps embeddings with CLAP
    # LPAPS implementation based on https://github.com/HilaManor/AudioEditingCode
    lpaps_feature_path = feature_paths["lpaps"][0]
    # for wav, filename in tqdm(loader, desc="LPAPS-L-CLAP"):
    #     wav = wav.to(device)
    #     aud_dict = data.get_audio_features({}, wav.flatten(), 480000, data_truncating='rand_trunc',\
    #                                         data_filling='repeatpad', audio_cfg=models.laion_clap.model_cfg['audio_cfg'],\
    #                                         require_grad=wav.requires_grad)
    #     x = aud_dict["waveform"].to(device=device, non_blocking=True)
    #     x = aud_model.spectrogram_extractor(x.unsqueeze(0))
    #     x = aud_model.logmel_extractor(x)
    #     x = x.transpose(1, 3)
    #     x = aud_model.bn0(x)
    #     x = x.transpose(1, 3)
    #     x = aud_model.reshape_wav2img(x)

    #     x = aud_model.patch_embed(x)
    #     x = aud_model.pos_drop(x)

    #     features = {}
    #     for i, layer in enumerate(aud_model.layers):
    #         x, attn = layer(x)
    #         features[f'layer_{i}'] = x
    
    #     for i, f_name in enumerate(filename):
    #         feat_dict = {}
    #         for k, v in features.items():
    #             feat_dict[k] = v[i]
    #         out_dict[f_name] = feat_dict
    
    if "lpaps" in run_features:
        out_dict = {}
        aud_model = models.laion_clap.model.audio_branch
        for wav_batch, filename_batch in tqdm(loader_48k, desc="LPAPS-L-CLAP"):
            # process each sample in the batch individually
            wav_batch = wav_batch.to(device)
            for b_idx in range(wav_batch.size(0)):
                single_wav = wav_batch[b_idx].flatten()  # 1D tensor for get_audio_features
                single_name = filename_batch[b_idx]
                aud_dict = data.get_audio_features(
                    {}, single_wav, 480000,
                    data_truncating='rand_trunc',
                    data_filling='repeatpad',
                    audio_cfg=models.laion_clap.model_cfg['audio_cfg'],
                    require_grad=False
                )
                x = aud_dict["waveform"].to(device=device, non_blocking=True)
                x = aud_model.spectrogram_extractor(x.unsqueeze(0))
                x = aud_model.logmel_extractor(x)
                x = x.transpose(1, 3)
                x = aud_model.bn0(x)
                x = x.transpose(1, 3)
                x = aud_model.reshape_wav2img(x)
                x = aud_model.patch_embed(x)
                x = aud_model.pos_drop(x)

                # forward through transformer layers (x batch dim == 1)
                features = {}
                xi = x
                for i, layer in enumerate(aud_model.layers):
                    xi, attn = layer(xi)
                    features[f'layer_{i}'] = xi  # shape (1, ...)

                feat_dict = {}
                for k, v in features.items():
                    feat_dict[k] = v[0].detach().cpu()
                out_dict[single_name] = feat_dict

        log.info(f'Saving {len(out_dict)} features to {lpaps_feature_path}')
        _save_cache(out_dict, lpaps_feature_path)
        del out_dict
    
    # ==================== MERT (24kHz) ====================
    # Per-layer feature dicts (layer_0 … layer_11) + aggregated
    MERT_LAYER = 12

    mert_agg_path = feature_paths["mert"][0]
    if "mert" in run_features:
        mert_sr = models.mert_processor.sampling_rate  # 24000
        out_mert_agg = {}
        dataset_mert = WindowedAudioDataset(
            audios,
            window_length=window_length,
            hop=hop,
            sr=mert_sr,
            mono=True,
            sample_ids=sample_ids,
        )
        loader_mert = DataLoader(dataset_mert, batch_size=batch_size, num_workers=num_workers, pin_memory=True)

        for wav, filename in tqdm(loader_mert, desc="MERT"):
            wav = wav.squeeze(1).float()  # (B, T)

            # processor expects numpy or list-of-numpy
            inputs = models.mert_processor(
                wav.numpy(),
                sampling_rate=mert_sr,
                return_tensors="pt",
                padding=True,
            )
            input_values = inputs["input_values"].to(device)

            outputs = models.mert_model(input_values, output_hidden_states=True)
            layer_output = outputs.hidden_states[MERT_LAYER]  # (B, T', 768)
            for i, f_name in enumerate(filename):
                emb = layer_output[i].mean(dim=0).detach().cpu()  # (768,)
                out_mert_agg[f_name] = emb

        log.info(f'Saving {len(out_mert_agg)} MERT aggregated features to {mert_agg_path}')
        _save_cache(out_mert_agg, mert_agg_path)
        del out_mert_agg

    # mert_layers_path = output_path / 'lpaps_mert_features.pth'
    # log.info(f'Saving {len(out_mert_layers)} MERT per-layer features to {mert_layers_path}')
    # torch.save(out_mert_layers, mert_layers_path)
    # del out_mert_agg, out_mert_layers

    # # ==================== MERT Whole-Song Embedding (for paired MSE) ====================

    # dataset_mert_whole = WholeSongAudioDataset(audios, sr=mert_sr, mono=True)
    # loader_mert_whole = DataLoader(dataset_mert_whole, batch_size=1, num_workers=num_workers, pin_memory=True)

    # MERT_LAYER = 12  # 只用第12层 (0-indexed: layer 0 = embedding, layer 1-12 = transformer layers)

    # out_mert_wholesong = {}
    # for wav, filename in tqdm(loader_mert_whole, desc="MERT-WholeSong"):
    #     wav_np = wav.numpy()

    #     inputs = models.mert_processor(
    #         wav_np,
    #         sampling_rate=mert_sr,
    #         return_tensors="pt",
    #         padding=True,
    #     )
    #     input_values = inputs["input_values"].to(device)

    #     with torch.no_grad():
    #         outputs = models.mert_model(input_values, output_hidden_states=True)

    #     # hidden_states[12]: (1, T', 768) — 第12层，时间维度取中位数 → (768,)
    #     emb = outputs.hidden_states[MERT_LAYER][0].detach().cpu()
    #     out_mert_wholesong[filename[0]] = emb

    # mert_wholesong_path = output_path / 'mert_wholesong_features.pth'
    # log.info(f'Saving {len(out_mert_wholesong)} MERT whole-song embeddings to {mert_wholesong_path}')
    # torch.save(out_mert_wholesong, mert_wholesong_path)
    # del out_mert_wholesong
