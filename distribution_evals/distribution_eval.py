import json
import logging
import os
from pathlib import Path

import torch
from colorlog import ColoredFormatter

from src.args import get_eval_parser
from src.evaluate import evaluate, METRIC_FAMILIES
from src.extract_online import extract_online

log = logging.getLogger()
device = 'cuda' if torch.cuda.is_available() else 'cpu'

LOGFORMAT = "[%(log_color)s%(levelname)-8s%(reset)s]: %(log_color)s%(message)s%(reset)s"
CACHE_FILES = (
    "vggish_features.pth",
    "passt_features_embed.pth",
    "passt_logits.pth",
    "openl3.pth",
    "clap_laion_audio.pth",
    "lpaps_clap_audio.pth",
    "mert_features.pth",
)
FEATURES = ("vggish", "passt", "openl3", "clap", "lpaps", "mert")


def setup_eval_logging(log_level: int = logging.INFO):
    logging.root.setLevel(log_level)
    formatter = ColoredFormatter(LOGFORMAT)
    stream = logging.StreamHandler()
    stream.setLevel(log_level)
    stream.setFormatter(formatter)
    log = logging.getLogger()
    log.setLevel(log_level)
    log.addHandler(stream)


setup_eval_logging()


@torch.inference_mode()
def main(args):
    gt_audio: Path = args.gt_audio
    gt_cache: Path = args.gt_cache
    pred_audio: Path = args.pred_audio
    pred_cache: Path = args.pred_cache
    window_length: float = args.window_length
    hop: float = args.hop
    num_workers: int = args.num_workers
    recompute_gt_cache: bool = args.recompute_gt_cache
    recompute_pred_cache: bool = args.recompute_pred_cache
    recompute_gt_features = args.recompute_gt_features
    recompute_pred_features = args.recompute_pred_features
    features = args.features
    clap_model_path: str = args.clap_model_path

    # apply default cache path
    if gt_cache is None:
        if gt_audio is None:
            raise ValueError('Must specify either --gt_audio or --gt_cache')
        gt_cache = gt_audio / 'cache'
        log.info(f'No gt cache specified, using default {gt_cache}')

    if pred_cache is None:
        if pred_audio is None:
            raise ValueError('Must specify either --pred_audio or --pred_cache')
        pred_cache = pred_audio / 'cache'
        log.info(f'No pred cache specified, using default {pred_cache}')

    gt_cache = gt_cache.expanduser()
    pred_cache = pred_cache.expanduser()

    log.info(f'GT cache path: {gt_cache}')
    log.info(f'Pred cache: {pred_cache}')
    log.info(f'Window length: {window_length}s, hop: {hop if hop is not None else window_length}s')
    log.info(f'Device: {device}')

    if args.metrics_only and (
        args.skip_metrics
        or recompute_gt_cache
        or recompute_pred_cache
        or recompute_gt_features
        or recompute_pred_features
    ):
        raise ValueError(
            '--metrics_only cannot be combined with cache recomputation or --skip_metrics'
        )

    # extract for GT if needed
    selective_recompute = bool(recompute_gt_features or recompute_pred_features)
    gt_needs_extraction = not args.metrics_only and (
        bool(recompute_gt_features)
        or recompute_gt_cache
        or (
            not selective_recompute
            and any(not (gt_cache / name).is_file() for name in CACHE_FILES)
        )
    )
    if gt_needs_extraction:
        log.info('Extracting GT cache...')
        if gt_audio is None:
            raise ValueError('Must specify --gt_audio to compute gt_cache')
        gt_audio = gt_audio.expanduser()
        log.info(f'GT audio path: {gt_audio}')
        extract_online(
            audio_path=gt_audio,
            output_path=gt_cache,
            clap_model_path=clap_model_path,
            device=device,
            window_length=window_length,
            hop=hop,
            batch_size=args.gt_batch_size,
            num_workers=num_workers,
            force_recompute=recompute_gt_cache or bool(recompute_gt_features),
            features=recompute_gt_features or features,
        )

    # extract for pred if needed
    pred_needs_extraction = not args.metrics_only and (
        bool(recompute_pred_features)
        or recompute_pred_cache
        or (
            not selective_recompute
            and any(not (pred_cache / name).is_file() for name in CACHE_FILES)
        )
    )
    if pred_needs_extraction:
        log.info('Extracting pred cache...')
        if pred_audio is None:
            raise ValueError('Must specify --pred_audio to compute pred_cache')
        pred_audio = pred_audio.expanduser()
        log.info(f'Pred audio path: {pred_audio}')
        extract_online(
            audio_path=pred_audio,
            output_path=pred_cache,
            device=device,
            window_length=window_length,
            hop=hop,
            batch_size=args.pred_batch_size,
            num_workers=num_workers,
            clap_model_path=clap_model_path,
            force_recompute=recompute_pred_cache or bool(recompute_pred_features),
            features=recompute_pred_features or features,
        )

    if args.skip_metrics:
        log.info('Feature extraction complete; metrics skipped by request.')
        return

    log.info('Starting distribution evaluation...')

    output_metrics = evaluate(
        gt_audio_cache=gt_cache,
        pred_audio_cache=pred_cache,
        selected_metrics=args.metrics,
        device=device,
    )

    processed_metrics = {}
    for k, v in output_metrics.items():
        if isinstance(v, torch.Tensor):
            if v.numel() == 1:
                item_to_log = v.item()
                item_to_save = v.item()
            else:
                item_to_log = v.tolist()
                item_to_save = v.tolist()
            processed_metrics[k] = item_to_save
        else:
            item_to_log = v
            processed_metrics[k] = v

        if isinstance(item_to_log, float):
            log.info(f'{k:<30}: {item_to_log:.10f}')
        elif isinstance(item_to_log, list):
            log.info(f'{k:<30}: {str(item_to_log)}')
        else:
            log.info(f'{k:<30}: {item_to_log}')

    # write processed metrics to file
    output_metrics_file = pred_cache / 'output_metrics.json'
    output_metrics_file.parent.mkdir(parents=True, exist_ok=True)
    temporary_metrics_file = output_metrics_file.with_name(
        f'.{output_metrics_file.name}.{os.getpid()}.tmp'
    )
    try:
        with temporary_metrics_file.open('w', encoding='utf-8') as f:
            json.dump(processed_metrics, f, indent=4)
        os.replace(temporary_metrics_file, output_metrics_file)
    finally:
        temporary_metrics_file.unlink(missing_ok=True)
    log.info(f'Output metrics written to {output_metrics_file}')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    parser = get_eval_parser()
    parser.add_argument(
        '--recompute_gt_features', '--recompute-gt-features',
        nargs='+', choices=('all', *FEATURES),
        help='recompute only the selected GT feature caches (choices: all vggish passt openl3 clap lpaps mert)',
    )
    parser.add_argument(
        '--recompute_pred_features', '--recompute-pred-features',
        nargs='+', choices=('all', *FEATURES),
        help='recompute only the selected prediction feature caches',
    )
    parser.add_argument(
        '--skip_metrics', '--skip-metrics', action='store_true',
        help='extract feature caches only, skip metric computation',
    )
    parser.add_argument(
        '--metrics_only', '--metrics-only', action='store_true',
        help='compute metrics from existing caches without re-extracting embeddings',
    )
    parser.add_argument(
        '--features', nargs='+', choices=('all', *FEATURES),
        default=None,
        help=(
            'embedding features to extract on first run (default: all). '
            'Choices: all vggish passt openl3 clap lpaps mert. '
            'Use --recompute_gt/pred_features to selectively re-extract on subsequent runs.'
        ),
    )
    parser.add_argument(
        '--metrics', nargs='+', default=None,
        help=(
            'metrics to compute (default: all). '
            'Accepts families (fd, mmd, kad, lpaps) or exact keys '
            '(e.g. FD-VGGish, MMD-LAION-CLAP). '
            f'Supported families: {", ".join(METRIC_FAMILIES)}'
        ),
    )
    args = parser.parse_args()
    main(args)
