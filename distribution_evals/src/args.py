from argparse import ArgumentParser
from pathlib import Path


def get_eval_parser() -> ArgumentParser:
    parser = ArgumentParser(
        description='Distribution-based audio evaluation: extract embeddings and compute FD/MMD/KAD/LPAPS.'
    )

    parser.add_argument(
        '--window_length', '--window-length', type=float, default=10.0,
        help='length of each audio window in seconds used for embedding extraction (default: 10.0)',
    )
    parser.add_argument(
        '--hop', type=float, default=None,
        help='hop size between windows in seconds (default: same as window_length, i.e. non-overlapping)',
    )
    parser.add_argument('--num_workers', type=int, default=4,
                        help='number of DataLoader worker processes (default: 4)')

    parser.add_argument(
        '--gt_batch_size', type=int, default=16,
        help='batch size for GT feature extraction (use 1 for variable-length files, default: 16)',
    )
    parser.add_argument(
        '--pred_batch_size', type=int, default=16,
        help='batch size for prediction feature extraction (default: 16)',
    )

    parser.add_argument('--gt_audio', type=Path,
                        help='directory containing ground-truth audio files')
    parser.add_argument('--gt_cache', type=Path,
                        help='directory to read/write GT embedding cache (default: <gt_audio>/cache)')
    parser.add_argument('--pred_audio', type=Path,
                        help='directory containing generated/predicted audio files')
    parser.add_argument('--pred_cache', type=Path,
                        help='directory to read/write prediction embedding cache (default: <pred_audio>/cache)')
    parser.add_argument('--clap_model_path', type=Path, required=False,
                        help='path to the LAION-CLAP checkpoint (.pt file); required when extracting CLAP/LPAPS features')

    parser.add_argument('--recompute_gt_cache', action='store_true',
                        help='force re-extraction of all GT embedding caches')
    parser.add_argument('--recompute_pred_cache', action='store_true',
                        help='force re-extraction of all prediction embedding caches')

    return parser
