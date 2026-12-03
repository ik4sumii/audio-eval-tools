# Audio Eval

Objective evaluation for audio generation and reconstruction: per-file signal
metrics and distribution distances in pretrained audio embedding spaces.

The repository is two independent evaluation packages, each with its own Python
environment:

| Package | What it measures |
|---|---|
| `signal_evals` | Per-file reconstruction error between a prediction and its reference |
| `distribution_evals` | Distance between the reference and prediction *distributions* in pretrained embedding spaces |

## Metrics

### `signal_evals`

Computed per file pair and averaged. Metric keys carry the sample rate used,
e.g. `mel-44.1k`.

- Mel-spectrogram loss
- Multi-scale STFT loss
- Waveform L1 loss
- [SI-SDR](https://arxiv.org/abs/1811.02508) and source-to-distortion ratio
- [ViSQOL v3](https://arxiv.org/abs/2004.09584) MOS-LQO, audio mode — optional,
  see [`signal_evals/VISQOL_SETUP.md`](signal_evals/VISQOL_SETUP.md)

[BSSEval v4](https://github.com/sigsep/sigsep-mus-eval) (SDR / ISR / SIR / SAR)
is in the same package but has its own entry point, `bsseval.py`, because it
scores all stems of a track jointly — see
[BSSEval v4](#bsseval-v4-source-separation) below.

### `distribution_evals`

Four metric families across five embeddings, so twenty metrics in total:

| Family | |
|---|---|
| FD | Fréchet Distance |
| MMD | Maximum Mean Discrepancy ([image](https://arxiv.org/pdf/2401.09603), [music](https://arxiv.org/abs/2503.16669), [audio](https://arxiv.org/abs/2502.15602)) |
| KAD | [Kernel Audio Distance](https://github.com/YoonjinXD/kadtk) |
| LPAPS | [Learned Perceptual Audio Patch Similarity](https://arxiv.org/abs/2402.10009) |

| Embedding | Rate | Source |
|---|---|---|
| VGGish | 16 kHz | [torchvggish](https://github.com/harritaylor/torchvggish) |
| PaSST | 32 kHz | [PaSST](https://github.com/kkoutini/PaSST) |
| OpenL3 | 48 kHz | [torchopenl3](https://github.com/torchopenl3/torchopenl3) |
| LAION-CLAP | 48 kHz | [CLAP](https://github.com/LAION-AI/CLAP) |
| MERT | 24 kHz | [MERT-v1-95M](https://huggingface.co/m-a-p/MERT-v1-95M) |

## Installation

Requires Python 3.10+, [`uv`](https://docs.astral.sh/uv/getting-started/installation/),
and a CUDA GPU for embedding extraction.

`ffmpeg` is also needed on the system path for BSSEval v4 — `museval` imports
`stempeg`, which refuses to load without it (`apt install ffmpeg`, or
`conda install -c conda-forge ffmpeg`). Nothing else in the repository needs it.

```bash
git clone <repository-url>
cd audio-eval
bash setup.sh
```

`setup.sh` runs `uv sync` in each package. The two environments have
incompatible dependency trees and are deliberately kept separate — there is no
shared root environment. Run `uv sync --locked` instead if you need the
committed lockfiles to be treated as authoritative.

Each package is used from its own directory, either through `uv run` or by
activating its environment:

```bash
cd distribution_evals
uv run python distribution_eval.py --help
# or
source .venv/bin/activate
```

### Assets not installed by `uv sync`

- **LAION-CLAP checkpoint** — required for the `clap` and `lpaps` features.
  Download [`music_audioset_epoch_15_esc_90.14.pt`](https://huggingface.co/lukewys/laion_clap/blob/main/music_audioset_epoch_15_esc_90.14.pt)
  and pass it as `--clap_model_path`.
- **VGGish, PaSST, OpenL3, MERT weights** — downloaded automatically on first use
  into `~/.cache/torch` and `~/.cache/huggingface`. The first run therefore needs
  network access; afterwards the caches can be reused offline.
- **ViSQOL** — optional and off by default. It is not vendored here: you clone
  and build it yourself with Bazel, see
  [`signal_evals/VISQOL_SETUP.md`](signal_evals/VISQOL_SETUP.md).

## Usage

Both packages take a directory of reference audio and a directory of predictions,
paired by filename.

### `signal_evals`

```bash
cd signal_evals
uv run python signal_eval.py \
    --gt_audio  /path/to/reference \
    --pred_audio /path/to/predictions \
    --save_path /path/to/output
```

Results are written to `<save_path>/signal_metrics_<sr>.csv`, one row per file
plus an `average` row.

By default each pair is compared at the **reference file's own sample rate**, and
the prediction is resampled to match. Pass `--target_sr 44100` to force every pair
to a fixed rate instead. The rate ends up in both the metric keys and the output
filename, so runs at different rates do not overwrite each other.

Other options: `--n_proc` for parallel workers, `--enable_visqol` plus
`--visqol_build_dir` for ViSQOL. Or edit the variables at the top of
`run_eval.sh`.

#### BSSEval v4 (source separation)

BSSEval v4 reports SDR, ISR, SIR and SAR. Unlike every other signal metric it is
not computed per file pair: interference (SIR) is defined as leakage from the
*other* sources, so all stems of a track are decomposed jointly. It therefore
takes one directory **per stem** under a common root, rather than a single
prediction directory:

```bash
cd signal_evals
uv run python bsseval.py \
    --stems vocals drums bass other \
    --gt_root   /path/to/reference \
    --pred_root /path/to/predictions \
    --n_proc 8
```

with reference stems at `<gt_root>/<stem>/<track>.wav` and predictions at
`<pred_root>/<stem>/<track>.wav`. At least two stems are required, and every
stem directory must hold the same set of filenames.

Predictions are scored at their native sample rate and channel count;
references are resampled and channel-matched per track. Metrics are the median
over 1-second windows, the SiSEC convention.

Results are written **next to the predictions**, as
`<pred_root>/<stem>/bsseval_metrics_<sr>.csv` plus a
`bsseval_metrics_config.json` recording the settings. BSSEval is slow, so an
interrupted run resumes from those CSVs; the config is what makes that safe, as
a checkpoint written with different stems or a different sample rate is
rejected rather than extended.

A track whose reference for some stem is digitally silent has no valid
decomposition for that source. Such stems are excluded from the joint
evaluation and reported as `nan` instead of a misleading number.

### `distribution_evals`

```bash
cd distribution_evals
uv run python distribution_eval.py \
    --gt_audio   /path/to/reference \
    --gt_cache   /path/to/reference_cache \
    --pred_audio /path/to/predictions \
    --pred_cache /path/to/prediction_cache \
    --clap_model_path /path/to/music_audioset_epoch_15_esc_90.14.pt
```

Embeddings are extracted once into the cache directories and reused on later
runs; metrics land in `<pred_cache>/output_metrics.json`. If `--gt_cache` or
`--pred_cache` is omitted, a `cache/` subdirectory of the corresponding audio
directory is used.

Audio is cut into fixed windows before extraction, so inputs of different lengths
are handled without truncating to the shortest file:

| Option | |
|---|---|
| `--window_length` | window length in seconds (default `10.0`) |
| `--hop` | hop between windows in seconds (default: `--window_length`, i.e. no overlap) |

Selecting work:

| Option | |
|---|---|
| `--features` | which embeddings to extract: `all`, or any of `vggish passt openl3 clap lpaps mert` |
| `--metrics` | which metrics to compute: families `fd mmd kad lpaps`, or exact keys such as `FD-VGGish MMD-LAION-CLAP` |
| `--metrics_only` | recompute metrics from existing caches, extracting nothing |
| `--skip_metrics` | extract embeddings only |
| `--recompute_gt_features` / `--recompute_pred_features` | re-extract only the named embeddings |

`run_eval.sh` wraps the common case.

#### Metrics from existing caches

`embedding_metrics_eval.py` computes metrics when both cache directories are
already populated, and merges them into `<pred_cache>/output_metrics.json`
without disturbing unrelated keys:

```bash
uv run python embedding_metrics_eval.py \
    --gt_cache  /path/to/reference_cache \
    --pred_cache /path/to/prediction_cache \
    --metrics kad FD-LAION-CLAP
```

Requested keys that already exist are skipped unless `--overwrite` is passed.

### Keeping caches comparable

Reference and prediction embeddings are only comparable when they were extracted
with the same settings. OpenL3 in particular stores one row per internal frame,
so a cache built with a different `--window_length` or `--hop` has a different
number of rows per window. When that happens the affected embedding is skipped
with a warning rather than reported as a number, since flattening both sides
would produce a plausible-looking but meaningless distance. Re-extract both sides
with matching settings to restore the metric.

## Acknowledgements

This repository is built on the work of others, with thanks:

- [**av-benchmark**](https://github.com/hkchengrex/av-benchmark) by
  [Ho Kei Cheng](https://github.com/hkchengrex), the evaluation suite for
  [MMAudio](https://hkchengrex.com/MMAudio/). `distribution_evals` is derived
  from it: the windowed extraction pipeline, the embedding cache layout, and the
  distribution metric implementations all originate there.
- [**Chris Ick**](https://github.com/ChrisIck), whose code this work also builds
  on.
- The [evaluation script](https://github.com/descriptinc/descript-audio-codec/blob/main/scripts/evaluate.py)
  of [Descript Audio Codec](https://github.com/descriptinc/descript-audio-codec),
  from which `signal_evals` is derived.
- [**museval**](https://github.com/sigsep/sigsep-mus-eval) by the
  [SiSEC / sigsep](https://sigsep.github.io/) authors, which provides the
  BSSEval v4 implementation used by `bsseval.py`.

The pretrained encoders are the work of their respective authors; see the
embedding table above for links, and `src/vggish/LICENSE` and
`src/panns/LICENSE` for the licenses of the vendored model code.

## License

MIT, see [LICENSE](LICENSE).
