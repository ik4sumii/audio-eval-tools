# ViSQOL Setup

ViSQOL (Virtual Speech Quality Objective Listener) is a full-reference audio
quality metric. `signal_eval.py` runs it in **audio mode**, which reports MOS-LQO
on a 1–5 scale.

It is **disabled by default** because it is a C++ library that has to be compiled
with Bazel. Every other signal metric (SI-SDR, N-SDR, Mel loss, STFT loss,
waveform L1) works without it.

## 1. Fetch the source

ViSQOL is not shipped with this repository; clone it into `signal_evals/visqol`,
which is the default `--visqol_build_dir` and is git-ignored:

```bash
cd signal_evals
git clone https://github.com/google/visqol.git
```

This code was developed against commit `38d0b01`. If a later ViSQOL changes its
Python binding, check out that revision instead:

```bash
cd visqol && git checkout 38d0b01
```

## 2. Build

Bazel is required; install it from https://bazel.build/install or via
[Bazelisk](https://github.com/bazelbuild/bazelisk). The version ViSQOL expects is
in `signal_evals/visqol/.bazelversion`.

```bash
cd signal_evals/visqol
bazel build -c opt //python:visqol_lib_py.so
```

## 3. Lay out the files `signal_eval.py` expects

`--visqol_build_dir` (default `visqol`) must contain:

```
visqol/
├── build/lib/visqol/
│   ├── visqol_lib_py.so          # from bazel-bin/python/
│   └── pb2/
│       ├── similarity_result_pb2.py
│       └── visqol_config_pb2.py
└── model/
    └── libsvm_nu_svr_model.txt   # ships with the ViSQOL source tree
```

Copy the build outputs into place:

```bash
cd signal_evals/visqol
mkdir -p build/lib/visqol/pb2
cp bazel-bin/python/visqol_lib_py.so build/lib/visqol/
touch build/lib/visqol/__init__.py build/lib/visqol/pb2/__init__.py
cp bazel-bin/*_pb2.py build/lib/visqol/pb2/
```

The generated `*_pb2.py` modules must come from the **same build** as the `.so`.
Importing them is what registers ViSQOL's message types in the protobuf
descriptor pool; mixing them with modules from another build fails at the first
measurement with `Cannot construct a protocol buffer message type
Visqol.SimilarityResultMsg`.

### protobuf version

Do not add a `protobuf` pin to `pyproject.toml`. `descript-audiotools` requires
`protobuf<3.20`, so the environment resolves to 3.19.x and an explicit
`protobuf>=3.20` makes the dependency set unsatisfiable. Generate the protos with
a `protoc` compatible with that runtime.

## 4. Verify

```bash
cd signal_evals
uv run python -c "
import sys; sys.path.insert(0, 'visqol/build/lib')
from visqol import visqol_lib_py
from visqol.pb2 import similarity_result_pb2, visqol_config_pb2
print('ViSQOL loaded')
"
```

## Usage

`--enable_visqol` is a flag, so it takes no value:

```bash
uv run python signal_eval.py \
    --gt_audio /path/to/gt \
    --pred_audio /path/to/pred \
    --save_path /path/to/output \
    --enable_visqol \
    --visqol_build_dir visqol
```

Or set `ENABLE_VISQOL=1` in `run_eval.sh`.

Notes:

- Audio mode is calibrated for **48 kHz mono**. `signal_eval.py` resamples each
  aligned pair to 48 kHz, downmixes to mono, and writes temporary files, because
  ViSQOL reads from disk. The reported sample-rate suffix still reflects the rate
  used for the other metrics.
- ViSQOL is **slow** on full-length music — expect minutes per track. Raise
  `--n_proc` to process files in parallel.
- A pair that ViSQOL cannot score is recorded as `nan` with the reason printed,
  so one bad file does not abort the run.
