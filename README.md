# gofast-ml

Portable machine learning in C for embedded and edge devices. The project aims
to bring the functionality of [gopher-learn](https://github.com/breskos/gopher-learn)
to C without third-party runtime dependencies. It is at an early stage; the
available features and remaining work are described below.

The [implementation status](docs/implementation-status.md) separates
available APIs, missing Go features and measured quality gates. The
[roadmap](ROADMAP.md) maps them to reference versions.
See [CONTRIBUTING.md](CONTRIBUTING.md) for development and PR checks and
[SECURITY.md](SECURITY.md) for private vulnerability reporting.
Changes are tracked in [CHANGELOG.md](CHANGELOG.md); community expectations
are in [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## Available now

- Load and validate gopher-learn v0.21.1 `Network32` models in `GLN1` format;
  export dense networks, including layer normalization, to the same format.
- Dense layers, sigmoid, tanh, ReLU, linear, softmax, and layer normalization.
- Dependency-free ONNX IR 8 / opset 17 export for dense float32 inference
  graphs, including layer normalization, folded batch normalization, linear
  and logistic regression, plus numeric GBDT ensembles with raw scores or
  classification probabilities and label indices.
  Import, labels, categorical GBDT splits and full model export
  remain open; the exporter has not yet been checked with an ONNX runtime.
- Dense float64 networks with allocation-free mini-batch SGD, momentum and
  Adam, gradient clipping and weight decay for squared error and softmax
  cross-entropy, plus hidden-layer normalization, inverted dropout and seeded
  Glorot and He initialization.
- Standalone batch normalization and batch renormalization forward/backward,
  running-statistic updates and inference folding. A separate dense-network
  training path supports batch normalization and renormalization with custom
  batch losses, hidden-layer dropout, SGD, momentum and Adam; native optimizer checkpoints
  are supported, while random state must be saved separately.
- Dense-network input and parameter vector-Jacobian products, plus custom
  per-sample or batch loss gradients. Squared, absolute, Huber, quantile,
  Gaussian and squared-point interval losses include training callbacks and
  epoch training. Dense networks and quantile GBDT models can produce
  intervals; point and bound tree models can be trained together.
- Epoch training with deterministic shuffling, sample weights, step/cosine
  learning rates, validation-based early stopping, callbacks and cancellation.
- Linear and ridge regression training with optional sample weights;
  multinomial logistic training with L-BFGS and logistic inference;
  standard and min-max scaling; confusion-matrix, score, reliability and streaming regression metrics.
- K-means clustering with k-means++ initialization, prediction and silhouette.
- PCA fitting, optional standardization and whitening, projection and inverse.
- Binary and multiclass Platt/isotonic calibration and binary threshold selection.
- Gradient-boosted tree inference and regression/classification training with
  numeric, categorical and missing-value splits, sampling, and monotone
  constraints, quantile loss and validation early stopping. The complete
  training options are not yet implemented.
- Weighted voting and out-of-fold stacking of regression or classification
  predictors, with caller-owned models and callbacks.
- Classification balance and robust regression target profiling.
- Candidate selection by accuracy, balance, size or speed with hard limits
  Pareto marking and callback-driven successive halving; full automatic
  model training remains open.
- Generic grid and sampled candidate selection with callback-driven
  cross-validation, plus fold-local linear and logistic L2 search.
- Callback-driven permutation feature importance for arbitrary predictors.
- Positional raw-record preprocessing for numeric and ASCII text encoders,
  optional scaling, and dense network, GLN1, linear, logistic, boosted-tree,
  Hoeffding-tree and forest inference, plus selected-record encoding,
  numeric-only scaler fitting, reference-style feature ordering, and raw-record
  linear, logistic, dense-network and boosted-tree training. Name-keyed records can be
  bound to the positional pipeline without allocating.
- Formatted decimals with configurable or detected separators, currency/unit
  suffixes and selected unit-family conversions; duration parsing for clock, ISO, unit and
  selected English/German forms. A limited schema detector and median-based
  imputation helper connect these formats to the pipeline. Numeric vector
  and marked coordinate columns can also be detected, parsed and imputed per
  component; coordinates include unit-sphere features. Built-in English and
  German ordinal scales can be detected and encoded. IPv4/IPv6 values can
  provide address-family, private-address and optional network features. Email
  addresses with ASCII domains expose provider, domain and suffix features;
  a subset of HTTP(S) URLs exposes host, suffix, path and scheme features.
  Phone and postal-code parts can be encoded with supplied dictionaries;
  name hints improve subset schema detection on selected training rows;
  table-level median fitting and configured schemas can build a positional
  pipeline with missing indicators. UTF-8 text encoders can be selected and
  fitted on training rows, and structured-part dictionaries can be fitted and
  attached to schemas using caller-owned storage. Numeric targets and sorted
  class labels can be extracted from selected records, including one-hot targets
  for dense classification training. Regression targets can be scaled from
  selected training rows and converted back to original units at prediction.
- A borrowed raw-record model descriptor unifies dense, batch-normalized,
  linear, logistic, boosted-tree and Hoeffding tree/forest prediction with optional calibration,
  thresholds and regression target scaling. The limited
  [native raw-linear checkpoint](docs/raw-linear-state.md) preserves scalar
  numeric pipelines. A [native raw-logistic checkpoint](docs/raw-logistic-state.md)
  covers scalar numeric classifiers; full-model Go JSON and other pipeline
  types remain open. [Limited Go model JSON interchange](docs/raw-go-model-json.md)
  reads and writes numeric linear and logistic models, including formatted
  numeric, vector and coordinate fields.
  Selected raw records can be evaluated directly with regression metrics or
  a caller-owned classification confusion matrix, using either separate
  target arrays or a target column in each record. Class scores and targets
  can also be collected for log-loss, Brier score and AUC.
- Numeric-calendar parsing and calendar/time features for selected explicit
  layouts, numeric timezone offsets, Unix timestamps and detection of the
  supported subset; other layouts and full automatic detection remain open.
- Time-series lag, difference and rolling statistics from sorted numeric times,
  with entity separation, missing-value handling, bounded entity history and
  callback-driven recursive regression and class-code forecasts.
- Fixed-memory streaming Half-Space Trees for anomaly scoring.
- Fixed-memory Hoeffding classification and regression trees with fixed
  per-feature quantile bin edges, mean leaves and Naive Bayes or adaptive classification
  leaves, plus quantile histogram and split primitives. Regression model leaves
  and dynamic edges remain open. An online-bagging forest has
  ADWIN warnings, background trees and drift replacement; split features can
  be subsampled deterministically. Reference parity, persistence and
  compatibility validation remain open.
- Page-Hinkley and fixed-capacity ADWIN change detection for streams.
- Bounded prequential classification and regression metrics.
- Caller-owned window and reservoir storage for numeric samples, plus bounded
  pending predictions, delayed feedback/corrections and replay-based shadow updates.
  Feedback can be routed to a bounded rolling holdout instead of replay.
  A callback-scored dense-network guardrail can publish or reset a shadow,
  with built-in holdout accuracy and regression scorers;
  fixed-capacity caller-managed version history supports rollback. Callers
  synchronize access. Regression feedback can use a bounded robust outlier
  filter with warmup and drift reset. A detector-independent drift response
  retains recent replay samples and temporarily boosts the learning rate.
- A caller-owned dense-network online service coordinates predictions,
  delayed feedback, replay/holdout, optional prequential metrics and drift
  detectors, guardrails and one-version rollback. It requires external
  synchronization and is not yet a full Go service replacement. See
  [examples/online_service.c](examples/online_service.c) for a bounded
  regression setup.
- Native, caller-buffer event-state checkpoints preserve pending predictions,
  replay, holdout and feedback statistics across restarts. The binary format
  is documented in [docs/event-state.md](docs/event-state.md); it is distinct
  from gopher-learn service-state JSON and excludes model and optimizer state.
- Dense-network optimizer checkpoints can also be imported from and exported to
  gopher-learn's versioned JSON for SGD, momentum and representable Adam
  states. Batch-normalized optimizer states and unequal per-slice Adam steps
  are not supported; interoperability still requires reference validation.
- Basic regression and classification test-then-train steps with bounded memory,
  metrics, drift detection and forgetting (Page-Hinkley or ADWIN), with optional
  event callbacks and a reporting cooldown.
- Seeded regression and stratified classification retraining from retained
  online samples.
- Allocation-free CSV record and numeric dataset reading from a memory buffer,
  with an optional header, a target column and ignored columns. Regression
  targets are numeric; classification labels are collected in encounter order.
  Header-based target and ignored-column selection is supported.
- Single-line LIBSVM parsing, memory-backed LIBSVM dataset loading and
  C-locale numeric conversion.
- Versioned JSON scaler, dense-network, k-means, PCA, linear and logistic model
  and GBDT read/write for C numeric locale;
  a batch-network reader/writer preserves batch normalization and dropout, and
  an inference-only reader can instead fold normalization and discard dropout.
- Native versioned JSON checkpoints for C optimizer settings, step count and
  momentum or Adam state; these do not use gopher-learn’s optimizer format.
- Seeded, allocation-free stratified train/test and k-fold assignments, plus
  expanding time folds with a numeric-time gap.
- Float-category fitting and one-hot encoding, plus Spearman-based reduction of
  constant and redundant numeric dimensions, with caller-owned storage.
- Unicode 17 UTF-8 normalization and signed hashing, with generated static
  tables and no additional runtime library.
- ASCII and Unicode TF-IDF fitting and encoding with caller-provided vocabulary storage.
- ASCII and Unicode whole-value and token dictionary fitting and encoding.
- ASCII and Unicode character n-gram fitting and multi-hot encoding.
- Unicode-aware multi-word tag encoding with automatic separator selection.
- Unicode-aware text encoder selection, including tag-list detection.
- Prediction and classification without allocation; the caller owns the model
  bytes, output and scratch memory. The model can be shared between threads.
- ISO C99; no third-party library. The hosted build links the platform math
  library (`libm`); targets need compatible floating-point math functions.

`GLN1` describes a network and optional labels, not a complete raw-record
preprocessing pipeline. The binary model must remain alive and unchanged after
opening it. Floats must be IEEE 754 binary32; the GLN1 file is little-endian.
Inference uses double-precision math for some operations to match the reference,
which may be slow on microcontrollers without double-precision hardware.

The existing tests cover only part of the current library. Measured line
coverage is 40.60%, below the 99% goal; see the
[implementation status](docs/implementation-status.md).

## Build and test

```sh
make
make HOSTED=0                 # embedded core; output in build/embedded
make test
make sanitize                 # compiler with AddressSanitizer and UBSan
make coverage                 # Clang, llvm-cov and llvm-profdata
```

Or use CMake: `cmake -S . -B build && cmake --build build && ctest --test-dir build`.
Set `-DGOFAST_HOSTED=OFF` to exclude numeric parsing, JSON persistence and the
raw-record pipeline. Use a separate build directory per profile. The embedded
core still requires the standard C memory routines and floating-point math;
its portability to a specific microcontroller has not yet been verified.
Include `gofast/gofast.h` and link `libgofast` and, on platforms that need it, `libm`.

```c
#include <gofast/gofast.h>

/* model_data and model_size come from the application; all arrays below must
   be sized for the particular model. */
gf_network32 net;
float input[2] = {0.7f, -1.2f}, output[2], scratch[6];
if (gf_network32_open(&net, model_data, model_size) == GF_OK &&
    net.inputs == 2 && net.outputs == 2 && net.scratch_floats <= 6) {
    gf_status status = gf_network32_predict(&net, input, 2, output, 2, scratch, 6);
    /* Check status before using output. */
    (void)status;
}
```

The scratch size is measured in floats. See the header for ownership and
aliasing requirements. `tests/fixtures/network.gln` was produced with gopher-learn
v0.21.1 and is used to check interoperability against its output.

## Streaming tree example

The caller chooses the maximum tree size and owns its memory. This example
uses one precomputed split candidate; use `gf_hoeffding_quantile_matrix` to
choose candidates from warm-up data. In production, check each returned status.
Compatibility with gopher-learn is tested for the modules listed as verified in
the [implementation status](docs/implementation-status.md), and not for others.

```c
#include <gofast/hoeffding.h>

gf_hoeffding_tree_config cfg = {0};
cfg.task = GF_HOEFFDING_CLASSIFICATION;
cfg.features = 1; cfg.classes = 2; cfg.edges_per_feature = 1;
cfg.max_nodes = 7; cfg.max_depth = 3; cfg.grace = 50;
cfg.delta = 1e-7; cfg.tie = 0.05; cfg.min_branch = 0.01;
cfg.leaf_mode = GF_HOEFFDING_ADAPTIVE;

gf_hoeffding_node nodes[7];
double edges[] = {0.5}, counts[28], totals[14], scratch[4];
gf_hoeffding_tree tree;
gf_status status = gf_hoeffding_tree_init(&tree, &cfg, nodes, 7, edges, 1,
                                           counts, 28, totals, 14);
if (status == GF_OK) {
    double x[] = {0.7}, probabilities[2];
    status = gf_hoeffding_tree_learn(&tree, x, 1, 1, 0, 1, scratch, 4);
    if (status == GF_OK)
        status = gf_hoeffding_tree_predict(&tree, x, 1, probabilities, 2);
}
```

Use `gf_hoeffding_tree_requirements` to size these arrays for other models.

## Roadmap

Feature parity with gopher-learn still requires comprehensive reference tests,
more training and model options, complete Go model persistence, ONNX import
and service integration. The [roadmap](ROADMAP.md) tracks reference releases;
the [implementation status](docs/implementation-status.md) lists concrete gaps
and gates. Speed, memory use and accuracy must be measured on target devices.

## License

Apache-2.0. The generated Unicode data carries the Go project's BSD-style
license; see [LICENSE](LICENSE), [NOTICE](NOTICE), and
[licenses/go.txt](licenses/go.txt).
