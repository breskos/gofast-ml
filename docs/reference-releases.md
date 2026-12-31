# Reference releases

What gofast-ml has of every gopher-learn release up to v0.21.1. See the
[implementation status](implementation-status.md) for a
feature matrix, local verification results and remaining release gates.

The reference is gopher-learn tag `v0.21.1`, commit
`82bc5d6c23f6228476cad06c4cf6319c8af3fa96`. This page follows the
reference's release history; features implemented ahead of their historical
milestone do not mark a whole milestone complete. Later reference versions
should be tracked separately. The C API does not need to copy Go's API, but
behavior, supported models and documented file formats need explicit tests.

Status: **no milestone is complete**. The project currently provides GLN1
float32 network inference and dense-network GLN1 export (part of 0.7), dense
float64 inference, initialization, SGD, momentum and Adam
(part of 0.4), elementary classification and
regression metrics and scalers (parts of 0.5), Page-Hinkley and fixed-capacity
ADWIN detection (parts of 0.6), linear and logistic training, k-means and PCA
(parts of 0.9), and binary calibration and threshold selection (parts of 0.14).
Classic models, calibration, boosted trees and dense-network training are now
checked against reference data; the streaming, raw-record, persistence and ONNX
code mostly is not. None of
these features imply complete package parity.

## Milestones

1. **0.4 foundation** — dense float64 networks, activations, initialization,
   gradients and mini-batch SGD; data sets and split; evaluation; encoders;
   training engine; online learner; validated versioned JSON persistence.
   Port numerical-gradient and functional tests. Go 0.4 was a rewrite, so use
   it as the historical starting point rather than the obsolete 0.3 API.
2. **0.5 tabular learning** — CSV and LIBSVM options, standard and min-max
   scaling, stratified split and folds, momentum and Adam, learning-rate
   schedules, early stopping, regression and score metrics, raw-record models
   and version-2 persistence. Memory-backed CSV and LIBSVM record parsers, stratified
   partition assignments, numeric CSV/LIBSVM dataset import with CSV header
   name resolution, basic scalers and metrics, scaler and dense-network
   JSON persistence (including batch norm/dropout or inference-only folding), weighted epoch training and
   a positional numeric/Unicode raw-record pipeline with selected-record
   encoding, training-only numeric scaler fitting, reference-style feature
   reordering, named records, sorted label and one-hot target extraction, and
   linear/logistic/dense/boosted-tree raw-record fitting and training-only
   regression target scaling exist. Text encoder
   selection and fitting can attach to schemas. A shared raw-model predictor
   supports dense, batch-normalized, linear, logistic, boosted trees and
   Hoeffding trees/forests; selected raw records can be scored with regression
   or classification metrics, with targets supplied separately or read from a
   record column; class-score collection feeds log-loss, Brier and AUC.
   Native checkpoints cover scalar numeric linear
   and logistic models, and Go-compatible version-2/3 model JSON interchange
   covers scalar numeric, formatted-numeric, vector and coordinate columns. Complete schema detection, full
   model persistence and Go-format compatibility remain open. Formatted decimals and configured unit-family
   conversion and subset-based format detection are supported; complete
   schema and unit detection remain open; subset schema inference can run on
   selected rows of a table. Numeric vectors and marked
   coordinates support subset detection and per-component median imputation.
   Ordinal scales, email, URL, IP, phone and postal parts have bounded
   parsing/encoding subsets with optional name hints; full Go compatibility
   remain open. Structured parts can be extracted and used to fit
   frequency-limited dictionaries with caller-owned storage.
3. **0.6 streams** — prequential evaluation, bounded window and reservoir
   memory, ADWIN and Page-Hinkley, drift reaction, hashing, TF-IDF and numeric
   categorical encoders. Bounded prequential metrics, numeric window/reservoir
   sample storage, regression/classification retraining, basic regression/classification test-then-train steps with
   Page-Hinkley or ADWIN forgetting, float-category encoding,
   ASCII and Unicode dictionaries, n-grams, TF-IDF, signed hashing, tag
   encoding and normalization are available;
   Page-Hinkley and fixed-capacity ADWIN are present;
   ADWIN allows at most eight buckets per level, so its interface is narrower
   than the Go version.
4. **0.7 embedded and robustness** — float32 network serialization and
   inference, dropout, layer normalization, initializers, clipping, non-finite
   protection, optional deterministic parallel training and malformed-input
   fuzzing. GLN1 inference and export, hidden-layer normalization, seeded
   initialization, dropout and clipping exist; cross-platform and device
   testing, training features and the remaining items are outstanding.
5. **0.8 selection and explanation** — grid and randomized search, fold-local
   preprocessing, metric selection and permutation feature importance. Generic
   grid construction, random sampling, callback-driven search and permutation
   importance exist. Linear and logistic L2 search train and standardize within
   each fold; other models still need caller-supplied training and scoring.
6. **0.9 classic models** — ridge and logistic training, k-means and PCA,
   inference, evaluation and persistence. Weighted regression, logistic L-BFGS,
   k-means, silhouette and PCA are implemented and match the reference data;
   k-means, PCA, linear and logistic JSON persistence also exists; other formats and full model
   integration are still outstanding.
7. **0.10 online service** — delayed feedback, corrections, bounded replay,
   drift, shadow model, guardrails, rollback, snapshots and concurrency.
   Bounded caller-ID pending/replay/holdout storage, expiry, corrections and replay
   updates exist. Dense shadow guardrails, caller-managed bounded version
   history and regression feedback outlier statistics are implemented. A
   native binary checkpoint preserves pending/replay/holdout state, but it is
   not Go service-state JSON. A dense online service coordinates feedback,
   replay, holdout, optional prequential metrics/drift and guarded publication;
   model snapshots, Go state interoperability, forest service support and
   concurrency remain open.
8. **0.11 trees** — histogram-based gradient boosting, regression and
   classification, prediction, importance, persistence and deterministic
   execution. Tree ensemble inference and model validation exist, including
   categorical and missing-value splits. The regression/classification histogram
   trainer supports category splits, sampling, monotone constraints, quantile
   loss and validation early stopping. It supports equal-width or fitted global
   quantile bins with optional precomputed byte storage; JSON import/export exists. Full training parity and interoperability validation
   remain open.
9. **0.12–0.14 interoperability and automatic selection** — ONNX export,
   CLI and HTTP service, automatic choice and fold-local comparison of models,
   raw data detection, calibration, thresholds and reference-version features.
   Dense-network, linear, logistic and numeric GBDT ONNX export are
   implemented, including GBDT classification probabilities; categorical tree export, ONNX import and full models remain
   open, and runtime interoperability is unverified.
   Platt and isotonic fitting and application support binary and multiclass
   scores; threshold selection is binary. Candidate selection and Pareto
   marking support the reference goals and limits; numeric voting/stacking
   ensembles and meta-model fitting exist, with callback-driven
   successive halving; integrated automatic cross-validation and
   persistence in full models remain open.
10. **0.15–0.15.1 trust and import** — TreeSHAP and other explanations,
    intervals, Half-Space Trees, custom network losses and gradients, and the
    documented ONNX import subset. Bounded TreeSHAP contributions, a
    fixed-memory Half-Space Tree detector
    and custom per-sample and batch network gradients exist but are not yet
    fully integrated or tested. Regression loss primitives and callbacks cover
    squared, absolute, Huber, quantile, Gaussian and squared-point intervals;
    epoch training supports these losses without dropout, and interval
    predictions support dense networks and quantile trees, including a
    three-model GBDT interval trainer. Full raw-model integration remains open. Preserve documented unsupported cases.
11. **0.20** — Hoeffding trees and adaptive random forests, categorical and
    missing-value tree splits, monotone constraints, time-series features,
    forecasts, reports, simulator, doctor and service-state persistence. Basic
    time-series features, bounded single-entity history and callback-driven
    recursive regression and class-code forecasts exist for numeric time values;
    numeric calendar/time parsing and feature encoding support selected
    explicit layouts and subset detection; full detection and full model
    integration remain open. Hoeffding
    quantile histograms, split decisions and fixed-edge mean-leaf trees are
    implemented with bounded storage, including adaptive classification
    leaves; regression model leaves, child-edge refinement,
    an online-bagging forest and ADWIN-driven background replacement are
    available, with deterministic per-node split-feature subsampling. Full
    parity and forest persistence remain open.
12. **0.21.0–0.21.1** — batch gradients, batch normalization and batch
    renormalization, per-sample parameter gradients, optimizer-state and
    persistence compatibility, and the 0.21.1 forest persistence fixes.
    Batch normalization and renormalization operations, a separate batch
    training path with SGD/momentum/Adam and dropout, and dense input/parameter
    vector-Jacobian products exist; batch network JSON and native optimizer
    checkpoints are supported. Dense SGD, momentum and equal-step Adam can
    additionally read and write Go optimizer JSON; batch-normalized and
    unequal-step Adam optimizer states, complete training-state persistence
    and validation against the reference remain open.

## Completion gates for every milestone

- Record supported behavior and omissions; do not claim parity by package name
  alone. Add fixtures generated by the pinned Go reference, including failures,
  edge cases and format versions. Compare numeric outputs with explicit
  tolerances and deterministic behavior where appropriate.
- Test ownership and lifetimes, invalid dimensions, integer overflow,
  non-finite data and truncated inputs. Keep at least 99% measured C library
  line coverage, with meaningful assertions and sanitizer tests. Line coverage
  is not a substitute for branch, fuzz, quality or interoperability tests.
- Keep the embedded core usable without heap allocation, threads, a filesystem
  or third-party libraries; make hosted functionality optional. Document the
  standard C and math runtime requirements of each build profile.
- Benchmark representative inference and training against the pinned Go
  version on the same hardware; measure latency, throughput, RAM and binary
  size on actual selected edge devices. No speed or portability claim should
  be made before measurement.
- Keep the README, build instructions, compatibility matrix and public headers
  current. Validate CI on hosted platforms and real embedded toolchains before
  a release.
