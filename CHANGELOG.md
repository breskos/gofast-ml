# Change Log
All notable changes to this project will be documented in this file.

## [0.1.0] Unreleased

The first version, in development, on the way to the feature set of gopher-learn v0.21.1 ([status](docs/implementation-status.md)).

### Added
- **The C99 library:** models, encoders, parsers, persistence and online learning with a hosted and an embedded build profile, without dependencies, allocation or threads.
- **Reproducible random streams, `gofast/random.h`:** PCG-DXSM with uniform, bounded and normal numbers and shuffles, the same on every platform. Initialization, epoch order, dropout, sampling, folds, k-means, half-space trees and permutation importance use it.
- **Online trees:** Hoeffding trees with linear or Naive Bayes leaves and adaptive random forests with background trees, bounded memory, copies and files that keep the whole state.
- **Automatic model choice, `gofast/auto_fit.h`:** `gf_auto_fit` compares linear models, boosted trees and networks of several sizes, votes and stacks on the same folds and trains the winner on all rows. Preprocessing is fitted inside each fold, successive halving saves time on large tables, a rare class adds candidates with balanced weights, and probabilities are calibrated on out-of-fold predictions. All memory is one block of the caller.
- **Tuning, intervals, lags, explanations and files for chosen models:** settings around the winner are tried and adopted only if clearly better, values get an interval from out-of-fold errors, `linear-lags` and `trees-lags` use earlier values, `gf_auto_explain` gives Shapley values and `gf_auto_model_write` saves a model in [one file](docs/auto-model.md).
- **Models on raw records, `gofast/records.h`:** `gf_records_fit` detects the kind of every column, leaves out IDs, compares encodings, orders folds by a date column and builds lags per series. The model takes raw records, explains itself, measures the importance of its columns and saves its whole preprocessing.
- **The [`gofast` command](docs/cli.md):** `auto`, `train`, `evaluate`, `predict`, `explain`, `doctor`, `export`, `import`, `serve`, `stream`, `datasets` and `try`, with HTML reports.
- **ONNX import, `gf_onnx_read`:** [tabular models](docs/onnx-import.md) of other tools, with their scaling folded in; other graphs are refused with a reason. `gf_onnx_auto_write` exports chosen models.
- **Training doctor and repeated training, `gofast/doctor.h`.**
- **`make bench` and `make embedded-size`.**
- **Epoch training for networks with batch normalization:** `gf_batch_network_fit` with schedules, weights, custom losses, validation, early stopping and hooks.
- **Files for anomaly detectors:** a detector read back scores and learns like the saved one.
- **Reference data in [tests/fixtures](tests/fixtures/README.md):** expected results as plain data, compared by the C tests.

### Changed
- **Faster training:** boosted trees compute one of two children from its parent when they get `histograms`, about four times faster on 10000 rows with 20 features; networks train about twice as fast with Adam.
- **`gf_tree_node` is smaller:** flags are bytes, category positions 32 bits.
- **The online service takes networks or online forests,** keeps any number of versions for a rollback, scales inputs and targets, refuses inputs outside a range, tries other classes with a set probability, scores anomalies, calls hooks and counts what happened. `gf_service_init` takes its parts in one structure, and feedback is a class or a value. Saved event states are version 2.
- **Online trees replace the trees with fixed edges;** `gf_hoeffding_config` has defaults for everything but the shape.
- **Dropout takes a `gf_random`** instead of a `uint64_t` state and draws layer by layer for the whole batch, without extra memory.
- **The library is built without fused multiply-add,** so results do not depend on the CPU.
- **The build files discover sources and tests;** helper programs are written in C.

### Fixed
- **Boosted trees** round gradients to float32 and can split a node that holds one value besides missing ones.
- **`gf_random_split`** always leaves a row on each side instead of failing.
- **The cross-validated log loss** limits probabilities at 1e-15.

### Removed
- **Interchange with gopher-learn:** the optimizer files for it are gone, and model files are a format of gofast-ml (`gf_raw_model_json_*`).

### Tests
- Line coverage is 70.60 % (from 17.51 %): 19 configurations of boosted trees, 13 training runs of networks, classic models, calibration, metrics, losses, searches, anomaly detection, online trees, the service, automatic choice, ONNX files and damaged input. `make check-cli` runs the command end to end.
