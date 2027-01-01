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
- **Online forests on raw records:** `config.search.forest` trains an adaptive random forest in the order of the records, `gf_records_learn` predicts a record and then learns it, and its file keeps the whole state. `gofast train -learner forest` trains one, `serve -learn` lets it learn from feedback and `stream` uses it.
- **Online learner, `gofast/online_learner.h`:** a network with sample memory, drift detection, retraining and a file that continues a run to the last bit.
- **One [file](docs/model-files.md) for raw-record models of every kind,** `gf_raw_model_write`, and for pipelines alone.
- **More dates:** month names, two-digit years, year and month, AM and PM, one-digit hours, GMT and offsets without a colon.
- **Checks in ONNX Runtime and on an emulated Cortex-M4F,** `make onnx-models` and `make device`.
- **The [`gofast` command](docs/cli.md):** `auto`, `train`, `evaluate`, `predict`, `explain`, `doctor`, `export`, `import`, `serve`, `stream`, `datasets` and `try`, with HTML reports.
- **ONNX import, `gf_onnx_read`:** [tabular models](docs/onnx-import.md) of other tools, with their scaling folded in; other graphs are refused with a reason. `gf_onnx_auto_write` exports chosen models.
- **Names in ONNX files:** the columns, classes, target and the values of categories are in the metadata, see [ONNX](docs/onnx-import.md). `gf_onnx_auto_write` also exports calibrations and thresholds, trees with sets of categories become `TreeEnsemble`, `gf_records_onnx_write` exports a model on raw records, and the import reads all of it back.
- **Settings of the caller:** `config.candidates` replaces the built-in candidates with sizes, learning rates, losses (absolute, Huber) and ways to treat missing values and categories; `config.ensemble` combines them by vote or stack. Monotone columns, class weights and a chosen calibration work for every search, and `gofast train` and `auto` have options for all of it.
- **Features from the past of any column:** lags, differences and windows over rows or a period, with mean, minimum, maximum and standard deviation.
- **More scores to search by:** macro F1, macro AUC and Brier score, and a limit for the training time.
- **Searches over grids, `gofast/grid.h`:** settings of trees, networks and linear models, with the folds and results of the reference.
- **Several threads:** searches, grids and trees take threads of the caller through `gofast/parallel.h`; `gofast/threads.h` is a pool of POSIX threads. The results do not depend on their number.
- **Several threads inside one network training:** `gf_fit_config.parallel`, also for other losses and batch normalization, and `gf_dense_train_parallel` for single steps. Every bit equals that of one thread. `gf_fit_workspace` is the scratch for it.
- **Learned intervals:** `config.interval` of `gf_auto_fit` lets trees and networks learn the quantiles, so that an interval is wide where the data is uncertain; it is used if it holds the wanted share of targets on other folds. `gf_auto_predict_interval` predicts with either kind, and the command has `-interval-from model`.
- **Scaling and early stopping as settings:** inputs of networks by mean and variance, by range or as they are; the share of rows held out, the patience, or training on all rows.
- **Weights of the rows in `gf_grid_search`,** equal to the reference.
- **Dropout with regression losses,** and interval losses with an absolute or Huber loss for the value.
- **Printed tables, `gofast/text.h`:** confusion matrix, metrics of a class and the layers of a network.
- **Reports with the losses of every epoch, the layers of the network and the findings of the doctor.**
- **Training doctor and repeated training, `gofast/doctor.h`.**
- **`make bench` and `make embedded-size`.**
- **Epoch training for networks with batch normalization:** `gf_batch_network_fit` with schedules, weights, custom losses, validation, early stopping and hooks.
- **Files for anomaly detectors:** a detector read back scores and learns like the saved one.
- **Reference data in [tests/fixtures](tests/fixtures/README.md):** expected results as plain data, compared by the C tests.

### Changed
- **The ONNX writers take names** as a new argument, which may be NULL. Classifiers have the outputs `probabilities` and `label`, values `value`; `gf_onnx_auto_write` needs no memory anymore, and a full buffer reports the bytes needed.
- **`gf_fit_config` has a new last field,** `parallel`, and `gf_regression_fit` needs more scratch: every row of a batch is kept. Ask `gf_regression_fit_workspace` as before, or `gf_fit_workspace` with threads.
- **The balanced accuracy of a search** is the mean of recall and specificity over the classes, as in `evaluation.h`.
- **`gf_restart_fit`** draws all random numbers from one stream and equals the engine of the reference.
- **`gofast serve` answers several requests at the same time** and keeps snapshots of versions.
- **Models on raw records** keep the history of a series by time, so records may arrive in any order; `gf_records_group` and the history functions changed for it.
- **Faster training:** boosted trees compute one of two children from its parent when they get `histograms`, about five times faster on 10000 rows with 20 features; networks train about twice as fast with Adam.
- **`gf_tree_node` is smaller:** flags are bytes, category positions 32 bits.
- **The online service takes networks or online forests,** keeps any number of versions for a rollback, scales inputs and targets, refuses inputs outside a range, tries other classes with a set probability, scores anomalies, calls hooks and counts what happened. `gf_service_init` takes its parts in one structure, and feedback is a class or a value. Saved event states are version 2.
- **Online trees replace the trees with fixed edges;** `gf_hoeffding_config` has defaults for everything but the shape.
- **Dropout takes a `gf_random`** instead of a `uint64_t` state and draws layer by layer for the whole batch, without extra memory.
- **The library is built without fused multiply-add,** so results do not depend on the CPU.
- **The build files discover sources and tests;** helper programs are written in C.
- **Training that diverges** after a good epoch keeps the best weights and reports `GF_FIT_DIVERGED` instead of an error.

### Fixed
- **Numbers in hexadecimal notation** such as `0x10` are text, not numbers.
- **Numbers with mixed units** no longer read a dot as a separator of thousands because a unit is large.
- **Boosted trees** round gradients to float32 and can split a node that holds one value besides missing ones.
- **`gf_random_split`** always leaves a row on each side instead of failing.
- **The cross-validated log loss** limits probabilities at 1e-15.

### Removed
- **Interchange with gopher-learn:** the optimizer files for it are gone, and model files are formats of gofast-ml.
- **The binary files for linear and logistic raw models and the JSON for numeric raw models;** the new file covers every kind.

### Tests
- Line coverage is 99.25 % (from 17.51 %): column kinds and values, online networks, 19 configurations of boosted trees, 13 training runs of networks, classic models, calibration, metrics, losses, searches over grids, repeated training, anomaly detection, online trees, the service, automatic choice, ONNX files and damaged input. `make check-cli` runs the command end to end.
