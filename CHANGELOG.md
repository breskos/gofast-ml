# Change Log
All notable changes to this project will be documented in this file.

## [0.1.0] Unreleased

The first version, in development, on the way to the feature set of gopher-learn v0.21.1 ([status](docs/implementation-status.md)).

### Added
- **The C99 library:** models, encoders, parsers, persistence and online learning with a hosted and an embedded build profile, without dependencies, allocation or threads.
- **Reproducible random streams, `gofast/random.h`:** PCG-DXSM with uniform, bounded and normal numbers and shuffles, the same on every platform. Initialization, epoch order, dropout, sampling, folds, k-means, half-space trees and permutation importance use it.
- **Online trees:** Hoeffding trees with linear or Naive Bayes leaves and adaptive random forests with background trees, bounded memory, copies and files that keep the whole state.
- **Files for anomaly detectors:** a detector read back scores and learns like the saved one.
- **Reference data in [tests/fixtures](tests/fixtures/README.md):** expected results as plain data, compared by the C tests.

### Changed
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
- Line coverage is 40.60 % (from 17.51 %): 19 configurations of boosted trees, 13 training runs of networks, classic models, calibration, metrics, losses, searches and anomaly detection.
