# Change Log
All notable changes to this project will be documented in this file.

## [0.1.0] Unreleased

The first C99 port of gopher-learn v0.21.1, in development. Models, trees, networks and searches give the results of gopher-learn for the same seed; the other modules exist without that proof ([status](docs/implementation-status.md)).

### Added
- **The C99 library:** models, encoders, parsers, persistence and online learning with a hosted and an embedded build profile, without dependencies, allocation or threads.
- **The random streams of gopher-learn, `gofast/random.h`:** PCG-DXSM with uniform, bounded and normal numbers and shuffles, bit for bit. Initialization, epoch order, dropout, sampling, folds, k-means, half-space trees and permutation importance use it.
- **Reference data in [tests/fixtures](tests/fixtures/README.md):** results of gopher-learn as plain data, compared by the C tests.

### Changed
- **Dropout takes a `gf_random`** instead of a `uint64_t` state and draws layer by layer for the whole batch, without extra memory.
- **The library is built without fused multiply-add,** so results do not depend on the CPU.
- **The build files discover sources and tests;** helper programs are written in C.

### Fixed
- **Boosted trees** round gradients to float32 as gopher-learn does and can split a node that holds one value besides missing ones.
- **`gf_random_split`** always leaves a row on each side instead of failing.
- **The cross-validated log loss** limits probabilities at 1e-15, as the reference does.

### Tests
- Line coverage is 40.60 % (from 17.51 %): 19 configurations of boosted trees, 13 training runs of networks, classic models, calibration, metrics, losses, searches and anomaly detection.
