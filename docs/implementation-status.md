# Implementation status

Feature reference: gopher-learn `v0.21.1`, commit
`82bc5d6c23f6228476cad06c4cf6319c8af3fa96`. No milestone of the
[roadmap](../ROADMAP.md) is complete, and the project is not ready for a release.

"Verified" means that tests compare results with stored output of the reference
([`tests/fixtures`](../tests/fixtures/README.md)). "Implemented" means that an
API exists, without evidence that it behaves like the reference.

| Area | State | Open |
| --- | --- | --- |
| Random streams | Verified, bit for bit | |
| Linear, logistic, k-means, PCA | Verified | |
| Metrics, calibration, thresholds, losses, printed tables | Verified | |
| Boosted trees: training, inference, importance, TreeSHAP | Verified for numeric, categorical, missing, monotone, quantile, sampled and early-stopped training; the same trees with any number of threads | |
| Dense networks: initialization, SGD, momentum, Adam, layer norm, dropout, custom losses, gradients | Verified over complete training runs; the same bits with any number of threads | |
| Batch normalization and renormalization | Verified over steps, complete training runs, prediction and folding | |
| Splits, searches for linear models, trees and networks, repeated training, permutation importance, half-space trees | Verified, detectors with saved state | |
| GLN1 inference and export | Tested with two reference files | |
| Online networks with memory, drift, retraining and files | Verified over four runs of 700 samples | |
| Kinds of columns, dates, durations, units, coordinates, addresses, levels | Verified: 107 columns and 16747 values | |
| Encoders, CSV, LIBSVM, scalers, single online steps | Tested, not against stored reference data | |
| Hoeffding trees, adaptive random forests, ADWIN | Verified, with saved state | |
| Online forests on raw records | Tested with a change of the concept, files equal to the last bit | |
| Online service with networks and forests, event memory, saved state | Verified over runs of 900 events with drift, corrections and rollbacks | |
| Automatic model choice, voting and stacking | Tested on data with a known structure, not against reference data: folds and holdouts are its own | |
| Models on raw records: detection, encodings, lags, explanations, files, settings of the learners, features from the past of any column | Tested on generated data of every common kind | |
| Training doctor | Tested | |
| Time series, intervals from errors and learned ones | Tested against the definition, for the share of targets inside and for a width that follows the noise | Reference tests |
| Schema, pipeline, raw models of all seven kinds with files | Tested end to end with every kind of column | |
| JSON persistence | Tested with 47000 damaged documents | |
| ONNX | Export and import tested by round trips, by files in the form of other converters and with 40000 damaged files; 39 exported models run in ONNX Runtime | |
| Command line, HTTP server, reports, stream comparison | Tested end to end (`make check-cli`), the server and the searches also with a race detector | |

## Quality gates

| Gate | Result |
| --- | --- |
| `make test`, 39 programs, Apple Clang on arm64 | Passes |
| `make sanitize` (address and undefined behavior) | Passes |
| `make HOSTED=0` | Builds |
| `make check-cli` | Passes, also with sanitizers |
| `make coverage` | 99.25% of the lines; 99% required |
| GCC, Linux and CMake builds, ONNX Runtime, emulated Cortex-M4F | In CI |
| Damaged input | Every reader, with random damage below valid checksums; no coverage-guided fuzzing |
| Real devices | Not done; code size with `make embedded-size`, an emulated board with `make device` |

## Speed

`make bench` on an Apple M6 with Apple Clang at `-O2`, best of five, next to the
reference on one thread of the same machine:

| Task | gofast-ml | Reference |
| --- | --- | --- |
| network 20-64-32-2, one prediction | 0.79 us | 1.27 us |
| network 20-64-2, epoch of 10000 rows with Adam | 9.2 ms | 14.4 ms |
| trees, 100 rounds on 10000 rows of 20 features | 85 ms | 78 ms |
| 100 trees of depth 6, one prediction | 1.1 us | 0.9 us |
| logistic regression on 10000 rows of 20 features | 4.1 ms | 5.9 ms |
| online forest of 10 trees, one record | 2.9 us | 6.2 us |

The two generate their own data of the same shape. These times
are for one thread. Searches train folds at the same time: `gofast try orders
-rows 2000 -quick` takes 1.35 s with one thread and 0.51 s with four. Trees
share out features and rows, which pays from about 10000 rows: 200000 rows of
30 features take 1.36 s and 0.92 s, next to other load on the machine.
A network shares out the rows and neurons of every step: an epoch of 4000 rows
through 100-256-256-3 takes 175 ms and 51 ms in batches of 128, and 183 ms and
85 ms in batches of 32. Small networks with small batches gain little.

## Build profiles

- **Hosted** (`make`) adds number parsing, schemas, JSON, raw-record models
  and a pool of POSIX threads.
  It uses ISO C99, the C standard library and `libm`.
- **Embedded** (`make HOSTED=0`) leaves these out. The library never allocates
  memory and starts no threads by itself; callers supply all buffers, and may
  lend threads through `gf_parallel`, for example those of `gofast/threads.h`.
