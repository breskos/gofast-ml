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
| Metrics, calibration, thresholds, losses | Verified | Text reports |
| Boosted trees: training, inference, importance, TreeSHAP | Verified for numeric, categorical, missing, monotone, quantile, sampled and early-stopped training | Raw-model integration |
| Dense networks: initialization, SGD, momentum, Adam, layer norm, dropout, custom losses, gradients | Verified over complete training runs | Parallel training, diagnosis |
| Batch normalization and renormalization | Verified over steps, complete training runs, prediction and folding | |
| Splits, linear searches, permutation importance, half-space trees | Verified, detectors with saved state | Tree and network searches |
| GLN1 inference and export | Tested with two reference files | |
| Drift detection, encoders, CSV, scalers, online steps | Partly tested, not against stored reference data | |
| Hoeffding trees, adaptive random forests, ADWIN | Verified, with saved state | Raw-model training |
| Online service with networks and forests, event memory, saved state | Verified over runs of 900 events with drift, corrections and rollbacks | |
| Automatic model choice, voting and stacking | Tested on data with a known structure, not against reference data: folds and holdouts are its own | Raw records, tuning, lag candidates, files |
| Time series, intervals | Implemented | Reference tests |
| Formats, schema, pipeline, raw models | Implemented subsets | Complete detection rules, reference tests |
| JSON persistence | Partly tested | Files for all predictors |
| ONNX | Export implemented | Runtime check, categorical trees, import |
| Command line, HTTP service, reports, doctor, simulator | Missing | |

## Quality gates

| Gate | Result |
| --- | --- |
| `make test`, 22 programs, Apple Clang on arm64 | Passes |
| `make sanitize` (address and undefined behavior) | Passes |
| `make HOSTED=0` | Builds |
| Line coverage | 40.60% at the last measurement, before the online trees, service and automatic choice; 99% required |
| GCC, Linux and CMake builds of the current state | Not run locally; left to CI |
| Fuzzing, device measurements, benchmarks | Not done |

There is no evidence of a speed advantage over the reference, and fitness for a
particular microcontroller has not been checked.

## Build profiles

- **Hosted** (`make`) adds number parsing, schemas, JSON and raw-record models.
  It uses ISO C99, the C standard library and `libm`.
- **Embedded** (`make HOSTED=0`) leaves these out. The library never allocates
  memory and starts no threads in either profile; callers supply all buffers.
